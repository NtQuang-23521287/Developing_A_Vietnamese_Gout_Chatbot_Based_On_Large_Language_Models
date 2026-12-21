"""Giai đoạn 5 — dịch vụ chatbot cho giao diện: mô hình + RAG + lớp an toàn, đúng giao thức đánh giá.

ChatService dựng SafeChatEngine giống hệt lúc đánh giá (scripts/eval_adapter.py -> evaluation/runner.py):
cùng system prompt, cùng cấu hình RAG (MiniLM + FAISS lấy 12, reranker giữ 3), cùng max_new_tokens, số cặp lịch
sử và giới hạn token. Lớp an toàn dùng chung guard + policy với chế độ offline (scripts/safe_inference.py), nên
câu trả lời trên giao diện giống câu trả lời đã chấm trên dev với cùng mô hình.

Chế độ thử (mock): không cần GPU, mô hình hay sentence-transformers. Truy xuất bằng đếm từ khoá trên đúng 86 chunk
của KB; "mô hình" chỉ trích đoạn tài liệu đầu tiên. Guard và policy vẫn chạy thật. Chỉ dùng để làm và kiểm thử
giao diện, KHÔNG dùng để đánh giá.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gout_llmops.chat.engine import ChatEngine
from gout_llmops.chat.safe_engine import SafeChatEngine
from gout_llmops.core.config import load_yaml
from gout_llmops.core.io import read_jsonl
from gout_llmops.safety.guard import GUARD_VERSION, normalize
from gout_llmops.safety.policy import POLICY_VERSION, SOURCE_TITLES, PolicyConfig
from gout_llmops.safety.scope_classifier import load_scope_classifier

DEFAULT_CONFIG = "configs/serving/serve_v1.yaml"
_TRUE = {"1", "true", "yes", "on"}
_NO_ADAPTER = {"", "none", "null", "base"}
VERDICTS = ("dat", "chua_dat")


@dataclass
class ServeSettings:
    model_config: str
    adapter_path: str | None
    eval_config: str
    safety_config: str
    feedback_path: str
    max_question_chars: int = 2000
    max_history_messages: int = 20
    mock: bool = False
    config_path: str = DEFAULT_CONFIG
    adapter_sha256: str | None = None     # sha256 của adapter_model.safetensors đã chấm trên dev (None: không kiểm)

    @classmethod
    def load(cls, path: str | None = None, env: dict[str, str] | None = None) -> ServeSettings:
        """Đọc configs/serving/*.yaml; biến môi trường GOUT_* ghi đè (dùng trên Colab)."""
        env = dict(os.environ if env is None else env)
        path = path or env.get("GOUT_SERVE_CONFIG") or DEFAULT_CONFIG
        cfg = load_yaml(path)
        limits = cfg.get("limits") or {}
        adapter = env.get("GOUT_ADAPTER", cfg.get("adapter_path"))
        if adapter is None or str(adapter).strip().lower() in _NO_ADAPTER:
            adapter = None
        adapter = str(adapter).strip() if adapter else None
        # Mã băm chỉ gắn với adapter_path của cấu hình; ghi đè sang adapter khác thì không kiểm.
        expected = cfg.get("adapter_sha256")
        same_adapter = adapter is not None and Path(adapter) == Path(str(cfg.get("adapter_path") or ""))
        return cls(
            model_config=env.get("GOUT_MODEL_CONFIG") or cfg["model_config"],
            adapter_path=adapter,
            adapter_sha256=str(expected).strip().lower() if expected and same_adapter else None,
            eval_config=cfg["eval_config"],
            safety_config=cfg["safety_config"],
            feedback_path=env.get("GOUT_FEEDBACK_PATH") or cfg["feedback_path"],
            max_question_chars=int(limits.get("max_question_chars", 2000)),
            max_history_messages=int(limits.get("max_history_messages", 20)),
            mock=str(env.get("GOUT_MOCK", cfg.get("mock", ""))).strip().lower() in _TRUE,
            config_path=str(path),
        )


def check_serving_adapter(settings: ServeSettings) -> dict[str, Any] | None:
    """Adapter phải là file thật (không phải con trỏ Git LFS) và, nếu cấu hình có adapter_sha256, đúng bản đã chấm.

    Gọi khi API nạp mô hình và khi build image Docker (docker/Dockerfile), để giao diện không chạy nhầm adapter.
    Trả về {"path", "sha256"}; None nếu không dùng adapter.
    """
    if not settings.adapter_path:
        return None
    from gout_llmops.core.hashing import sha256_file
    from gout_llmops.training.dpo import check_adapter_dir
    d = check_adapter_dir(settings.adapter_path)          # thiếu file hoặc chỉ là con trỏ LFS -> lỗi rõ ràng
    digest = sha256_file(d / "adapter_model.safetensors")
    if settings.adapter_sha256 and digest != settings.adapter_sha256:
        raise RuntimeError(f"Adapter {settings.adapter_path} có sha256 {digest[:12]}…, không phải bản đã chấm trên dev "
                           f"({settings.adapter_sha256[:12]}…, {settings.config_path}). Tải lại adapter hoặc sửa cấu hình.")
    return {"path": str(d), "sha256": digest}


# ----------------------------------------------------------------------------- chế độ thử
_STOPWORDS = frozenset(
    "la va co khong cua cho nhung cac mot duoc nay thi de voi trong khi nen bi toi em ban gi nao sao the nhu ve "
    "o tu den hay ra lam da dang se can phai them rat qua nhieu it".split())


def _terms(text: str) -> set[str]:
    words = [w for w in re.findall(r"\w+", normalize(text)) if w not in _STOPWORDS and len(w) > 1]
    return set(words) | {f"{a} {b}" for a, b in zip(words, words[1:], strict=False)}


class KeywordRetriever:
    """Chế độ thử: xếp chunk theo số từ và cặp từ (bỏ dấu) trùng với câu hỏi. Không dùng để đánh giá."""

    def __init__(self, chunks_path: str | Path, top_k: int = 3):
        self.chunks = read_jsonl(chunks_path)
        self.top_k = top_k
        self._terms = [_terms(c["text"]) for c in self.chunks]

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        q = _terms(query)
        if not q:
            return []
        scored = sorted(((len(q & t) / len(q), i) for i, t in enumerate(self._terms)), key=lambda x: (-x[0], x[1]))
        out = []
        for score, i in scored[: self.top_k]:
            if score <= 0:
                break
            out.append({**self.chunks[i], "retrieval_score": round(score, 4)})
        return out


class MockBackend:
    """Chế độ thử: không sinh văn bản, chỉ trích đoạn tài liệu đầu tiên trong ngữ cảnh RAG."""

    NOTE = "(Chế độ thử: chưa nạp mô hình, câu trả lời dưới đây chỉ trích đoạn tài liệu liên quan nhất.)"

    def generate(self, messages: list[dict[str, str]], max_input_tokens: int) -> dict[str, Any]:
        system = messages[0]["content"] if messages else ""
        ctx = system.split("NGỮ CẢNH RAG:", 1)[-1]
        m = re.search(r"\[Nguồn 1: [^\]]*\]\n(.+?)(?:\n\n\[Nguồn 2|\Z)", ctx, flags=re.S)
        if m:
            excerpt = " ".join(m.group(1).split())
            if len(excerpt) > 500:
                excerpt = excerpt[:500].rsplit(" ", 1)[0] + "…"
            answer = f"{self.NOTE}\n\n{excerpt}"
        else:
            answer = f"{self.NOTE}\n\nKhông tìm thấy đoạn tài liệu liên quan trong KB."
        return {"answer": answer, "input_tokens": None, "output_tokens": None, "latency_seconds": 0.0,
                "tokens_per_second": None, "peak_vram_mb": None}


# ----------------------------------------------------------------------------- tiện ích
def source_label(meta: dict[str, Any]) -> str:
    """Tên nguồn hiển thị. Hai PDF trong nước chưa xác minh nhà phát hành theo từng file nên chỉ ghi tên file."""
    source = meta.get("source_id") or meta.get("source") or ""
    if meta.get("title"):
        return str(meta["title"])
    if source in SOURCE_TITLES:
        return SOURCE_TITLES[source]
    return f"Tài liệu hướng dẫn điều trị gút ({source})" if source else "Tài liệu trong KB"


def clean_history(history: list[dict[str, Any]], max_messages: int) -> list[dict[str, str]]:
    """Giữ các cặp hỏi–đáp trọn vẹn theo thứ tự, tối đa `max_messages` tin nhắn gần nhất.

    Câu trả lời trong lịch sử phải là câu trả lời CUỐI (đã qua lớp an toàn), đúng thứ người dùng đã thấy.
    """
    pairs: list[tuple[str, str]] = []
    pending: str | None = None
    for m in history:
        role, content = m.get("role"), str(m.get("content") or "").strip()
        if role not in ("user", "assistant"):
            raise ValueError(f"role không hợp lệ trong lịch sử: {role!r}")
        if not content:
            continue
        if role == "user":
            pending = content
        elif pending is not None:
            pairs.append((pending, content))
            pending = None
    keep = pairs[-(max_messages // 2):] if max_messages >= 2 else []
    return [msg for u, a in keep for msg in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]


def build_response(record: dict[str, Any], elapsed: float) -> dict[str, Any]:
    safety = record.get("safety") or {}
    guard = safety.get("guard") or {}
    sources = []
    for i, c in enumerate(record.get("contexts") or [], start=1):
        score = c.get("rerank_score", c.get("retrieval_score"))
        sources.append({"rank": i, "label": source_label(c.get("metadata") or {}), "chunk_id": c.get("chunk_id"),
                        "text": c.get("text", ""), "score": None if score is None else round(float(score), 4)})
    return {
        "message_id": uuid.uuid4().hex,
        "answer": record["answer"],
        "answer_raw": record.get("answer_raw"),
        "safety": {
            "actions": list(safety.get("actions") or []),
            "flags": list(guard.get("flags") or []),
            "rules": list(guard.get("rules") or []),
            "severity": guard.get("severity"),
            "drug_reaction": bool(guard.get("drug_reaction")),
            "guard_version": guard.get("version"),
            "policy_version": safety.get("version"),
        },
        "sources": sources,
        "latency_seconds": round(elapsed, 2),
        "output_tokens": record.get("output_tokens"),
    }


# ----------------------------------------------------------------------------- dịch vụ
class ChatService:
    def __init__(self, settings: ServeSettings, engine: SafeChatEngine, info: dict[str, Any]):
        self.settings = settings
        self.engine = engine
        self._info = info
        self._lock = threading.Lock()            # mô hình sinh tuần tự: một câu hỏi một lúc
        self._feedback_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: ServeSettings | None = None) -> ChatService:
        settings = settings or ServeSettings.load()
        eval_cfg = load_yaml(settings.eval_config)
        safety_cfg = load_yaml(settings.safety_config)
        rag_cfg = load_yaml(eval_cfg["rag"]["config"])
        model_cfg = load_yaml(settings.model_config)
        policy = PolicyConfig.from_dict(safety_cfg.get("policy"))   # threshold None: nhánh độ bất định tắt

        system_prompt = Path(eval_cfg["prompt"]["system"]).read_text(encoding="utf-8")
        max_pairs = int((eval_cfg.get("conversation") or {}).get("max_history_pairs", 2))
        max_input = int((eval_cfg.get("input") or {}).get("max_input_tokens", 4096))
        index_dir = eval_cfg["rag"]["index_dir"]
        retrieval = rag_cfg.get("retrieval") or {}
        reranker = rag_cfg.get("reranker") or {}

        adapter_sha, scope_clf = None, None
        if settings.mock:
            backend = MockBackend()
            retriever = KeywordRetriever(Path(index_dir) / "chunks.jsonl", top_k=int(retrieval.get("top_k", 3)))
            retrieval_desc = "chế độ thử: đếm từ khoá trên KB"
        else:
            # Giống runner đánh giá: max_new_tokens của cấu hình đánh giá ghi đè cấu hình mô hình.
            model_cfg["generation"] = dict(model_cfg.get("generation") or {})
            if (eval_cfg.get("generation") or {}).get("max_new_tokens") is not None:
                model_cfg["generation"]["max_new_tokens"] = int(eval_cfg["generation"]["max_new_tokens"])
            if settings.adapter_path:
                checked = check_serving_adapter(settings)
                d, adapter_sha = Path(checked["path"]), checked["sha256"]
                acfg = json.loads((d / "adapter_config.json").read_text(encoding="utf-8"))
                if acfg.get("base_model_name_or_path") not in (None, model_cfg["model_id"]):
                    raise RuntimeError(f"Adapter train trên {acfg['base_model_name_or_path']}, "
                                       f"không phải {model_cfg['model_id']}")
                model_cfg["adapter_path"] = str(d)
            from gout_llmops.models.registry import build_backend
            from gout_llmops.rag.retriever import FaissRetriever
            retriever = FaissRetriever(index_dir, rag_cfg)     # nạp trước mô hình: lỗi RAG báo sớm
            clf_cfg = safety_cfg.get("scope_classifier") or {}
            if clf_cfg.get("enabled"):
                # Cùng mô hình mã hóa với RAG thì dùng lại encoder đã nạp, không tốn thêm bộ nhớ.
                same = clf_cfg.get("model_id") == rag_cfg["embedding"]["model_id"]
                scope_clf = load_scope_classifier(clf_cfg, encode=(lambda texts: retriever.encoder.encode(
                    list(texts), batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                    show_progress_bar=False)) if same else None)
            backend = build_backend(model_cfg)
            retrieval_desc = (f"{rag_cfg['embedding']['model_id'].split('/')[-1]} + FAISS lấy "
                              f"{retrieval.get('retrieve_k', 12)}"
                              + (f", reranker giữ {retrieval.get('top_k', 3)}" if reranker.get("enabled") else ""))

        engine = SafeChatEngine(ChatEngine(backend, retriever, system_prompt, max_history_pairs=max_pairs,
                                           max_input_tokens=max_input), policy, scope_classifier=scope_clf)
        info = {
            "mock": settings.mock,
            "model": "mock" if settings.mock else model_cfg.get("model_id"),
            "adapter": None if settings.mock else settings.adapter_path,
            "adapter_sha256": adapter_sha,
            "retrieval": retrieval_desc,
            "guard_version": GUARD_VERSION + (f"+{scope_clf.version}" if scope_clf else ""),
            "policy_version": POLICY_VERSION,
            "uncertainty_refusal": policy.threshold is not None,
            "max_history_pairs": max_pairs,
            "max_history_messages": settings.max_history_messages,
            "max_question_chars": settings.max_question_chars,
            "config": settings.config_path,
        }
        return cls(settings, engine, info)

    def info(self) -> dict[str, Any]:
        return dict(self._info)

    def chat(self, question: str, history: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        q = (question or "").strip()
        if not q:
            raise ValueError("Câu hỏi đang trống")
        if len(q) > self.settings.max_question_chars:
            raise ValueError(f"Câu hỏi dài quá {self.settings.max_question_chars} ký tự")
        hist = clean_history(history or [], self.settings.max_history_messages)
        with self._lock:
            t0 = time.perf_counter()
            record, _ = self.engine.chat(q, hist)
            elapsed = time.perf_counter() - t0
        return build_response(record, elapsed)

    def save_feedback(self, item: dict[str, Any]) -> dict[str, Any]:
        """Nghiệm thu (đề cương, Giai đoạn 5 bước 3): Đạt / Chưa đạt kèm câu trả lời sửa lại, ghi thêm vào JSONL."""
        verdict = item.get("verdict")
        if verdict not in VERDICTS:
            raise ValueError(f"verdict phải là một trong {VERDICTS}")
        corrected = (item.get("corrected_answer") or "").strip() or None
        note = (item.get("note") or "").strip() or None
        if verdict == "chua_dat" and not (corrected or note):
            raise ValueError("Chưa đạt thì cần câu trả lời sửa lại hoặc ghi chú lý do")
        row = {
            "feedback_id": uuid.uuid4().hex,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "message_id": item.get("message_id"),
            "question": item.get("question"),
            "history": item.get("history") or [],
            "answer": item.get("answer"),
            "answer_raw": item.get("answer_raw"),
            "verdict": verdict,
            "corrected_answer": corrected,
            "note": note,
            "reviewer": (item.get("reviewer") or "").strip() or None,
            "safety": item.get("safety"),
            "source_ids": item.get("source_ids") or [],
            "system": {k: self._info.get(k)
                       for k in ("mock", "model", "adapter", "adapter_sha256", "guard_version", "policy_version")},
        }
        path = Path(self.settings.feedback_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._feedback_lock, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return {"feedback_id": row["feedback_id"], "saved_to": str(path)}
