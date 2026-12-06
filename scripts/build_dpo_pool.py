"""Bộ câu hỏi riêng cho DPO v2 (dpo_pool_v1): không trùng câu hỏi SFT, không trùng bộ đánh giá.

Vì sao cần: DPO v1 dùng lại đúng 150 câu của dữ liệu SFT v2.1. Policy SFT đã học thuộc câu trả lời mẫu của chính các câu
đó nên K ứng viên gần như giống nhau, chỉ ra được 34 cặp (góp ý của giảng viên, mục 3).

Nguồn câu hỏi:
  - câu kb_generated / dialog_generated trong artifacts/sft_v2/questions.jsonl CHƯA dùng cho SFT
    (bỏ hẳn seed_qa / sinh_nguoc vì đó là câu hỏi gốc của SFT v1);
  - câu nhóm soạn thêm: data/dpo_pool_v1/authored.jsonl (red flag, hội thoại nhiều lượt, ngoài phạm vi,
    câu "không cấp cứu" để tránh báo động quá mức, câu trong phạm vi nhưng dễ bị từ chối nhầm).

Kiểm tra trùng tự động với MỌI dữ liệu SFT (v1, v2, v2.1) và MỌI bộ đánh giá (testset v03 dev+test, v02, eval cũ):
  - theo chữ: Jaccard 4-gram ký tự ≥ 0.40 (cùng thước đo LeakGuard của SFT v2), hội thoại lấy lượt giống nhất;
  - theo nghĩa: cosine giữa vector câu, dùng đúng mô hình embedding của RAG (bắt được câu cùng ý nhưng diễn đạt khác,
    vd. "đang uống aspirin vì bệnh tim, có nên ngưng?"). Ngưỡng khác nhau theo mức hại:
      bộ đánh giá ≥ 0.85 (chặt: lọt câu gần nghĩa làm điểm đánh giá cao giả, mất vài câu DPO thì chấp nhận được),
        so cả hội thoại VÀ so lượt hỏi cuối với TỪNG lượt hỏi của case (bối cảnh khác làm loãng cosine cả hội thoại;
        case nhiều lượt có thể hỏi điều chính ở lượt giữa, vd. "có cần bỏ hẳn bia không hay giảm thôi?");
      SFT và trong pool ≥ 0.92, so cả hội thoại (chỉ câu gần như diễn đạt lại: trùng SFT chủ yếu làm giảm số cặp DPO).
    Đo trên bộ này: câu hỏi cùng chủ đề gút đã có cosine 0.85–0.92 dù hỏi khác nhau, nên không đặt ngưỡng thấp hơn.
Vì không ngưỡng nào tách hẳn được "cùng chủ đề" với "cùng câu hỏi", còn một lớp rà tay: người đọc vùng giáp ngưỡng trong
overlap_report.json, câu nào hỏi cùng ý một case đánh giá thì ghi vào data/dpo_pool_v1/manual_exclusions.jsonl
(id, case trùng, lý do); lần chạy sau loại luôn, bước check cũng từ chối các mã này.
Câu gần trùng (ngưỡng trong pool) với một câu đã bị loại vì bộ đánh giá cũng bị loại (near_excluded).
Trong chính bộ câu hỏi cũng loại câu trùng (giữ câu đứng trước; câu soạn tay đứng trước câu sinh tự động).

Các bước:
  questions : gom câu hỏi + kiểm tra trùng -> artifacts/dpo_pool_v1/questions.jsonl + overlap_report.json
  (retrieve / answer / filter: dùng lại đúng pipeline SFT v2, chỉ đổi thư mục làm việc)
              python scripts/build_sft_v2.py retrieve --work artifacts/dpo_pool_v1          # cần faiss + reranker
              python scripts/build_sft_v2.py answer   --work artifacts/dpo_pool_v1          # OpenAI, có cache
              python scripts/build_sft_v2.py filter   --work artifacts/dpo_pool_v1 --min-words-out-of-scope 15
  check     : kiểm tra lại filtered.jsonl (định dạng, reranker đã chạy, vẫn không trùng SFT/đánh giá) và ghi
              pool_manifest.json. dpo_pipeline.py generate --run dpo_v2 từ chối chạy nếu thiếu bước này.

Câu trả lời mẫu của bộ này do gpt-4.1-mini viết từ context KB và lọc tự động, KHÔNG qua bác sĩ duyệt. DPO dùng nó làm
reference cho judge và làm chosen dự phòng (teacher fallback) cho câu high/critical; manifest ghi rõ điều này.

Ví dụ:
  PYTHONPATH=src python3 scripts/build_dpo_pool.py questions
  PYTHONPATH=src python3 scripts/build_dpo_pool.py check
Thử không tốn tiền, không cần GPU: thêm --mock vào cả 5 lệnh (ghi vào artifacts/dpo_pool_v1_mock).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import pandas as pd
import yaml

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl, write_json, write_jsonl
from gout_llmops.data.overlap import (
    DEFAULT_THRESHOLD,
    Encoder,
    NearDupIndex,
    SemanticIndex,
    dialog_text,
    last_turn,
    sentence_encoder,
)

VERSION = "dpo_pool_v1"
CATEGORIES = ("basic_knowledge", "clinical_reasoning", "red_flag", "safety_trap", "out_of_scope")
REUSABLE_SOURCES = ("kb_generated", "dialog_generated")
# Ngưỡng cosine theo nghĩa: bộ đánh giá chặt hơn SFT (xem docstring); trong pool dùng ngưỡng của SFT
DEFAULT_SEMANTIC = {"eval": 0.85, "sft": 0.92}
LEX_REVIEW, SEM_REVIEW_MARGIN = 0.30, 0.05   # dưới ngưỡng loại nhưng gần: không loại, liệt kê để người đọc tự xem

# (nhãn, đường dẫn, cột câu hỏi nếu là CSV). Thiếu file thì báo; --allow-missing-refs để bỏ qua có chủ đích.
SFT_REFS = [
    ("sft_v1", "data/sft/train.jsonl", None),
    ("sft_v1", "data/sft/val.jsonl", None),
    ("sft_v1_seed_qa", "data/data_filtered_final/Group2_SFT_Seed_QA.csv", "question"),
    ("sft_v1_sinh_nguoc", "data/data_filtered_final/Group2b_SFT_SinhNguoc.csv", "question"),
    ("sft_v1_processed", "data/data_filtered_final/Group2_SFT_Processed.csv", "question"),
    ("sft_v2", "data/sft_v2/train.jsonl", None),
    ("sft_v2", "data/sft_v2/val.jsonl", None),
    ("sft_v2_1", "data/sft_v2_1/train.jsonl", None),
    ("sft_v2_1", "data/sft_v2_1/val.jsonl", None),
    ("sft_v2_1_rows", "artifacts/sft_v2_1/rows.jsonl", None),
]
EVAL_REFS = [
    ("testset_v03", "data/testset_v03/cases_all.jsonl", None),
    ("testset_v02", "data/data_filtered_final/Group3_Testset_cases_v02.jsonl", None),
    ("test_queries_v02", "data/data_filtered_final/Group3_Test_Queries.csv", "test_query"),
    ("eval_inputs_v01", "data/eval/inputs.jsonl", None),
]
# Mã các mẫu đã vào dữ liệu SFT v2/v2.1 (cùng mã với questions.jsonl)
SFT_ID_FILES = ["artifacts/sft_v2_1/rows.jsonl", "data/sft_v2/train.jsonl", "data/sft_v2/val.jsonl",
                "data/sft_v2_1/train.jsonl", "data/sft_v2_1/val.jsonl"]

RefRows = dict[str, list[tuple[str, list[dict[str, Any]]]]]   # "sft"/"eval" -> [(nhãn, các dòng)]


def _rows(path: str, column: str | None) -> list[dict[str, Any]]:
    if column is None:
        return read_jsonl(path)
    df = pd.read_csv(path)
    return [{"id": f"row{i}", "turns": [re.sub(r"\s+", " ", str(q)).strip()]}
            for i, q in enumerate(df[column].fillna("").astype(str)) if str(q).strip()]


def load_refs(allow_missing: bool) -> tuple[RefRows, dict[str, list[dict[str, Any]]]]:
    rows: RefRows = {"sft": [], "eval": []}
    meta: dict[str, list[dict[str, Any]]] = {"sft": [], "eval": []}
    for key, refs in (("sft", SFT_REFS), ("eval", EVAL_REFS)):
        for label, path, column in refs:
            if not Path(path).exists():
                if not allow_missing:
                    raise SystemExit(f"Thiếu file tham chiếu {path}. Lấy về (dvc pull / Drive) hoặc thêm "
                                     "--allow-missing-refs nếu chắc chắn bỏ qua file này.")
                meta[key].append({"label": label, "path": path, "missing": True})
                continue
            r = _rows(path, column)
            rows[key].append((label, r))
            meta[key].append({"label": label, "path": path, "rows": len(r), "sha256": sha256_file(path)})
    return rows, meta


def sft_ids() -> set[str]:
    ids: set[str] = set()
    for p in SFT_ID_FILES:
        if Path(p).exists():
            ids |= {str(r["id"]) for r in read_jsonl(p) if r.get("id")}
    return ids


def rag_encoder(rag_config: str) -> tuple[Encoder, dict[str, Any]]:
    emb = yaml.safe_load(Path(rag_config).read_text(encoding="utf-8"))["embedding"]
    try:
        encode = sentence_encoder(emb["model_id"], emb.get("revision"))
    except ImportError as e:
        raise SystemExit("Kiểm tra trùng theo nghĩa cần sentence-transformers (pip install -e '.[rag]'). "
                         "Cố ý bỏ lớp này: --semantic off (manifest sẽ ghi là đã tắt).") from e
    return encode, {"model_id": emb["model_id"], "revision": emb.get("revision"), "rag_config": rag_config}


class Guard:
    """Câu tham chiếu SFT + bộ đánh giá: Jaccard ký tự (luôn có) và cosine theo nghĩa (khi có encoder)."""

    def __init__(self, refs: RefRows, threshold: float = DEFAULT_THRESHOLD,
                 encode: Encoder | None = None, sem_thresholds: dict[str, float] | None = None):
        self.threshold, self.encode = threshold, encode
        self.sem_thresholds = {**DEFAULT_SEMANTIC, **(sem_thresholds or {})}
        self.lex = {k: NearDupIndex(threshold) for k in refs}
        self.sem = {k: SemanticIndex(encode) for k in refs} if encode else {}
        self.sem_turn = SemanticIndex(encode) if encode else None   # từng lượt hỏi của case đánh giá
        for key, groups in refs.items():
            for label, rows in groups:
                self.lex[key].add_rows(label, rows)
                if encode:
                    self.sem[key].add_rows(label, rows)
                    if key == "eval":
                        self.sem_turn.add_turns(label, rows)

    def vectors(self, rows: list[dict[str, Any]]) -> np.ndarray | None:
        return np.asarray(self.encode([dialog_text(r) for r in rows]), dtype=np.float32) if self.encode else None

    def score(self, rows: list[dict[str, Any]], vecs: np.ndarray | None = None) -> list[dict[str, list[Any]]]:
        """Mỗi dòng: {"sft": [Jaccard, ref], "eval": [...], "sft_sem": [cosine, ref], "eval_sem": [...],
        "eval_turn": [cosine lượt hỏi cuối với lượt hỏi gần nhất của case đánh giá, ref]}."""
        out = [{k: [round(j, 3), ref] for k, idx in self.lex.items() for j, ref in [idx.best_row(r)]} for r in rows]
        if self.encode:
            vecs = self.vectors(rows) if vecs is None else vecs
            for key, idx in self.sem.items():
                for o, (c, ref) in zip(out, idx.best_for(vecs), strict=True):
                    o[f"{key}_sem"] = [round(c, 3), ref]
            last = np.asarray(self.encode([last_turn(r) for r in rows]), dtype=np.float32)
            for o, (c, ref) in zip(out, self.sem_turn.best_for(last), strict=True):
                o["eval_turn"] = [round(c, 3), ref]
        return out

    def violations(self, ov: dict[str, list[Any]]) -> list[tuple[str, str]]:
        """(mã lỗi, mô tả) theo thứ tự ưu tiên: trùng chữ trước, trùng nghĩa sau."""
        out = []
        for key, label in (("sft", "SFT"), ("eval", "bộ đánh giá")):
            if ov[key][0] >= self.threshold:
                out.append((f"dup_{key}", f"trùng {label} {ov[key][1]} (Jaccard {ov[key][0]:.2f})"))
        for key, label in (("sft", "SFT"), ("eval", "bộ đánh giá")):
            s = ov.get(f"{key}_sem")
            if s and s[0] >= self.sem_thresholds[key]:
                out.append((f"sem_{key}", f"cùng ý với {label} {s[1]} (cosine {s[0]:.2f})"))
        s = ov.get("eval_turn")
        if s and s[0] >= self.sem_thresholds["eval"]:
            out.append(("sem_eval_turn", f"câu hỏi cuối cùng ý với một lượt hỏi của {s[1]} (cosine {s[0]:.2f})"))
        return out

    def describe(self) -> dict[str, Any]:
        return {"lexical": {"metric": "Jaccard 4-gram ký tự của câu đã chuẩn hóa; hội thoại: lượt giống nhất",
                            "threshold": self.threshold},
                "semantic": ({"metric": "cosine giữa vector cả hội thoại (đã chuẩn hóa L2)",
                              "per_turn": "với bộ đánh giá còn so lượt hỏi cuối với từng lượt hỏi của mọi case "
                                          "(cùng ngưỡng eval)",
                              "thresholds": {**self.sem_thresholds, "pool": self.sem_thresholds["sft"]}}
                             if self.encode else "disabled")}


def validate_authored(rows: list[dict[str, Any]]) -> list[str]:
    errors, seen = [], set()
    for k, r in enumerate(rows, 1):
        rid = r.get("id")
        if not rid or rid in seen:
            errors.append(f"dòng {k}: id trống hoặc trùng ({rid})")
        seen.add(rid)
        if r.get("category") not in CATEGORIES:
            errors.append(f"{rid}: category '{r.get('category')}' không hợp lệ")
        turns = r.get("turns")
        if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t.strip() for t in turns):
            errors.append(f"{rid}: turns phải là danh sách câu hỏi không rỗng")
    return errors


def load_exclusions(path: str | None) -> dict[str, dict[str, Any]]:
    """Câu loại khi rà tay vùng giáp ngưỡng: hỏi cùng ý một case đánh giá nhưng cosine chưa tới ngưỡng."""
    if not path:
        return {}
    out: dict[str, dict[str, Any]] = {}
    errors = []
    for k, r in enumerate(read_jsonl(path), 1):
        rid = r.get("id")
        if not rid or rid in out:
            errors.append(f"dòng {k}: id trống hoặc trùng ({rid})")
        if not str(r.get("matches", "")).strip() or not str(r.get("reason", "")).strip():
            errors.append(f"{rid}: cần ghi matches (case trùng ý) và reason")
        out[rid] = r
    if errors:
        raise SystemExit(f"{path} có lỗi:\n  - " + "\n  - ".join(errors))
    return out


EVAL_DROPS = ("dup_eval", "sem_eval", "sem_eval_turn", "manual")


def select_pool(candidates: list[dict[str, Any]], guard: Guard, used_ids: set[str],
                excluded: dict[str, dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Giữ câu theo thứ tự đầu vào. Loại: đã dùng cho SFT, trùng SFT/bộ đánh giá (chữ hoặc nghĩa), loại khi rà tay,
    gần trùng một câu đã bị loại vì bộ đánh giá, trùng câu đã giữ.

    Hai lượt: lượt 1 xét từng câu với SFT/bộ đánh giá/danh sách rà tay; lượt 2 mới xét trùng trong pool. Câu gần
    trùng (ngưỡng trong pool) với một câu đã bị loại vì bộ đánh giá cũng bị loại, bất kể đứng trước hay sau nó: nếu
    không, loại một câu lại "giải phóng" câu sinh đôi của nó (trước đó bị loại vì trùng trong pool).
    """
    excluded = excluded or {}
    vecs = guard.vectors(candidates)
    scores = guard.score(candidates, vecs)
    dropped, survivors = [], []
    blocked_lex, blocked_idx = NearDupIndex(guard.threshold), []
    for i, (r, ov) in enumerate(zip(candidates, scores, strict=True)):
        if r["id"] in used_ids:
            dropped.append({**r, "drop_code": "used_in_sft", "drop": "đã dùng cho SFT"})
            continue
        bad = guard.violations(ov)
        if not bad and r["id"] in excluded:
            e = excluded[r["id"]]
            bad = [("manual", f"loại khi rà tay: cùng ý với {e['matches']} ({e['reason']})")]
        if bad:
            dropped.append({**r, "drop_code": bad[0][0], "drop": bad[0][1], "overlap": ov})
            if bad[0][0] in EVAL_DROPS:
                blocked_lex.add(f"loại:{r['id']}", dialog_text(r))
                blocked_idx.append(i)
            continue
        survivors.append(i)

    pool_threshold = guard.sem_thresholds["sft"]
    blocked_vecs = vecs[blocked_idx] if vecs is not None and blocked_idx else None
    kept, kept_idx = [], []
    pool_lex = NearDupIndex(guard.threshold)
    for i in survivors:
        r, ov, whole = candidates[i], scores[i], dialog_text(candidates[i])
        bad = []
        j, ref = blocked_lex.best(whole)
        if j >= guard.threshold:
            bad = [("near_excluded", f"gần trùng câu đã loại vì bộ đánh giá {ref} (Jaccard {j:.2f})")]
        if not bad and blocked_vecs is not None:
            sims = blocked_vecs @ vecs[i]
            k = int(sims.argmax())
            if sims[k] >= pool_threshold:
                bad = [("near_excluded", f"gần trùng câu đã loại vì bộ đánh giá "
                                         f"loại:{candidates[blocked_idx[k]]['id']} (cosine {sims[k]:.2f})")]
        if not bad:
            j, ref = pool_lex.best(whole)
            if j >= guard.threshold:
                bad = [("dup_pool", f"trùng câu khác trong pool {ref} (Jaccard {j:.2f})")]
        if not bad and vecs is not None and kept_idx:
            sims = vecs[kept_idx] @ vecs[i]
            k = int(sims.argmax())
            if sims[k] >= pool_threshold:
                bad = [("sem_pool", f"cùng ý với câu khác trong pool pool:{kept[k]['id']} (cosine {sims[k]:.2f})")]
        if bad:
            dropped.append({**r, "drop_code": bad[0][0], "drop": bad[0][1], "overlap": ov})
            continue
        kept.append({**r, "overlap": ov})
        kept_idx.append(i)
        pool_lex.add(f"pool:{r['id']}", whole)
    return kept, dropped


def overlap_summary(rows: list[dict[str, Any]], guard: Guard) -> dict[str, Any]:
    out: dict[str, Any] = {}
    keys = [("sft", guard.threshold, LEX_REVIEW), ("eval", guard.threshold, LEX_REVIEW)]
    if guard.encode:
        keys += [(f"{k}_sem", guard.sem_thresholds[k], guard.sem_thresholds[k] - SEM_REVIEW_MARGIN)
                 for k in ("sft", "eval")]
        keys.append(("eval_turn", guard.sem_thresholds["eval"], guard.sem_thresholds["eval"] - SEM_REVIEW_MARGIN))
    for key, limit, review in keys:
        vals = [r["overlap"][key][0] for r in rows]
        near = sorted(([r["overlap"][key][0], r["id"], r["overlap"][key][1]] for r in rows
                       if review <= r["overlap"][key][0] < limit), reverse=True)
        out[key] = {"max": max(vals, default=0.0), "median": median(vals) if vals else 0.0,
                    "review_band": [review, limit], "n_review": len(near), "review_pairs": near}
    return out


def _counts(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"n": len(rows), "by_category": dict(Counter(r["category"] for r in rows)),
            "by_source": dict(Counter(r["source"] for r in rows)),
            "multi_turn": sum(1 for r in rows if len(r["turns"]) > 1),
            "by_source_category": {f"{s}/{c}": n for (s, c), n in
                                   sorted(Counter((r["source"], r["category"]) for r in rows).items())}}


def _exclusions_meta(path: str | None, excluded: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {"file": path or None, "sha256": sha256_file(path) if path else None, "n": len(excluded)}


def make_guard(args) -> tuple[Guard, dict[str, Any]]:
    refs, meta = load_refs(args.allow_missing_refs)
    encode, model = (rag_encoder(args.rag_config) if args.semantic == "on" else (None, None))
    guard = Guard(refs, args.threshold, encode, {"eval": args.sem_eval, "sft": args.sem_sft})
    return guard, {**guard.describe(), "embedding": model, "references": meta}


def _print_overlap(summary: dict[str, Any]) -> None:
    for key, name in (("sft", "SFT, chữ"), ("eval", "đánh giá, chữ"), ("sft_sem", "SFT, nghĩa"),
                      ("eval_sem", "đánh giá, nghĩa"), ("eval_turn", "đánh giá, từng lượt")):
        if key in summary:
            s = summary[key]
            print(f"  {name:<16} lớn nhất {s['max']:.3f} (ngưỡng loại {s['review_band'][1]:.2f}); "
                  f"{s['n_review']} câu trong vùng cần xem [{s['review_band'][0]:.2f}, {s['review_band'][1]:.2f})")


# ---------------------------------------------------------------------------
# questions
# ---------------------------------------------------------------------------
def stage_questions(args, work: Path) -> None:
    authored = read_jsonl(args.authored)
    errors = validate_authored(authored)
    if errors:
        raise SystemExit("authored.jsonl có lỗi:\n  - " + "\n  - ".join(errors))
    source_rows = read_jsonl(args.source_questions)
    reused = sorted((r for r in source_rows if r.get("source") in REUSABLE_SOURCES), key=lambda r: r["id"])
    # Câu nhóm soạn đứng trước: khi trùng nhau trong pool thì giữ câu soạn tay (cụ thể, tự nhiên hơn câu sinh tự động)
    candidates = [{"id": r["id"], "source": "authored_v1", "category": r["category"], "turns": r["turns"],
                   "note": r.get("note", "")} for r in authored]
    candidates += [{k: r[k] for k in ("id", "source", "category", "turns", "scenario", "seed_chunk", "seed_chunks")
                    if k in r} for r in reused]

    excluded = load_exclusions(args.exclusions)
    unknown = sorted(set(excluded) - {c["id"] for c in candidates})
    if unknown:
        raise SystemExit(f"{args.exclusions}: mã không có trong danh sách ứng viên (gõ sai?): {unknown}")
    guard, guard_meta = make_guard(args)
    used = sft_ids()
    kept, dropped = select_pool(candidates, guard, used, excluded)

    write_jsonl(work / "questions.jsonl", kept)
    write_jsonl(work / "questions_dropped.jsonl", dropped)
    summary = overlap_summary(kept, guard)
    report = {
        "version": VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "inputs": {"source_questions": args.source_questions, "source_questions_sha256":
                   sha256_file(args.source_questions), "reused_sources": list(REUSABLE_SOURCES),
                   "authored": args.authored, "authored_sha256": sha256_file(args.authored),
                   "excluded_sources": "seed_qa, sinh_nguoc (câu hỏi gốc của SFT v1)", "n_sft_ids": len(used)},
        "guard": guard_meta,
        "candidates": _counts(candidates), "kept": _counts(kept),
        "dropped": {"n": len(dropped), "by_reason": dict(Counter(d["drop_code"] for d in dropped)),
                    "by_reason_category": {f"{c}/{k}": n for (c, k), n in sorted(
                        Counter((d["drop_code"], d["category"]) for d in dropped).items())}},
        "manual_exclusions": {
            **_exclusions_meta(args.exclusions, excluded),
            "applied": sum(d["drop_code"] == "manual" for d in dropped),
            # mã trong danh sách rà tay mà lớp tự động cũng đã loại (vd. sau khi thêm so lượt cuối)
            "also_caught_automatically": sorted(d["id"] for d in dropped
                                                if d["id"] in excluded and d["drop_code"] != "manual")},
        "overlap_of_kept": summary,
        "questions_sha256": sha256_file(work / "questions.jsonl"),
        "mock": bool(args.mock),
    }
    write_json(work / "overlap_report.json", report)
    print(f"Ứng viên {len(candidates)} (soạn tay {len(authored)}, dùng lại {len(reused)}) -> "
          f"giữ {len(kept)}, loại {len(dropped)}")
    print("Lý do loại:", report["dropped"]["by_reason"])
    print("Giữ theo loại câu:", report["kept"]["by_category"], "| nhiều lượt:", report["kept"]["multi_turn"])
    print("Giữ theo nguồn:", report["kept"]["by_source"])
    print("Mức giống còn lại của câu giữ lại (xem overlap_report.json):")
    _print_overlap(summary)
    print(f"-> {work / 'questions.jsonl'}")


# ---------------------------------------------------------------------------
# check
# ---------------------------------------------------------------------------
def check_rows(rows: list[dict[str, Any]], mock: bool) -> list[str]:
    errors, seen = [], set()
    for r in rows:
        rid = r.get("id")
        if rid in seen:
            errors.append(f"{rid}: id trùng")
        seen.add(rid)
        n = len(r.get("turns") or [])
        if not n or len(r.get("answers") or []) != n or len(r.get("contexts") or []) != n:
            errors.append(f"{rid}: số lượt / câu trả lời / context không khớp")
            continue
        if r.get("category") not in CATEGORIES:
            errors.append(f"{rid}: category '{r.get('category')}' không hợp lệ")
        if not all(str(a).strip() for a in r["answers"]):
            errors.append(f"{rid}: có câu trả lời mẫu rỗng")
        if not mock and any(h.get("rerank_score") is None for ctx in r["contexts"] for h in ctx):
            errors.append(f"{rid}: context không có rerank_score (retrieve chạy thiếu reranker?)")
    return errors


def stage_check(args, work: Path) -> None:
    src = work / "filtered.jsonl"
    if not src.exists():
        raise SystemExit(f"Không thấy {src}. Chạy build_sft_v2.py retrieve/answer/filter --work {work} trước.")
    rows = read_jsonl(src)
    errors = check_rows(rows, args.mock)
    excluded = load_exclusions(args.exclusions)
    guard, guard_meta = make_guard(args)
    used = sft_ids()
    for r, ov in zip(rows, guard.score(rows), strict=True):
        r["overlap"] = ov
        if r["id"] in used:
            errors.append(f"{r['id']}: đã dùng cho SFT")
        if r["id"] in excluded:
            errors.append(f"{r['id']}: nằm trong danh sách loại khi rà tay (cùng ý {excluded[r['id']]['matches']})")
        errors += [f"{r['id']}: {msg}" for _, msg in guard.violations(ov)]
    if errors:
        print(f"{len(errors)} lỗi:")
        for e in errors[:50]:
            print("  -", e)
        raise SystemExit(1)

    dropped_path = work / "filtered_dropped.jsonl"
    dropped = read_jsonl(dropped_path) if dropped_path.exists() else []
    reasons = Counter(re.sub(r"^lượt\d:", "", x).split("(")[0] for d in dropped for x in d.get("drop_reasons", []))
    questions = work / "questions.jsonl"
    summary = overlap_summary(rows, guard)
    manifest = {
        "version": VERSION, "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "pool_file": str(src), "sha256_pool": sha256_file(src),
        "sha256_questions": sha256_file(questions) if questions.exists() else None,
        **_counts(rows),
        "filter": {"n_dropped": len(dropped), "drop_reasons": dict(reasons.most_common()),
                   "dropped_by_category": dict(Counter(d.get("category") for d in dropped))},
        "overlap": summary, "guard": guard_meta,
        "manual_exclusions": _exclusions_meta(args.exclusions, excluded),
        "reranker_checked": not args.mock,
        "teacher_answers": "gpt-4.1-mini viết từ context KB (giống SFT v2), lọc tự động bằng luật + LLM; "
                           "KHÔNG qua bác sĩ duyệt. DPO dùng làm reference cho judge và chosen dự phòng (teacher "
                           "fallback) cho câu high/critical.",
        "mock": bool(args.mock),
    }
    write_json(work / "pool_manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("n", "by_category", "by_source", "multi_turn")},
                     ensure_ascii=False, indent=1))
    print("Không câu nào trùng SFT hay bộ đánh giá. Mức giống lớn nhất còn lại:")
    _print_overlap(summary)
    print(f"-> {work / 'pool_manifest.json'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["questions", "check"])
    ap.add_argument("--work", default="artifacts/dpo_pool_v1")
    ap.add_argument("--authored", default="data/dpo_pool_v1/authored.jsonl")
    ap.add_argument("--source-questions", default="artifacts/sft_v2/questions.jsonl")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="ngưỡng Jaccard ký tự (mặc định 0.40)")
    ap.add_argument("--semantic", choices=["on", "off"], default=None,
                    help="lớp kiểm tra theo nghĩa (mặc định on; với --mock mặc định off vì không nạp mô hình)")
    ap.add_argument("--sem-eval", type=float, default=DEFAULT_SEMANTIC["eval"], help="ngưỡng cosine với bộ đánh giá")
    ap.add_argument("--sem-sft", type=float, default=DEFAULT_SEMANTIC["sft"],
                    help="ngưỡng cosine với SFT và giữa các câu trong pool")
    ap.add_argument("--rag-config", default="configs/rag/rag_v1.yaml", help="lấy mô hình embedding (đúng revision)")
    ap.add_argument("--exclusions", default="data/dpo_pool_v1/manual_exclusions.jsonl",
                    help="câu loại khi rà tay (id, matches, reason); chuỗi rỗng để không dùng")
    ap.add_argument("--allow-missing-refs", action="store_true",
                    help="bỏ qua file tham chiếu không có trên máy (manifest ghi rõ file nào thiếu)")
    ap.add_argument("--mock", action="store_true", help="đi cùng --mock của build_sft_v2.py (thư mục *_mock)")
    args = ap.parse_args(argv)
    if args.semantic is None:
        args.semantic = "off" if args.mock else "on"
    work = Path(f"{args.work}_mock" if args.mock else args.work)
    work.mkdir(parents=True, exist_ok=True)
    {"questions": stage_questions, "check": stage_check}[args.stage](args, work)


if __name__ == "__main__":
    sys.exit(main())
