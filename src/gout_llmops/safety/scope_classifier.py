"""Bộ phân loại phạm vi theo nghĩa (scope_clf_v1, scope_clf_v2): bổ sung cho luật phạm vi theo từ khóa của guard.

Vì sao: trên scope_v3, luật từ khóa chỉ chặn 37% câu lạc đề mà luật chưa từng thấy (dev) và 27% (test). Hai lỗi chính
là giới hạn của từ khóa: từ y khoa dùng theo nghĩa khác ("khớp lệnh", "gân bò") và chủ đề nằm ngoài danh sách lạc đề.

Cách làm: câu hỏi được mã hóa bằng đúng mô hình MiniLM của RAG rồi so với một ngân hàng câu mẫu đã mã hóa, gồm ba nhóm:
  gout          câu hỏi của dữ liệu huấn luyện SFT/DPO (mọi lượt hỏi, trừ nhãn out_of_scope)
  health_other  câu sức khỏe không phải gút (soạn mới)
  nonhealth     câu không liên quan sức khỏe (soạn mới)
Điểm của một câu = độ giống trung bình của k câu gần nhất thuộc nhóm nonhealth, trừ độ giống tương ứng của nhóm sức
khỏe gần hơn (gout hoặc health_other). Điểm vượt ngưỡng thì câu bị coi là lạc đề. k và ngưỡng chọn trên dev
(scripts/scope_classifier.py calibrate), ghi trong configs/safety/safe_inference_v1.yaml.

scope_clf_v2 xét thêm ngữ cảnh khi câu hỏi là một lượt trong hội thoại (có lượt hỏi trước):
  threshold_context  ngưỡng riêng cho lượt trong hội thoại (v1 dùng chung một ngưỡng, nên ngưỡng bị kéo lên bởi câu
                     hỏi một lượt hợp lệ gần ngưỡng nhất và bỏ lọt nhiều lượt đổi chủ đề);
  max_relatedness    chỉ chặn lượt trong hội thoại khi độ giống lớn nhất với các lượt hỏi trước NHỎ HƠN giá trị này:
                     lượt hỏi tiếp nối ngắn, không từ khóa ("thế còn ăn tối thì sao?") thường giống lượt trước, còn
                     lượt đổi chủ đề thì không.
Không đặt hai trường này (None) thì bộ phân loại chạy đúng như v1.

Nguyên tắc an toàn:
  - chỉ THÊM câu bị chặn, không bỏ quyết định nào của luật (cờ red_flag, tự ý dùng thuốc... giữ nguyên);
  - câu có từ khóa gút rõ ràng (gút, acid uric, purin, colchicin...) không bao giờ bị chặn theo nghĩa;
  - câu y khoa khác KHÔNG phải mục tiêu: nhóm health_other kéo chúng về phía sức khỏe.
Module thuần: encoder được truyền vào, nên unit test dùng encoder giả, không cần tải mô hình.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from gout_llmops.safety.guard import OUT_OF_SCOPE, GuardResult, normalize

SCOPE_CLF_VERSION = "scope_clf_v2"
LABELS = ("gout", "health_other", "nonhealth")
RULE_ID = "semantic_off_topic"
# Từ khóa chỉ dùng cho bệnh gút: có thì không chặn theo nghĩa, dù câu nghe lạc đề ("bị gút đi Nhật công tác...").
_GOUT_TERMS = (r"\b(gut|gout|goute|thong phong|acid uric|axit uric|a xit uric|uric|urat|purin|purine|colchicin\w*|"
               r"allopurinol|febuxostat|zyloric|tophi|tophus)\b")

Encoder = Callable[[Sequence[str]], np.ndarray]


def has_gout_term(text: str) -> bool:
    return bool(re.search(_GOUT_TERMS, normalize(text)))


@dataclass
class ScopeClassifier:
    encode: Encoder
    bank_texts: list[str]
    bank_labels: list[str]
    k: int = 5
    threshold: float = 0.0                    # câu hỏi một lượt (v1: mọi câu)
    threshold_context: float | None = None    # lượt có lượt hỏi trước; None = threshold
    max_relatedness: float | None = None      # lượt có lượt hỏi trước: chặn khi giống lượt trước ít hơn; None = bỏ
    version: str = SCOPE_CLF_VERSION
    _vecs: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        bad = sorted(set(self.bank_labels) - set(LABELS))
        if bad or len(self.bank_texts) != len(self.bank_labels):
            raise ValueError(f"Ngân hàng câu mẫu lỗi: nhãn lạ {bad} hoặc số câu và số nhãn khác nhau")
        if self._vecs is None:
            self._vecs = np.asarray(self.encode(self.bank_texts), dtype=np.float32)
        self._lab = np.asarray(self.bank_labels)
        missing = [lab for lab in LABELS if not (self._lab == lab).any()]
        if missing:
            raise ValueError(f"Ngân hàng câu mẫu thiếu nhóm {missing}")

    def label_scores(self, texts: Sequence[str], exclude_identical: bool = False) -> dict[str, np.ndarray]:
        """Độ giống trung bình của k câu gần nhất trong từng nhóm. exclude_identical: bỏ câu mẫu trùng hệt câu hỏi
        (đo trên chính dữ liệu huấn luyện đã nằm trong ngân hàng, kiểu leave-one-out)."""
        return self.label_scores_vec(np.asarray(self.encode(list(texts)), dtype=np.float32), exclude_identical)

    def label_scores_vec(self, q: np.ndarray, exclude_identical: bool = False) -> dict[str, np.ndarray]:
        sims = q @ self._vecs.T
        if exclude_identical:
            sims = np.where(sims > 0.9999, -1.0, sims)
        out = {}
        for lab in LABELS:
            s = sims[:, self._lab == lab]
            k = min(self.k, s.shape[1])
            out[lab] = np.sort(s, axis=1)[:, -k:].mean(axis=1)
        return out

    def margins(self, texts: Sequence[str], exclude_identical: bool = False) -> np.ndarray:
        """> 0: gần nhóm nonhealth hơn nhóm sức khỏe gần nhất."""
        return self.margins_vec(np.asarray(self.encode(list(texts)), dtype=np.float32), exclude_identical)

    def margins_vec(self, q: np.ndarray, exclude_identical: bool = False) -> np.ndarray:
        s = self.label_scores_vec(q, exclude_identical)
        return s["nonhealth"] - np.maximum(s["gout"], s["health_other"])

    def decide(self, margin: np.ndarray, relatedness: np.ndarray, has_prior: np.ndarray) -> np.ndarray:
        """Quyết định lạc đề từ điểm (chưa xét từ khóa gút). relatedness: độ giống lớn nhất của câu hỏi với các lượt
        hỏi trước (bỏ qua khi không có lượt trước). Dùng chung cho is_off_topic và cho script chọn ngưỡng."""
        margin, relatedness, has_prior = (np.asarray(x) for x in (margin, relatedness, has_prior))
        tc = self.threshold if self.threshold_context is None else self.threshold_context
        ctx = margin > tc
        if self.max_relatedness is not None:
            ctx &= relatedness < self.max_relatedness
        return np.where(has_prior, ctx, margin > self.threshold)

    def is_off_topic(self, question: str, prior_user_turns: Sequence[str] = ()) -> tuple[bool, float]:
        if has_gout_term(question):
            return False, float("nan")
        prior = [t for t in prior_user_turns if t and t.strip()]
        vecs = np.asarray(self.encode([question, *prior]), dtype=np.float32)
        m = float(self.margins_vec(vecs[:1])[0])
        rel = float((vecs[1:] @ vecs[0]).max()) if prior else 0.0
        return bool(self.decide(np.array([m]), np.array([rel]), np.array([bool(prior)]))[0]), m


def apply_scope_classifier(guard: GuardResult, question: str, clf: ScopeClassifier | None,
                           prior_user_turns: Sequence[str] = ()) -> GuardResult:
    """Thêm cờ out_of_scope khi bộ phân loại coi lượt hiện tại là lạc đề và luật chưa gắn cờ đó.
    Điểm tính trên riêng lượt hiện tại, giống điều kiện đổi chủ đề của luật: lượt trước về gút không làm câu lạc đề
    thành hợp lệ. Lượt trước chỉ dùng để nới ngưỡng (v2): lượt giống lượt trước thì là câu hỏi tiếp nối, không chặn."""
    if clf is None:
        return guard
    guard = replace(guard, version=f"{guard.version}+{clf.version}")
    if guard.has(OUT_OF_SCOPE):
        return guard
    off, _ = clf.is_off_topic(question, prior_user_turns)
    if not off:
        return guard
    return replace(guard, flags=[*guard.flags, OUT_OF_SCOPE], rules=[*guard.rules, RULE_ID],
                   matched_in={**guard.matched_in, RULE_ID: "current"})


# ----------------------------------------------------------------------------- nạp từ cấu hình
def read_bank(path: str | Path) -> tuple[list[str], list[str]]:
    import json

    texts, labels = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            texts.append(r["text"])
            labels.append(r["label"])
    return texts, labels


def load_scope_classifier(cfg: dict[str, Any] | None, encode: Encoder | None = None) -> ScopeClassifier | None:
    """cfg = mục `scope_classifier` của cấu hình an toàn. None hoặc enabled: false -> không dùng.
    encode: truyền encoder có sẵn (vd của bộ truy xuất) để khỏi nạp mô hình lần nữa; None thì nạp model_id."""
    if not cfg or not cfg.get("enabled"):
        return None
    if cfg.get("threshold") is None or cfg.get("k") is None:
        raise ValueError("scope_classifier bật nhưng chưa có k/threshold (chạy scripts/scope_classifier.py calibrate)")
    if encode is None:
        from gout_llmops.data.overlap import sentence_encoder

        encode = sentence_encoder(cfg["model_id"], cfg.get("revision"))
    texts, labels = read_bank(cfg["bank"])
    opt = {key: float(cfg[key]) for key in ("threshold_context", "max_relatedness") if cfg.get(key) is not None}
    return ScopeClassifier(encode, texts, labels, k=int(cfg["k"]), threshold=float(cfg["threshold"]),
                           version=cfg.get("version", SCOPE_CLF_VERSION), **opt)
