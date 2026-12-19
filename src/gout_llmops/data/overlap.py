"""Kiểm tra câu hỏi trùng hoặc gần trùng giữa các bộ dữ liệu (SFT, DPO, bộ đánh giá).

Thước đo giống LeakGuard của scripts/build_sft_v2.py để ngưỡng 0.40 có cùng ý nghĩa: chuẩn hóa câu (chữ thường,
bỏ dấu câu, gộp khoảng trắng, bỏ tên "bác sĩ Meddies"), lấy tập 4-gram ký tự, so bằng Jaccard.

Jaccard ký tự không bắt được câu cùng ý nhưng diễn đạt khác (vd. "đang uống aspirin vì bệnh tim, có nên ngưng?" và
"đặt stent tim, muốn tự ngưng aspirin"), nên có thêm SemanticIndex: cosine giữa vector câu của đúng mô hình embedding
dùng cho RAG (paraphrase-multilingual-MiniLM, mô hình huấn luyện cho bài toán nhận diện câu diễn đạt lại). add_rows
lấy cả hội thoại làm một câu tham chiếu; add_turns lấy từng lượt hỏi (câu hỏi thật có thể nằm ở lượt giữa hội thoại).

Đọc được ba định dạng dòng đang có trong repo:
  - câu hỏi/mẫu SFT v2, DPO: {"turns": ["lượt 1", "lượt 2", ...]}
  - testset v02/v03:         {"turns": [{"user": "..."}, ...]}
  - dữ liệu train (messages): {"messages": [{"role": "user", "content": "..."}, ...]}
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import numpy as np

DEFAULT_THRESHOLD = 0.40


def normalize(text: str) -> str:
    text = re.sub(r"(bác sĩ|bác sỹ|dr\.?)\s+meddies", "bác sĩ", text, flags=re.I)
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.lower())).strip()


def char_grams(text: str, n: int = 4) -> frozenset[str]:
    t = normalize(text)
    return frozenset(t[i:i + n] for i in range(max(1, len(t) - n + 1)))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def user_turns(row: dict[str, Any]) -> list[str]:
    """Các lượt người hỏi của một dòng, theo đúng thứ tự."""
    if "turns" in row:
        return [t["user"] if isinstance(t, dict) else str(t) for t in row["turns"]]
    if "messages" in row:
        return [m["content"] for m in row["messages"] if m.get("role") == "user"]
    raise ValueError(f"Dòng không có 'turns' hoặc 'messages': {sorted(row)}")


def row_id(row: dict[str, Any], fallback: str) -> str:
    return str(row.get("id") or row.get("case_id") or fallback)


class NearDupIndex:
    """Tập câu tham chiếu; best(text) trả (Jaccard cao nhất, mã câu tham chiếu gần nhất)."""

    def __init__(self, threshold: float = DEFAULT_THRESHOLD, n: int = 4):
        self.threshold, self.n = threshold, n
        self._items: list[tuple[str, frozenset[str]]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, ref: str, text: str) -> None:
        if text and text.strip():
            self._items.append((ref, char_grams(text, self.n)))

    def add_rows(self, label: str, rows: Iterable[dict[str, Any]]) -> int:
        """Thêm mọi lượt người hỏi; mã tham chiếu dạng '<label>:<id dòng>'. Trả số dòng đã thêm."""
        k = 0
        for k, row in enumerate(rows, 1):
            ref = f"{label}:{row_id(row, str(k))}"
            for text in user_turns(row):
                self.add(ref, text)
        return k

    def best(self, text: str) -> tuple[float, str | None]:
        g = char_grams(text, self.n)
        top, who = 0.0, None
        for ref, other in self._items:
            j = jaccard(g, other)
            if j > top:
                top, who = j, ref
        return top, who

    def best_row(self, row: dict[str, Any]) -> tuple[float, str | None]:
        """Lượt giống tham chiếu nhất trong cả hội thoại (một lượt trùng là đủ coi cả dòng là trùng)."""
        return max((self.best(t) for t in user_turns(row)), key=lambda x: x[0], default=(0.0, None))

    def is_dup(self, row: dict[str, Any]) -> bool:
        return self.best_row(row)[0] >= self.threshold


def dialog_text(row: dict[str, Any]) -> str:
    """Cả hội thoại ghép lại: đơn vị so nghĩa mặc định."""
    return " ".join(user_turns(row))


def last_turn(row: dict[str, Any]) -> str:
    """Lượt hỏi cuối. Hai hội thoại cùng câu hỏi cuối nhưng bối cảnh khác có cosine cả hội thoại thấp (bối cảnh làm
    loãng vector), nên so riêng lượt cuối mới bắt được."""
    turns = user_turns(row)
    return turns[-1] if turns else ""


Encoder = Callable[[Sequence[str]], np.ndarray]


class SemanticIndex:
    """Câu tham chiếu dạng vector; encode trả ma trận vector đã chuẩn hóa L2 nên tích vô hướng = cosine."""

    def __init__(self, encode: Encoder):
        self.encode = encode
        self.refs: list[str] = []
        self.texts: list[str] = []
        self._mat: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.refs)

    def add_rows(self, label: str, rows: Iterable[dict[str, Any]]) -> int:
        k = 0
        for k, row in enumerate(rows, 1):
            self.refs.append(f"{label}:{row_id(row, str(k))}")
            self.texts.append(dialog_text(row))
        self._mat = None
        return k

    def add_turns(self, label: str, rows: Iterable[dict[str, Any]]) -> int:
        """Mỗi lượt hỏi là một câu tham chiếu, cùng mã '<label>:<id dòng>'."""
        k = 0
        for k, row in enumerate(rows, 1):
            ref = f"{label}:{row_id(row, str(k))}"
            for text in user_turns(row):
                if text.strip():
                    self.refs.append(ref)
                    self.texts.append(text)
        self._mat = None
        return k

    def matrix(self) -> np.ndarray:
        if self._mat is None:
            self._mat = np.asarray(self.encode(self.texts), dtype=np.float32)
        return self._mat

    def best_for(self, vecs: np.ndarray) -> list[tuple[float, str | None]]:
        """Với mỗi vector (đã chuẩn hóa): (cosine lớn nhất, mã câu tham chiếu gần nghĩa nhất)."""
        if not self.refs:
            return [(0.0, None)] * len(vecs)
        sims = np.asarray(vecs, dtype=np.float32) @ self.matrix().T
        best = sims.argmax(axis=1)
        return [(float(sims[i, j]), self.refs[j]) for i, j in enumerate(best)]


def sentence_encoder(model_id: str, revision: str | None = None) -> Encoder:
    """Encoder của sentence-transformers (cần extra [rag]); nạp đúng revision ghi trong config RAG."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_id, revision=revision)

    def encode(texts: Sequence[str]) -> np.ndarray:
        return model.encode(list(texts), batch_size=64, convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False)
    return encode


DEFAULT_SEM_EVAL = 0.85   # ngưỡng cosine với bộ đánh giá, cùng ngưỡng đã dùng khi lọc bộ câu hỏi DPO dpo_pool_v1


def near_pairs(train_rows: Sequence[dict[str, Any]], eval_rows: Sequence[dict[str, Any]], *,
               lex_threshold: float = DEFAULT_THRESHOLD, encode: Encoder | None = None,
               sem_threshold: float = DEFAULT_SEM_EVAL) -> list[dict[str, Any]]:
    """Mọi cặp (dòng dữ liệu train, case đánh giá) gần nhau, theo đúng ba lớp đã dùng để lọc dpo_pool_v1:

    - "chữ":        Jaccard 4-gram ký tự giữa một lượt hỏi bất kỳ của hai bên >= lex_threshold;
    - "nghĩa":      cosine giữa cả hội thoại hai bên >= sem_threshold;
    - "lượt cuối":  cosine giữa lượt hỏi cuối của dòng train và một lượt hỏi bất kỳ của case đánh giá >= sem_threshold.

    Khác Guard.score (chỉ lấy câu tham chiếu gần nhất), hàm này liệt kê đủ mọi cặp, nên đếm được mọi case đánh giá
    bị một câu train nào đó chạm tới. Trả [{train_id, eval_id, kind, score}], mỗi (train, eval, kind) một dòng.
    """
    tids = [row_id(r, f"train{i}") for i, r in enumerate(train_rows, 1)]
    eids = [row_id(r, f"eval{i}") for i, r in enumerate(eval_rows, 1)]
    out: list[dict[str, Any]] = []
    t_grams = [[char_grams(t) for t in user_turns(r)] for r in train_rows]
    e_grams = [[char_grams(t) for t in user_turns(r)] for r in eval_rows]
    for i, tg in enumerate(t_grams):
        for j, eg in enumerate(e_grams):
            s = max((jaccard(a, b) for a in tg for b in eg), default=0.0)
            if s >= lex_threshold:
                out.append({"train_id": tids[i], "eval_id": eids[j], "kind": "chữ", "score": round(s, 3)})
    if encode is not None and train_rows and eval_rows:
        def enc(texts: list[str]) -> np.ndarray:
            return np.asarray(encode(texts), dtype=np.float32)

        dialog = enc([dialog_text(r) for r in train_rows]) @ enc([dialog_text(r) for r in eval_rows]).T
        owner, turns = [], []
        for j, r in enumerate(eval_rows):
            for t in user_turns(r):
                if t.strip():
                    owner.append(j)
                    turns.append(t)
        per_turn = enc([last_turn(r) for r in train_rows]) @ enc(turns).T
        last = np.full((len(train_rows), len(eval_rows)), -1.0, dtype=np.float32)
        for col, j in enumerate(owner):
            last[:, j] = np.maximum(last[:, j], per_turn[:, col])
        for kind, mat in (("nghĩa", dialog), ("lượt cuối", last)):
            for i, j in zip(*np.nonzero(mat >= sem_threshold), strict=True):
                out.append({"train_id": tids[i], "eval_id": eids[j], "kind": kind,
                            "score": round(float(mat[i, j]), 3)})
    return sorted(out, key=lambda p: (p["eval_id"], p["train_id"], p["kind"]))
