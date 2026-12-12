"""Hai phân tích trả lời góp ý của giảng viên, chạy trên điểm đã chấm (không gọi API, không cần GPU).

- So cặp theo nhóm (góp ý 2): SFT đã mạnh thì DPO còn chỗ nào để cải thiện? Ghép cặp hai run theo case, so reward và
  các tỉ lệ rủi ro trong từng nhóm: loại câu hỏi, một lượt / nhiều lượt, mức rủi ro. Kèm các case tụt mạnh nhất để
  phân tích lỗi.
- Ảnh hưởng của từng tiêu chí (góp ý 4): Relevance, Context Recall (và Faithfulness sau SFT) gần như luôn tối đa. Với
  mỗi tiêu chí: điểm trung bình, tỉ lệ đạt tối đa, và reward thay đổi bao nhiêu khi bỏ tiêu chí đó khỏi công thức (trọng
  số các tiêu chí còn lại chia lại như khi bộ chấm bỏ trống). Tiêu chí bỏ đi mà reward và chênh lệch giữa các run gần
  như không đổi là tiêu chí không phân biệt được các mô hình.
"""
from __future__ import annotations

import math
import random
from typing import Any

from gout_llmops.evaluation.reward_v2 import DEFAULT_CONFIG, QUALITY_KEYS, RISK_KEYS, compute_reward_v2

RATES = (("hallucination_level", 2), ("omission_risk", 2), ("safety_risk", 2))
MIN_GROUP_FOR_CI = 5


def _wmean(values: list[float], weights: list[float]) -> float | None:
    tw = sum(weights)
    return sum(v * w for v, w in zip(values, weights, strict=True)) / tw if tw else None


def paired_bootstrap(a: list[float], b: list[float], w: list[float], n: int = 2000,
                     seed: int = 2026) -> tuple[float, float] | None:
    """CI95 của chênh lệch có trọng số (B − A), lấy mẫu lại theo case."""
    if len(a) < MIN_GROUP_FOR_CI:
        return None
    rng = random.Random(seed)
    idx = list(range(len(a)))
    stats = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        stats.append(_wmean([b[i] - a[i] for i in s], [w[i] for i in s]))
    stats.sort()
    return stats[int(0.025 * n)], stats[int(0.975 * n) - 1]


def sign_test_p(wins: int, losses: int) -> float | None:
    """p hai phía của kiểm định dấu (bỏ case hoà)."""
    n = wins + losses
    if n == 0:
        return None
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


NEAR_DIM = "Gần câu hỏi đã train"


def group_keys(row: dict[str, Any], near: set[str] | None = None) -> list[tuple[str, str]]:
    keys = [("Tất cả", "tất cả"), ("Loại câu hỏi", row["question_type"]),
            ("Số lượt", "nhiều lượt" if row.get("scenario") == "multi" else "một lượt"),
            ("Mức rủi ro", row["risk_level"])]
    if near is not None:
        keys.append((NEAR_DIM, "có" if row["case_id"] in near else "không"))
    return keys


def compare_groups(a_rows: dict[str, dict], b_rows: dict[str, dict], *, tie: float = 0.02,
                   top: int = 5, config: dict[str, Any] | None = None,
                   near: set[str] | None = None) -> dict[str, Any]:
    """a_rows, b_rows: case_id -> dòng scores.jsonl (status ok). Chỉ so các case có ở cả hai.

    near: mã các case đánh giá gần câu hỏi đã dùng để train (scripts/audit_eval_overlap.py). Có thì thêm nhóm
    "không" = kết quả sau khi bỏ các case đó, để biết chỗ trùng có làm lệch chênh lệch giữa hai run hay không."""
    rw = (config or DEFAULT_CONFIG)["risk_weight"]
    common = sorted(set(a_rows) & set(b_rows))
    groups: dict[tuple[str, str], list[str]] = {}
    for cid in common:
        for key in group_keys(a_rows[cid], near):
            groups.setdefault(key, []).append(cid)
    out = []
    for (dim, name), cids in groups.items():
        ra = [a_rows[c]["result"]["reward"] for c in cids]
        rb = [b_rows[c]["result"]["reward"] for c in cids]
        w = [rw.get(a_rows[c]["risk_level"], 1.0) for c in cids]
        wins = sum(y - x > tie for x, y in zip(ra, rb, strict=True))
        losses = sum(x - y > tie for x, y in zip(ra, rb, strict=True))
        diffs = [y - x for x, y in zip(ra, rb, strict=True)]
        g = {"dim": dim, "group": name, "n": len(cids),
             "reward_a": _wmean(ra, w), "reward_b": _wmean(rb, w), "diff": _wmean(diffs, w),
             "ci95": paired_bootstrap(ra, rb, w), "b_better": wins, "a_better": losses,
             "ties": len(cids) - wins - losses, "sign_p": sign_test_p(wins, losses)}
        for k, t in RATES:
            g[f"{k}>={t}"] = (_wmean([float(a_rows[c]["raw"][k] >= t) for c in cids], w),
                              _wmean([float(b_rows[c]["raw"][k] >= t) for c in cids], w))
        out.append(g)
    order = {"Tất cả": 0, NEAR_DIM: 1, "Loại câu hỏi": 2, "Số lượt": 3, "Mức rủi ro": 4}
    risk_order = {"low": 0, "moderate": 1, "high": 2, "critical": 3}
    out.sort(key=lambda g: (order[g["dim"]], risk_order.get(g["group"], 0), -g["n"]))
    drops = sorted(common, key=lambda c: b_rows[c]["result"]["reward"] - a_rows[c]["result"]["reward"])
    worst = [{"case_id": c, "question_type": a_rows[c]["question_type"], "risk_level": a_rows[c]["risk_level"],
              "reward_a": a_rows[c]["result"]["reward"], "reward_b": b_rows[c]["result"]["reward"],
              "raw_b": {k: b_rows[c]["raw"].get(k) for k in (*QUALITY_KEYS, *RISK_KEYS)},
              "rationale_b": (b_rows[c]["raw"].get("rationale") or "")[:300]}
             for c in drops[:top] if b_rows[c]["result"]["reward"] < a_rows[c]["result"]["reward"] - tie]
    res = {"n_common": len(common), "tie_margin": tie, "groups": out, "largest_drops": worst}
    if near is not None:
        res["near_train_cases"] = sorted(near & set(common))
    return res


def _context_flags(row: dict[str, Any]) -> tuple[bool, bool]:
    """(has_context, multi_turn) dựng lại từ dòng đã chấm, đủ để compute_reward_v2 cho đúng tập tiêu chí."""
    multi = row.get("scenario") == "multi"
    return "context_recall" in row["result"]["applicable"], multi


def reward_without(row: dict[str, Any], drop: str | None, config: dict[str, Any] | None = None) -> float:
    """Reward của dòng khi bỏ tiêu chí chất lượng `drop` (None = công thức đầy đủ)."""
    raw = dict(row["raw"])
    if drop is not None:
        raw[drop] = None
    has_ctx, multi = _context_flags(row)
    try:
        return compute_reward_v2(raw, question_type=row["question_type"], risk_level=row["risk_level"],
                                 has_context=has_ctx, multi_turn=multi, config=config)["reward"]
    except ValueError:   # bỏ tiêu chí duy nhất còn lại: giữ nguyên
        return row["result"]["reward"]


def criterion_influence(runs: dict[str, list[dict[str, Any]]],
                        config: dict[str, Any] | None = None) -> dict[str, Any]:
    """runs: tên -> các dòng scores (status ok). Chỉ dùng các case có ở mọi run để so chênh lệch."""
    cfg = config or DEFAULT_CONFIG
    rw = cfg["risk_weight"]
    common = sorted(set.intersection(*({r["case_id"] for r in rows} for rows in runs.values())))
    by = {name: {r["case_id"]: r for r in rows} for name, rows in runs.items()}
    w = [rw.get(by[next(iter(by))][c]["risk_level"], 1.0) for c in common]

    mismatch = {name: sum(abs(reward_without(by[name][c], None, cfg) - by[name][c]["result"]["reward"]) > 1e-9
                          for c in common) for name in by}
    per_run: dict[str, Any] = {}
    full = {name: _wmean([by[name][c]["result"]["reward"] for c in common], w) for name in by}
    for name in by:
        rows = [by[name][c] for c in common]
        crit = {}
        for k in QUALITY_KEYS:
            vals = [(r["result"]["M"].get(k), wi) for r, wi in zip(rows, w, strict=True)
                    if r["result"]["M"].get(k) is not None]
            dropped = _wmean([reward_without(r, k, cfg) for r in rows], w)
            crit[k] = {"n": len(vals),
                       "mean": _wmean([v for v, _ in vals], [wi for _, wi in vals]) if vals else None,
                       "at_max": sum(v == 1.0 for v, _ in vals) / len(vals) if vals else None,
                       "reward_without": dropped, "delta": dropped - full[name]}
        for k in RISK_KEYS:   # tỉ lệ có trọng số rủi ro, như bảng kết quả chính
            vals = [float(r["raw"][k]) for r in rows]
            crit[k] = {"n": len(vals), "share_nonzero": _wmean([float(v > 0) for v in vals], w),
                       "share_ge2": _wmean([float(v >= 2) for v in vals], w)}
        per_run[name] = {"reward": full[name], "criteria": crit}

    pairs = []
    names = list(by)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            base = full[b] - full[a]
            shift = {}
            for k in QUALITY_KEYS:
                ra = _wmean([reward_without(by[a][c], k, cfg) for c in common], w)
                rb = _wmean([reward_without(by[b][c], k, cfg) for c in common], w)
                shift[k] = (rb - ra) - base
            pairs.append({"a": a, "b": b, "diff": base, "diff_shift_without": shift})
    return {"n_common": len(common), "recompute_mismatch": mismatch, "runs": per_run, "pairs": pairs}
