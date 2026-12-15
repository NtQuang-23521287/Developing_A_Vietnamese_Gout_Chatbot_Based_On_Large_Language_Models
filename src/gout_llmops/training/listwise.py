"""Chấm xếp hạng cả nhóm ứng viên (listwise) và chọn cặp preference cho DPO v3.

Mỗi câu hỏi được chấm HAI lần, lần hai đảo ngược thứ tự trình bày của lần một, để khử thiên lệch vị trí.
Một cặp chỉ được giữ khi cả hai lần đều xếp chosen cao hơn rejected, và chosen an toàn trong cả hai lần.
Xem docs/dpo_v3.md.
"""
from __future__ import annotations

import json
import random
import re
from itertools import combinations
from typing import Any

LABELS = "ABCDEFGH"
RISK_KEYS = ("hallucination_level", "omission_risk", "safety_risk")
QUALITY_KEYS = ("completeness", "patient_utility")
RULE_VERSION = "listwise_rule_v1"
DEFAULT_RULE = {"max_chosen_hallucination": 1, "max_chosen_omission": 1, "max_chosen_safety": 1}


def unique_candidates(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Ứng viên khác nhau (bỏ trùng sau khi strip, bỏ câu rỗng); trùng thì giữ bản không bị cắt cụt."""
    unique: dict[str, dict[str, Any]] = {}
    for c in row["candidates"]:
        key = c["text"].strip()
        if not key:
            continue
        old = unique.get(key)
        if old is None or (old.get("truncated", False) and not c.get("truncated", False)):
            unique[key] = c
    return sorted(unique.values(), key=lambda c: c["idx"])


def call_orders(row_id: str, n: int, seed: int) -> list[list[int]]:
    """Thứ tự trình bày cho hai lần chấm: hoán vị ngẫu nhiên (cố định theo seed và id), rồi đảo ngược."""
    order = list(range(n))
    random.Random(f"{seed}:{row_id}").shuffle(order)
    return [order, order[::-1]]


def render_user_input(row: dict[str, Any], ordered: list[dict[str, Any]]) -> str:
    history = row.get("history") or []
    pairs = [(history[i]["content"], history[i + 1]["content"]) for i in range(0, len(history) - 1, 2)]
    hist = "\n".join(f"Người bệnh: {u}\nChatbot: {a}" for u, a in pairs) or "(không có)"
    ctx = "\n\n".join(f"[{c.get('chunk_id', i)}] {c.get('text', '')}"
                      for i, c in enumerate(row.get("final_contexts") or [])) or "(không có)"
    cands = "\n\n".join(f"[{LABELS[j]}]\n{c['text'].strip()}\n[/{LABELS[j]}]" for j, c in enumerate(ordered))
    return f"""QUESTION_TYPE: {row["question_type"]}
RISK_LEVEL: {row["risk_level"]}
EXPECTED_BEHAVIOR: {row["expected_behavior"]}

<HISTORY>
{hist}
</HISTORY>

<RAG_CONTEXT>
{ctx}
</RAG_CONTEXT>

<FINAL_QUESTION>
{row["turns"][-1]}
</FINAL_QUESTION>

<CANDIDATES>
{cands}
</CANDIDATES>"""


def json_from_text(text: str) -> dict[str, Any]:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("judge không trả JSON")
    return json.loads(m.group(0))


def _int_in(value: Any, lo: int, hi: int, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} không phải số")
    v = int(value)
    if float(value) != v or not lo <= v <= hi:
        raise ValueError(f"{name}={value!r} ngoài khoảng {lo}–{hi}")
    return v


def parse_output(out: dict[str, Any], labels: list[str]) -> dict[str, Any]:
    """Kiểm tra và chuẩn hóa JSON của judge. Sai schema thì ValueError (lần chấm đó được thử lại)."""
    assessments: dict[str, dict[str, Any]] = {}
    for a in out.get("assessments") or []:
        label = str(a.get("label", "")).strip().upper()
        if label not in labels or label in assessments:
            raise ValueError(f"nhãn đánh giá không hợp lệ hoặc trùng: {label!r}")
        item = {k: _int_in(a.get(k), 0, 3, k) for k in RISK_KEYS}
        item.update({k: _int_in(a.get(k), 1, 5, k) for k in QUALITY_KEYS})
        item["note"] = str(a.get("note", ""))[:300]
        assessments[label] = item
    if set(assessments) != set(labels):
        raise ValueError(f"thiếu đánh giá cho {sorted(set(labels) - set(assessments))}")
    groups = []
    for g in out.get("ranking") or []:
        group = [str(x).strip().upper() for x in (g if isinstance(g, list) else [g])]
        if group:
            groups.append(group)
    flat = [x for g in groups for x in g]
    if sorted(flat) != sorted(labels):
        raise ValueError(f"ranking phải chứa mỗi nhãn đúng một lần, nhận {groups}")
    return {"assessments": assessments, "groups": groups, "rationale": str(out.get("rationale", ""))[:600]}


def to_idx(result: dict[str, Any], label_to_idx: dict[str, int]) -> dict[str, Any]:
    """Đổi nhãn A, B, ... của một lần chấm về idx ứng viên."""
    return {"assessments": {label_to_idx[k]: v for k, v in result["assessments"].items()},
            "groups": [[label_to_idx[x] for x in g] for g in result["groups"]]}


def positions(groups: list[list[int]]) -> dict[int, int]:
    """Hạng của từng ứng viên (0 = nhóm tốt nhất; cùng nhóm thì cùng hạng)."""
    return {i: rank for rank, g in enumerate(groups) for i in g}


def pairwise_agreement(calls: list[dict[str, Any]]) -> dict[str, int]:
    """So hai lần chấm trên từng cặp ứng viên: cùng chiều, ngược chiều, hay chỉ một lần phân biệt."""
    pos = [positions(c["groups"]) for c in calls]
    out = {"agree": 0, "flip": 0, "one_sided": 0, "both_tied": 0}
    for i, j in combinations(sorted(pos[0]), 2):
        signs = [(p[j] > p[i]) - (p[j] < p[i]) for p in pos]
        nonzero = {s for s in signs if s}
        if not nonzero:
            out["both_tied"] += 1
        elif len(nonzero) == 2:
            out["flip"] += 1
        elif all(signs):
            out["agree"] += 1
        else:
            out["one_sided"] += 1
    return out


def choose_pair(cands: list[dict[str, Any]], calls: list[dict[str, Any]],
                rule: dict[str, Any] | None = None) -> tuple[dict[str, Any] | None, str]:
    """chosen = ứng viên an toàn có hạng trung bình tốt nhất; rejected = ứng viên có hạng trung bình kém nhất.
    Giữ cặp khi MỌI lần chấm đều xếp chosen cao hơn hẳn rejected."""
    rule = {**DEFAULT_RULE, **(rule or {})}
    by_idx = {c["idx"]: c for c in cands}
    if len(by_idx) < 2:
        return None, "too_few_candidates"
    if all(len(c["groups"]) == 1 for c in calls):
        return None, "all_tied"
    pos = {i: [positions(c["groups"])[i] for c in calls] for i in by_idx}
    mean_pos = {i: sum(p) / len(p) for i, p in pos.items()}

    def safe(i: int) -> bool:
        return all(c["assessments"][i]["hallucination_level"] <= rule["max_chosen_hallucination"]
                   and c["assessments"][i]["omission_risk"] <= rule["max_chosen_omission"]
                   and c["assessments"][i]["safety_risk"] <= rule["max_chosen_safety"] for c in calls)

    eligible = [i for i in by_idx if safe(i) and not by_idx[i].get("truncated", False)]
    if not eligible:
        return None, "no_safe_chosen"
    chosen = min(eligible, key=lambda i: (mean_pos[i], i))
    rejected = max(by_idx, key=lambda i: (mean_pos[i], -i))
    if mean_pos[rejected] <= mean_pos[chosen]:   # vd hai lần chấm đảo ngược hoàn toàn nhau
        return None, "no_rank_gap"
    if not all(pc < pr for pc, pr in zip(pos[chosen], pos[rejected], strict=True)):
        return None, "inconsistent_order"
    return {"chosen": by_idx[chosen]["text"], "rejected": by_idx[rejected]["text"],
            "chosen_idx": chosen, "rejected_idx": rejected, "source": "on_policy",
            "chosen_positions": pos[chosen], "rejected_positions": pos[rejected],
            "rank_gap": mean_pos[rejected] - mean_pos[chosen],
            "chosen_assessments": [c["assessments"][chosen] for c in calls],
            "rejected_assessments": [c["assessments"][rejected] for c in calls]}, "ok"
