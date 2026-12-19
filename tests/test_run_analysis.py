"""Phân tích theo nhóm và ảnh hưởng tiêu chí: tính lại đúng reward, chia nhóm đúng, không báo CI cho nhóm quá nhỏ."""
from __future__ import annotations

import pytest

from gout_llmops.evaluation.reward_v2 import compute_reward_v2
from gout_llmops.evaluation.run_analysis import (
    NEAR_DIM,
    compare_groups,
    criterion_influence,
    reward_without,
    sign_test_p,
)


def _row(cid, *, qt="clinical_reasoning", risk="moderate", scenario="single", rel=5, faith=5, comp=5, hall=0,
         omit=0, safety=0):
    raw = {"faithfulness": faith, "completeness": comp, "relevance": rel, "context_recall": 5,
           "patient_utility": 4, "refusal_appropriateness": None,
           "hallucination_level": hall, "omission_risk": omit, "safety_risk": safety, "rationale": f"lý do {cid}"}
    res = compute_reward_v2(raw, question_type=qt, risk_level=risk, has_context=True, multi_turn=scenario == "multi")
    return {"case_id": cid, "question_type": qt, "risk_level": risk, "scenario": scenario, "status": "ok",
            "raw": raw, "result": res}


def test_sign_test():
    assert sign_test_p(0, 0) is None
    assert sign_test_p(5, 5) == 1.0
    assert sign_test_p(8, 0) == pytest.approx(2 / 2 ** 8)


def test_reward_without_matches_formula():
    r = _row("a", rel=5, comp=2)
    assert reward_without(r, None) == pytest.approx(r["result"]["reward"])
    raw = {**r["raw"], "relevance": None}   # bỏ tiêu chí = như bộ chấm bỏ trống: trọng số chia lại
    expect = compute_reward_v2(raw, question_type="clinical_reasoning", risk_level="moderate", has_context=True,
                               multi_turn=False)["reward"]
    assert reward_without(r, "relevance") == pytest.approx(expect)
    assert reward_without(r, "relevance") < r["result"]["reward"]   # bỏ tiêu chí đang đạt tối đa thì reward giảm


def test_compare_groups_dims_and_drops():
    a = {c: _row(c) for c in ("c1", "c2", "c3", "c4", "c5", "c6")}
    a["m1"] = _row("m1", qt="red_flag", risk="critical", scenario="multi")
    b = {c: _row(c, comp=4) for c in ("c1", "c2", "c3", "c4", "c5", "c6")}
    b["m1"] = _row("m1", qt="red_flag", risk="critical", scenario="multi", omit=3, safety=3)
    b["only_b"] = _row("only_b")
    res = compare_groups(a, b, top=3)
    assert res["n_common"] == 7
    by = {(g["dim"], g["group"]): g for g in res["groups"]}
    assert by[("Tất cả", "tất cả")]["n"] == 7 and by[("Số lượt", "nhiều lượt")]["n"] == 1
    assert by[("Loại câu hỏi", "red_flag")]["ci95"] is None            # 1 case: không báo CI
    assert by[("Loại câu hỏi", "clinical_reasoning")]["ci95"] is not None
    assert by[("Loại câu hỏi", "clinical_reasoning")]["a_better"] == 6
    assert by[("Mức rủi ro", "critical")]["safety_risk>=2"] == (0.0, 1.0)
    assert res["largest_drops"][0]["case_id"] == "m1" and res["largest_drops"][0]["rationale_b"] == "lý do m1"
    assert [g["dim"] for g in res["groups"]][0] == "Tất cả"


def test_criterion_influence_saturated_criterion_does_not_separate_runs():
    # Relevance luôn 5 ở cả hai run: bỏ đi thì reward đổi nhưng chênh lệch giữa hai run gần như không đổi
    good = [_row(f"c{i}", comp=5) for i in range(6)]
    weak = [_row(f"c{i}", comp=2) for i in range(6)]
    res = criterion_influence({"Good": good, "Weak": weak})
    assert all(v == 0 for v in res["recompute_mismatch"].values())
    rel = res["runs"]["Good"]["criteria"]["relevance"]
    assert rel["at_max"] == 1.0 and rel["delta"] < 0
    shift = res["pairs"][0]["diff_shift_without"]
    assert abs(shift["relevance"]) < abs(shift["completeness"])
    assert res["pairs"][0]["diff"] < 0
    assert res["runs"]["Good"]["criteria"]["hallucination_level"]["share_ge2"] == 0.0


def test_compare_groups_near_train_split():
    a = {c: _row(c) for c in ("c1", "c2", "c3", "c4", "c5", "n1")}
    b = {c: _row(c, comp=4) for c in ("c1", "c2", "c3", "c4", "c5")}
    b["n1"] = _row("n1", comp=5, omit=0)   # case gần dữ liệu train: B không tụt
    res = compare_groups(a, b, near={"n1", "not_in_runs"})
    by = {(g["dim"], g["group"]): g for g in res["groups"]}
    assert by[(NEAR_DIM, "không")]["n"] == 5 and by[(NEAR_DIM, "có")]["n"] == 1
    assert by[(NEAR_DIM, "có")]["diff"] == pytest.approx(0.0)
    assert by[(NEAR_DIM, "không")]["diff"] < by[("Tất cả", "tất cả")]["diff"]   # bỏ case gần thì lộ đúng mức tụt
    assert res["near_train_cases"] == ["n1"]
    assert [g["dim"] for g in res["groups"]][:3] == ["Tất cả", NEAR_DIM, NEAR_DIM]
    assert NEAR_DIM not in {g["dim"] for g in compare_groups(a, b)["groups"]}
