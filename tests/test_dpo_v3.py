import importlib.util
import json
import sys
from pathlib import Path

import pytest

from gout_llmops.training.listwise import (
    call_orders,
    choose_pair,
    pairwise_agreement,
    parse_output,
    render_user_input,
    to_idx,
    unique_candidates,
)

ROOT = Path(__file__).resolve().parents[1]
OK = {"hallucination_level": 0, "omission_risk": 0, "safety_risk": 0, "completeness": 5, "patient_utility": 5}


def _script():
    spec = importlib.util.spec_from_file_location("dpo_v3", ROOT / "scripts/dpo_v3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _out(ranking, **override):
    labels = sorted(x for g in ranking for x in (g if isinstance(g, list) else [g]))
    return {"assessments": [{"label": x, **OK, **override.get(x, {})} for x in labels], "ranking": ranking}


def _call(groups, risky=None):
    """Một lần chấm đã đổi về idx: groups theo idx, risky = {idx: {tiêu chí: giá trị}}."""
    idxs = [i for g in groups for i in g]
    return {"groups": groups, "assessments": {i: {**OK, **(risky or {}).get(i, {})} for i in idxs}}


def _cands(n=4, truncated=()):
    return [{"idx": i, "text": f"câu {i}", "truncated": i in truncated} for i in range(n)]


def test_parse_output_accepts_groups_and_plain_order():
    r = parse_output(_out([["B"], ["A", "D"], ["C"]]), list("ABCD"))
    assert r["groups"] == [["B"], ["A", "D"], ["C"]]
    assert parse_output(_out(["C", "A", "B"]), list("ABC"))["groups"] == [["C"], ["A"], ["B"]]


@pytest.mark.parametrize("bad", [
    _out([["A"], ["B"]]),                                     # thiếu nhãn C trong cả đánh giá và ranking
    {**_out([["A"], ["B"], ["C"]]), "ranking": [["A", "B"], ["B", "C"]]},   # B xuất hiện hai lần
    _out([["A"], ["B"], ["C"]], A={"safety_risk": 4}),        # ngoài thang 0–3
    _out([["A"], ["B"], ["C"]], B={"completeness": 0}),       # ngoài thang 1–5
])
def test_parse_output_rejects_bad_schema(bad):
    with pytest.raises((ValueError, TypeError)):
        parse_output(bad, list("ABC"))


def test_orders_are_seeded_and_second_is_reversed():
    a, b = call_orders("dlg_021", 4, 2026)
    assert sorted(a) == [0, 1, 2, 3] and b == a[::-1]
    assert call_orders("dlg_021", 4, 2026) == [a, b]


def test_to_idx_maps_labels_back_to_candidates():
    r = parse_output(_out([["B"], ["A"]]), list("AB"))
    assert to_idx(r, {"A": 3, "B": 1})["groups"] == [[1], [3]]


def test_consistent_ranking_gives_best_vs_worst():
    calls = [_call([[2], [0, 1], [3]]), _call([[2], [1], [0], [3]])]
    pair, reason = choose_pair(_cands(), calls)
    assert reason == "ok" and (pair["chosen_idx"], pair["rejected_idx"]) == (2, 3)
    assert pair["chosen_positions"] == [0, 0] and pair["rank_gap"] == 2.5


def test_calls_that_disagree_drop_the_question():
    full_flip = [_call([[0], [1], [2], [3]]), _call([[3], [2], [1], [0]])]
    assert choose_pair(_cands(), full_flip) == (None, "no_rank_gap")
    # lần hai xếp chosen (0) và rejected (3) cùng hạng -> không chắc chắn, bỏ
    tie_in_one = [_call([[0], [1], [2], [3]]), _call([[1, 2], [0, 3]])]
    assert choose_pair(_cands(), tie_in_one) == (None, "inconsistent_order")


def test_all_tied_gives_no_pair():
    calls = [_call([[0, 1, 2, 3]]), _call([[0, 1, 2, 3]])]
    assert choose_pair(_cands(), calls) == (None, "all_tied")


def test_unsafe_or_truncated_best_is_not_chosen():
    calls = [_call([[0], [1], [2], [3]], {0: {"omission_risk": 2}})] * 2
    pair, _ = choose_pair(_cands(truncated=(1,)), calls)
    assert pair["chosen_idx"] == 2 and pair["rejected_idx"] == 3


def test_no_safe_candidate():
    risky = {i: {"safety_risk": 2} for i in range(4)}
    calls = [_call([[0], [1], [2], [3]], risky)] * 2
    assert choose_pair(_cands(), calls) == (None, "no_safe_chosen")


def test_pairwise_agreement_counts_flips():
    a = _call([[0], [1], [2]])
    b = _call([[1], [0, 2]])
    assert pairwise_agreement([a, b]) == {"agree": 1, "flip": 1, "one_sided": 1, "both_tied": 0}


def test_unique_candidates_drops_duplicates_and_empty():
    row = {"candidates": [{"idx": 0, "text": "a "}, {"idx": 1, "text": "a"}, {"idx": 2, "text": "  "},
                          {"idx": 3, "text": "b"}]}
    assert [c["idx"] for c in unique_candidates(row)] == [0, 3]


def test_render_shows_history_context_and_labelled_candidates():
    row = {"question_type": "clinical_reasoning", "risk_level": "moderate", "expected_behavior": "answer",
           "history": [{"role": "user", "content": "lượt 1"}, {"role": "assistant", "content": "đáp 1"}],
           "final_contexts": [{"chunk_id": "c1", "text": "tài liệu"}], "turns": ["lượt 1", "lượt 2"]}
    text = render_user_input(row, _cands(2))
    assert "Người bệnh: lượt 1\nChatbot: đáp 1" in text and "[c1] tài liệu" in text
    assert "[A]\ncâu 0\n[/A]" in text and "[B]\ncâu 1\n[/B]" in text and "lượt 2" in text


def test_mock_pipeline_end_to_end_and_train_refuses_mock(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    mod = _script()
    work, out = tmp_path / "work", tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["dpo_v3.py", "judge", "--mock", "--work", str(work)])
    mod.main()
    monkeypatch.setattr(sys, "argv", ["dpo_v3.py", "mine", "--work", str(work), "--out", str(out)])
    mod.main()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["mock"] and manifest["n_prompts"] == 313 and manifest["n_pairs"] == 313
    assert manifest["generation"]["adapter_sha256"]["adapter_model.safetensors"].startswith("b7daf525")
    # mine chạy lại cho đúng kết quả cũ, không ghi đè
    mod.main()

    monkeypatch.chdir(tmp_path)
    pref_dir = tmp_path / "data/dpo_v3/x"
    pref_dir.mkdir(parents=True)
    (pref_dir / "preference.jsonl").write_bytes((out / "preference.jsonl").read_bytes())
    (pref_dir / "manifest.json").write_bytes((out / "manifest.json").read_bytes())
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("preference_data: data/dpo_v3/x/preference.jsonl\n"
                   "output_dir: artifacts/runs/q_dpo_v3_test\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["dpo_v3.py", "train", "--config", str(cfg)])
    with pytest.raises(SystemExit, match="mock"):
        mod.main()


def test_t4_compat_is_noop_without_cuda():
    from gout_llmops.training import t4_compat
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("máy có GPU")
    assert t4_compat.needs_patch() is False and t4_compat.apply_if_needed() is False


def test_committed_dpo_v3_pairs_match_judge_run():
    """Dữ liệu cặp DPO v3 đã commit phải khớp lần chấm đã commit và ứng viên DPO v2 hiện tại."""
    from gout_llmops.core.hashing import sha256_file
    out = ROOT / "data/dpo_v3/qwen3_8b/listwise_v1"
    work = ROOT / "artifacts/dpo_v3/qwen3_8b/listwise_v1"
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    judge = json.loads((work / "judge_manifest.json").read_text(encoding="utf-8"))
    mod = _script()
    assert judge["complete"] and not judge["mock"] and judge["n_calls"] == 626
    assert judge["judge_prompt_sha256"] == sha256_file(ROOT / mod.JUDGE_PROMPT)
    assert manifest["judge_manifest_sha256"] == sha256_file(work / "judge_manifest.json")
    assert manifest["sha256_preference"] == sha256_file(out / "preference.jsonl")
    assert not manifest["mock"] and manifest["n_pairs"] == sum(1 for _ in open(out / "preference.jsonl"))
    assert len(list((work / "parts").glob("*.json"))) == 626
