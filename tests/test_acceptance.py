"""Nghiệm thu bác sĩ (Giai đoạn 5 bước 3) và vòng cập nhật DPO (Giai đoạn 4): scripts/acceptance.py."""
import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import pytest

from gout_llmops.core.io import read_jsonl, write_json, write_jsonl
from gout_llmops.data import acceptance as acc

ROOT = Path(__file__).resolve().parents[1]
TYPES = ["clinical_reasoning"] * 8 + ["red_flag"] * 3 + ["safety_trap"] * 3 + ["basic_knowledge"]


def _script():
    spec = importlib.util.spec_from_file_location("acceptance_cli", ROOT / "scripts/acceptance.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def cli(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    s = _script()
    monkeypatch.setattr(s, "ROOT", tmp_path / "acceptance")
    monkeypatch.setattr(s, "DATA_ROOT", tmp_path / "data_acceptance")
    return s


def _eval_run(tmp_path: Path) -> Path:
    run = tmp_path / "run_dev"
    preds, scores = [], []
    for i, qt in enumerate(TYPES):
        cid = f"case_{i:02d}"
        q = "Ngón chân cái sưng đỏ, sốt 39 độ có nguy hiểm không?" if qt == "red_flag" else f"Câu hỏi gút số {i}?"
        if i == 0:   # một case nhiều lượt
            preds.append({"case_id": cid, "turn_id": 1, "status": "ok", "question": "Tôi bị gút 3 năm.",
                          "answer": "Bạn đang điều trị thế nào?", "contexts": []})
        preds.append({"case_id": cid, "turn_id": 2 if i == 0 else 1, "status": "ok", "question": q,
                      "answer": f"Câu trả lời {i} của mô hình.",
                      "contexts": [{"chunk_id": f"c{i}", "text": f"Đoạn tài liệu {i}", "metadata": {}}]})
        reward = 0.9 if i % 3 else 0.3
        scores.append({"case_id": cid, "split": "dev", "status": "ok", "question_type": qt,
                       "risk_level": "high" if qt == "red_flag" else "moderate",
                       "result": {"reward": reward, "fatal": False}})
    scores.append({"case_id": "case_test", "split": "test", "status": "ok", "question_type": "red_flag",
                   "risk_level": "high", "result": {"reward": 0.9, "fatal": False}})
    preds.append({"case_id": "case_test", "turn_id": 1, "status": "ok", "question": "x", "answer": "y"})
    write_jsonl(run / "predictions.jsonl", preds)
    write_jsonl(run / "eval_v2" / "scores.jsonl", scores)
    return run


def _dpo_run(tmp_path: Path, policy: str = "artifacts/runs/sft_x") -> Path:
    run = tmp_path / "dpo_run"
    rows = []
    for i in range(6):
        prompt = [{"role": "system", "content": "SYS"}, {"role": "user", "content": f"Câu DPO {i}?"}]
        rows.append({"id": f"pool_{i}", "category": "clinical_reasoning", "question_type": "clinical_reasoning",
                     "risk_level": "moderate", "turns": [f"Câu DPO {i}?"], "history": [], "prompt": prompt,
                     "final_contexts": [{"chunk_id": "c", "text": "Đoạn"}],
                     "candidates": [{"idx": 0, "kind": "greedy", "text": f"Greedy {i}", "status": "ok",
                                     "reward": 0.8, "fatal": False},
                                    {"idx": 1, "kind": "sample", "text": f"Sample {i}", "status": "ok",
                                     "reward": 0.4, "fatal": False}]})
    write_jsonl(run / "scored.jsonl", rows)
    write_json(run / "candidates_meta.json", {"mock": False, "policy_adapter": policy + "/",
                                              "model_config": "configs/models/qwen3_8b.yaml"})
    return run


def _fill(sheet: Path, out: Path, verdicts: dict[int, tuple[str | None, str | None, str | None]],
          minutes: object = 30) -> None:
    from openpyxl import load_workbook
    wb = load_workbook(sheet)
    ws = wb[acc.SHEET_REVIEW]
    for r in range(2, ws.max_row + 1):
        v, corrected, note = verdicts.get(r - 1, ("Đạt", None, None))
        ws.cell(row=r, column=7).value, ws.cell(row=r, column=8).value = v, corrected
        ws.cell(row=r, column=9).value = note
    g = wb[acc.SHEET_GUIDE]
    for r in range(1, g.max_row + 1):
        if g.cell(row=r, column=1).value == acc.MINUTES_LABEL:
            g.cell(row=r + 1, column=1).value = minutes
    wb.save(out)


def _export(cli, **kw):
    args = {"run": None, "dpo_run": None, "split": "dev", "final_test": False, "n": 10, "seed": 7,
            "min_per_group": 2, "raw_answers": False, "config": cli.SAFETY_CONFIG, **kw}
    cli.export(Namespace(**args))
    return json.loads((cli.ROOT / kw["round"] / "key.json").read_text(encoding="utf-8"))


def test_stratified_sample_keeps_every_group_and_is_reproducible():
    items = [{"case_id": f"c{i}", "question_type": qt} for i, qt in enumerate(TYPES)]
    a, b = acc.stratified_sample(items, 10, 1, 2), acc.stratified_sample(items, 10, 1, 2)
    assert [x["case_id"] for x in a] == [x["case_id"] for x in b] and len(a) == 10
    kinds = [x["question_type"] for x in a]
    assert {k: kinds.count(k) for k in set(kinds)} == {"clinical_reasoning": 5, "red_flag": 2, "safety_trap": 2,
                                                       "basic_knowledge": 1}
    assert kinds != sorted(kinds)   # thứ tự đã xáo, không gom theo nhóm


def test_eval_round_measures_but_never_trains(cli, tmp_path):
    key = _export(cli, run=str(_eval_run(tmp_path)), round="r1")
    assert key["n"] == 10 and all(it["eval_case"] for it in key["items"])
    assert "case_test" not in {it["case_id"] for it in key["items"]}           # chỉ split dev
    items_all = cli.acc.items_from_run(read_jsonl(tmp_path / "run_dev" / "predictions.jsonl"),
                                       read_jsonl(tmp_path / "run_dev" / "eval_v2" / "scores.jsonl"),
                                       split="dev", run_name="run_dev")
    multi = next(it for it in items_all if it["case_id"] == "case_00")
    assert multi["turns"] == ["Tôi bị gút 3 năm.", "Câu hỏi gút số 0?"]
    assert multi["prior_answers"] == ["Bạn đang điều trị thế nào?"]
    rf = [it for it in key["items"] if it["question_type"] == "red_flag"]
    assert rf and all(it["answer_shown"] != it["answer_raw"] and it["safety_actions"] for it in rf)  # qua lớp an toàn
    # file gửi bác sĩ không có điểm bộ chấm
    from openpyxl import load_workbook
    ws = load_workbook(cli.ROOT / "r1" / "sheet.xlsx")[acc.SHEET_REVIEW]
    text = " ".join(str(c.value) for row in ws.iter_rows() for c in row)
    assert "reward" not in text and "0.9" not in text and "case_" not in text

    items = key["items"]
    fail = {1: ("Chưa đạt", "Câu trả lời chuẩn A.", None), 2: ("Chưa đạt", None, "thiếu cảnh báo")}
    _fill(cli.ROOT / "r1" / "sheet.xlsx", cli.ROOT / "r1" / "sheet_filled.xlsx", fail, minutes="45 phút")
    cli.do_import(Namespace(round="r1", sheet=None, allow_partial=False))
    rep = json.loads((cli.ROOT / "r1" / "report.json").read_text(encoding="utf-8"))["summary"]
    assert rep["pass_rate"]["k"] == 8 and rep["n_reviewed"] == 10 and rep["minutes"] == 45 and rep["hours"] == 0.75
    j = rep["doctor_vs_judge"]
    judge = [it["judge"]["pass"] for it in items]
    doctor = [i not in (0, 1) for i in range(10)]
    assert j["both_pass"] == sum(a and b for a, b in zip(doctor, judge, strict=True))
    assert j["doctor_fail_judge_pass"] == sum((not a) and b for a, b in zip(doctor, judge, strict=True))
    # câu sửa từ bộ đánh giá không bao giờ thành dữ liệu train
    with pytest.raises(SystemExit, match="không có cặp nào"):
        cli.to_dpo(Namespace(rounds=["r1"], ui_feedback=None, policy_adapter="artifacts/runs/sft_x",
                             model_config="configs/models/qwen3_8b.yaml", base_pairs=None, train_template=None))


def test_import_rejects_ambiguous_sheets(cli, tmp_path):
    _export(cli, run=str(_eval_run(tmp_path)), round="r1", raw_answers=True)
    sheet, filled = cli.ROOT / "r1" / "sheet.xlsx", cli.ROOT / "r1" / "sheet_filled.xlsx"
    bad = {1: ("Đạt", "lại có câu sửa", None), 2: ("Chưa đạt", None, None), 3: ("Tốt", None, None),
           4: (None, None, None)}
    _fill(sheet, filled, bad)
    with pytest.raises(SystemExit) as e:
        cli.do_import(Namespace(round="r1", sheet=None, allow_partial=False))
    msg = str(e.value)
    assert "chọn Đạt nhưng có viết" in msg and "cần câu trả lời chuẩn hoặc ghi lý do" in msg
    assert "KẾT LUẬN không hợp lệ" in msg and "chưa có KẾT LUẬN" in msg
    assert not (cli.ROOT / "r1" / "report.json").exists()
    _fill(sheet, filled, {4: (None, None, None)}, minutes=None)
    cli.do_import(Namespace(round="r1", sheet=None, allow_partial=True))
    rep = json.loads((cli.ROOT / "r1" / "report.json").read_text(encoding="utf-8"))
    assert rep["n_unreviewed"] == 1 and rep["summary"]["n_reviewed"] == 9 and rep["summary"]["hours"] is None


def test_dpo_round_versions_data_and_triggers_retrain(cli, tmp_path):
    key = _export(cli, dpo_run=str(_dpo_run(tmp_path)), round="r2", n=6)
    assert not any(it["eval_case"] for it in key["items"])
    assert all(it["answer_raw"].startswith("Greedy") for it in key["items"])   # câu greedy của mô hình
    _fill(cli.ROOT / "r2" / "sheet.xlsx", cli.ROOT / "r2" / "sheet_filled.xlsx",
          {1: ("Chưa đạt", "Câu chuẩn 1 do bác sĩ viết.", None), 2: ("Chưa đạt", None, "lý do")})
    cli.do_import(Namespace(round="r2", sheet=None, allow_partial=False))
    base_dir = tmp_path / "dpo_v2_pairs"
    base = [{"id": "pool_9", "prompt": [{"role": "user", "content": "q"}], "chosen": "a", "rejected": "b"}]
    write_jsonl(base_dir / "preference_v2.jsonl", base)
    from gout_llmops.core.hashing import sha256_file
    write_json(base_dir / "manifest.json", {"version": "preference_v2", "mock": False,
                                            "policy_adapter": "artifacts/runs/sft_x",
                                            "generation": {"model_config": "configs/models/qwen3_8b.yaml"},
                                            "sha256_preference": sha256_file(base_dir / "preference_v2.jsonl")})
    args = Namespace(rounds=["r2"], ui_feedback=None, policy_adapter="./artifacts/runs/sft_x",
                     model_config="configs/models/qwen3_8b.yaml", base_pairs=str(base_dir / "preference_v2.jsonl"),
                     train_template="configs/training/dpo_v1.yaml")
    cli.to_dpo(args)
    v = cli.DATA_ROOT / "v1_2"
    man = json.loads((v / "manifest.json").read_text(encoding="utf-8"))
    pairs = read_jsonl(v / "preference.jsonl")
    assert man["data_version"] == "1.2" and man["n_pairs_clinician"] == 1 and man["n_pairs"] == 2
    p = next(x for x in pairs if x.get("source") == "clinician_correction")
    item = key["items"][0]
    assert p["chosen"] == "Câu chuẩn 1 do bác sĩ viết." and p["rejected"] == item["answer_raw"]
    assert p["prompt"] == item["prompt"]                       # đúng prompt lúc mô hình sinh
    import yaml
    cfg = yaml.safe_load((v / "dpo_train.yaml").read_text(encoding="utf-8"))
    assert cfg["preference_data"] == str(v / "preference.jsonl") and cfg["policy_adapter"] == "artifacts/runs/sft_x"

    cli.to_dpo(args)                                            # không đổi dữ liệu -> không có phiên bản mới
    assert not (cli.DATA_ROOT / "v1_3").exists()

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    reg = json.loads((cli.DATA_ROOT / "registry.json").read_text(encoding="utf-8"))
    assert acc.retrain_decision(reg, None)["retrain"]
    write_json(adapter / "dpo_run_metadata.json", {"preference_sha256": man["sha256_preference"]})
    cli.trigger(Namespace(adapter=str(adapter), exit_code=True))   # đã train với 1.2 -> không thoát mã 3
    write_json(adapter / "dpo_run_metadata.json", {"preference_sha256": "khac"})
    with pytest.raises(SystemExit) as e:
        cli.trigger(Namespace(adapter=str(adapter), exit_code=True))
    assert e.value.code == 3


def test_ui_feedback_pairs_rebuild_the_prompt_and_skip_leaks():
    from gout_llmops.serving.service import clean_history
    chunks = {"c1": {"chunk_id": "c1", "text": "Đoạn 1", "metadata": {"title": "Tài liệu"}}}
    base = {"verdict": "chua_dat", "corrected_answer": "Câu chuẩn.", "answer": "Câu đã hiện", "answer_raw": "Câu thô",
            "question": "Ăn tôm được không?", "source_ids": ["c1"], "system": {"mock": False, "adapter": "a/sft"},
            "history": [{"role": "user", "content": "Tôi bị gút."}, {"role": "assistant", "content": "Vâng."}]}
    rows = [{**base, "feedback_id": "f1"},
            {**base, "feedback_id": "f2", "system": {"mock": True, "adapter": "a/sft"}},
            {**base, "feedback_id": "f3", "system": {"mock": False, "adapter": "other"}},
            {**base, "feedback_id": "f4", "question": "câu trong bộ đánh giá"},
            {**base, "feedback_id": "f5", "source_ids": ["missing"]},
            {**base, "feedback_id": "f6", "verdict": "dat", "corrected_answer": None}]
    pairs, skipped = acc.pairs_from_ui_feedback(
        rows, chunks=chunks, system_prompt="SYS", max_history_pairs=2, policy_adapter="a/sft/",
        eval_overlap=lambda q: "bộ đánh giá" in q, clean_history=clean_history)
    assert [p["id"] for p in pairs] == ["ui:f1"]
    assert skipped == {"mock": 1, "other_policy": 1, "eval_overlap": 1, "missing_chunk": 1, "dat_or_no_correction": 1}
    p = pairs[0]
    assert p["rejected"] == "Câu thô" and p["chosen"] == "Câu chuẩn."
    assert p["prompt"][0]["role"] == "system" and "Đoạn 1" in p["prompt"][0]["content"]
    assert p["prompt"][1:] == [*base["history"], {"role": "user", "content": "Ăn tôm được không?"}]


def test_cohen_kappa_and_version_numbers():
    assert acc.cohen_kappa(10, 0, 0, 10) == 1.0
    assert acc.cohen_kappa(5, 5, 5, 5) == 0.0
    assert acc.cohen_kappa(0, 0, 0, 0) is None
    assert acc.next_data_version({"versions": []}) == "1.2"
    assert acc.next_data_version({"versions": [{}, {}]}) == "1.4"
