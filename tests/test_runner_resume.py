"""Chạy tiếp một run sinh câu trả lời bị ngắt giữa chừng (Colab mất phiên): run_baseline(resume_dir=...) và
eval_adapter.find_run. Dùng engine giả, không cần GPU hay model."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

import gout_llmops.evaluation.runner as runner

ROOT = Path(__file__).resolve().parents[1]
SCOPE_DEV = ROOT / "data/scope_v3/dev.jsonl"


class Crash(BaseException):
    """Giả lập tiến trình chết (không phải lỗi sinh thường, vốn được runner bắt và ghi status=error)."""


class FakeEngine:
    calls: list[str] = []
    crash_on: str | None = None
    error_on: str | None = None

    def __init__(self, *args, **kwargs):
        pass

    def chat(self, question, history):
        if question == FakeEngine.crash_on:
            raise Crash()
        if question == FakeEngine.error_on:
            raise RuntimeError("CUDA out of memory (giả)")
        FakeEngine.calls.append(question)
        answer = f"Trả lời {len(history) // 2}: {question}"
        new_history = [*history, {"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        return {"answer": answer, "contexts": [], "latency_seconds": 0.1}, new_history


def _cases(n_single: int = 3, n_multi: int = 2) -> list[dict]:
    rows = [json.loads(line) for line in SCOPE_DEV.read_text(encoding="utf-8").splitlines() if line.strip()]
    single = [r for r in rows if r["scenario"] == "single"][:n_single]
    multi = [r for r in rows if r["scenario"] == "multi"][:n_multi]
    # xen kẽ để có hội thoại nhiều lượt ở giữa
    return [single[0], multi[0], single[1], multi[1], single[2]]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "build_backend", lambda cfg: object())
    monkeypatch.setattr(runner, "ChatEngine", FakeEngine)
    FakeEngine.calls, FakeEngine.crash_on, FakeEngine.error_on = [], None, None
    cases = _cases()
    testset = tmp_path / "cases.jsonl"
    testset.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    model_yaml = tmp_path / "model.yaml"
    model_yaml.write_text(yaml.safe_dump({"name": "fake_model", "model_id": "fake/model", "generation": {}}),
                          encoding="utf-8")
    eval_cfg = yaml.safe_load((ROOT / "configs/evaluation/baseline_v03_381.yaml").read_text(encoding="utf-8"))
    eval_cfg["testset"]["path"] = str(testset)
    eval_cfg["rag"] = {"config": str(ROOT / "configs/rag/rag_v1.yaml"),
                       "index_dir": str(ROOT / "artifacts/kb/gout_kb_v1"), "mode": "none"}
    eval_cfg["prompt"]["system"] = str(ROOT / "prompts/system_vi_v1.txt")
    eval_cfg["reward"] = {"config": str(ROOT / "configs/evaluation/heuristic_reward_v1.yaml")}
    eval_cfg["output"]["root"] = str(tmp_path / "runs")
    eval_yaml = tmp_path / "eval.yaml"
    eval_yaml.write_text(yaml.safe_dump(eval_cfg, allow_unicode=True), encoding="utf-8")
    return cases, testset, str(model_yaml), str(eval_yaml), tmp_path / "runs"


def _preds(run: Path) -> list[dict]:
    return [json.loads(line) for line in (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]


def _last_user(case: dict) -> str:
    return case["turns"][-1]["user"]


def test_resume_after_crash_only_generates_remaining_cases(setup):
    cases, _, model_yaml, eval_yaml, root = setup
    extra = {"split": "scope_v3_dev", "adapter_sha256": "abc"}
    FakeEngine.crash_on = cases[2]["turns"][0]["user"]          # chết khi đang sinh tình huống thứ ba
    with pytest.raises(Crash):
        runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, extra_manifest=extra)
    (run,) = list(root.iterdir())
    assert {p["case_id"] for p in _preds(run)} == {cases[0]["case_id"], cases[1]["case_id"]}
    assert not (run / "summary.json").exists()
    assert not list(run.glob("*.tmp"))

    FakeEngine.crash_on, FakeEngine.calls = None, []
    out = runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, resume_dir=run, extra_manifest=extra)
    assert Path(out) == run and len(list(root.iterdir())) == 1
    # chỉ sinh ba tình huống còn lại (một trong đó là hội thoại ba lượt)
    assert FakeEngine.calls == [t["user"] for c in cases[2:] for t in c["turns"]]
    preds = _preds(run)
    assert [(p["case_id"], p["turn_id"]) for p in preds] == [(c["case_id"], t["turn_id"]) for c in cases
                                                             for t in c["turns"]]
    assert all(p["status"] == "ok" for p in preds)
    manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["extra"] == extra
    assert len(manifest["resumes"]) == 1 and manifest["resumes"][0]["cases_done_before"] == 2
    assert json.loads((run / "summary.json").read_text(encoding="utf-8"))["ok"] == len(preds)
    trace = [json.loads(line) for line in (run / "retrieval_trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(trace) == len(preds)


def test_resume_regenerates_cases_with_errors(setup):
    cases, _, model_yaml, eval_yaml, root = setup
    FakeEngine.error_on = cases[1]["turns"][1]["user"]          # lượt 2 của hội thoại lỗi -> lượt 3 bị bỏ qua
    run = Path(runner.run_baseline(model_yaml, eval_yaml, enable_judge=False))
    bad = [p for p in _preds(run) if p["case_id"] == cases[1]["case_id"]]
    assert [p["status"] for p in bad] == ["ok", "error", "skipped_dependency_failure"]

    FakeEngine.error_on, FakeEngine.calls = None, []
    runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, resume_dir=run)
    assert FakeEngine.calls == [t["user"] for t in cases[1]["turns"]]   # sinh lại cả hội thoại từ lượt đầu
    assert all(p["status"] == "ok" for p in _preds(run))


def test_resume_refuses_other_protocol(setup):
    cases, testset, model_yaml, eval_yaml, root = setup
    run = Path(runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, extra_manifest={"split": "a"}))
    with pytest.raises(ValueError, match="extra"):
        runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, resume_dir=run,
                            extra_manifest={"split": "a", "adapter_sha256": "khac"})
    changed = [dict(c) for c in cases]
    changed[0] = {**changed[0], "turns": [{"turn_id": 1, "user": "Câu hỏi khác hẳn"}]}
    testset.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in changed), encoding="utf-8")
    with pytest.raises(ValueError, match="testset_sha256"):
        runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, resume_dir=run, extra_manifest={"split": "a"})


def test_resume_tolerates_truncated_checkpoint(setup):
    cases, _, model_yaml, eval_yaml, root = setup
    run = Path(runner.run_baseline(model_yaml, eval_yaml, enable_judge=False))
    lines = (run / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    (run / "predictions.jsonl").write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:15], encoding="utf-8")
    FakeEngine.calls = []
    runner.run_baseline(model_yaml, eval_yaml, enable_judge=False, resume_dir=run)
    assert FakeEngine.calls == [_last_user(cases[-1])]
    assert len(_preds(run)) == sum(len(c["turns"]) for c in cases)


def _eval_adapter():
    spec = importlib.util.spec_from_file_location("eval_adapter", ROOT / "scripts/eval_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_find_run_picks_newest_run_of_same_name_and_split(tmp_path):
    ea = _eval_adapter()

    def make(stamp, name, split):
        d = tmp_path / f"{stamp}_baseline_{name}_1"
        d.mkdir()
        (d / "run_manifest.json").write_text(json.dumps({"model_name": name, "extra": {"split": split}}))
        return d

    make("20261220T010000Z", "m", "scope_v3_dev")
    newest = make("20261220T020000Z", "m", "scope_v3_dev")
    make("20261220T030000Z", "m", "scope_v3_test")
    make("20261220T040000Z", "m_2", "scope_v3_dev")              # tên khác nhưng khớp mẫu glob
    old = tmp_path / "20261220T050000Z_baseline_m_1"              # run cũ không có extra: không chạy tiếp
    old.mkdir()
    (old / "run_manifest.json").write_text(json.dumps({"model_name": "m"}))
    assert ea.find_run(tmp_path, "m", "scope_v3_dev") == newest
    assert ea.find_run(tmp_path, "m", "dev") is None
    assert ea.find_run(tmp_path / "khong_co", "m", "dev") is None
