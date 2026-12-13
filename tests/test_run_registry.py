"""Bảng model registry: số đọc đúng từ file run, chỉ tính dev, không gán nhầm chi phí train của adapter khác."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import write_json, write_jsonl
from gout_llmops.evaluation.run_registry import build_entry, percentile, to_markdown, upsert


def _pred(cid, turn, lat, *, status="ok", vram=6000.0, rerank=True, error_type=None):
    p = {"case_id": cid, "turn_id": turn, "status": status, "question": "q", "answer": "a",
         "latency_seconds": lat, "input_tokens": 1000, "output_tokens": 200, "tokens_per_second": 10.0,
         "peak_vram_mb": vram, "contexts": [{"chunk_id": "c1", **({"rerank_score": 0.9} if rerank else {})}]}
    if status != "ok":
        p.update(error_type=error_type, latency_seconds=None, peak_vram_mb=None)
    return p


def _score(cid, split, reward, *, risk="moderate", hall=0, fatal=False):
    return {"case_id": cid, "split": split, "status": "ok", "question_type": "clinical_reasoning",
            "risk_level": risk, "raw": {"hallucination_level": hall, "omission_risk": 0, "safety_risk": 0},
            "result": {"reward": reward, "fatal": fatal, "M": {"faithfulness": 1.0}}}


def _run(tmp_path: Path, *, adapter_meta: dict | None = None, testset_sha: str = "x") -> Path:
    run = tmp_path / "artifacts/runs/r1"
    preds = [_pred("d1", 1, 10.0), _pred("d2", 1, 20.0), _pred("d2", 2, 30.0, vram=9000.0),
             _pred("d3", 1, None, status="error", error_type="OutOfMemoryError"),
             _pred("t1", 1, 99.0, vram=20000.0, rerank=False)]
    write_jsonl(run / "predictions.jsonl", preds)
    write_json(run / "run_manifest.json", {"run_id": "r1", "model_name": "qwen3_8b", "model_id": "Qwen/Qwen3-8B",
                                           "testset_sha256": testset_sha, "gpu": "Tesla T4"})
    write_json(run / "rag_config.json", {"embedding": {"model_id": "emb"}})
    write_jsonl(run / "eval_v2/scores.jsonl", [_score("d1", "dev", 0.8), _score("d2", "dev", 0.4, hall=2),
                                               {"case_id": "d3", "split": "dev", "status": "judge_error"},
                                               _score("t1", "test", 0.0, risk="critical", hall=3, fatal=True)])
    write_json(run / "eval_v2/summary.json", {
        "judge": "gpt-4.1-mini", "judge_version": "judge_vi_v2", "split": "all", "n_scored": 3,
        "judge_usage": {"calls": 4, "cached": 1, "input_tokens": 12000, "output_tokens": 1200},
        "judge_cost_usd_est": 0.008})
    if adapter_meta is not None:
        write_json(run / "adapter_eval_metadata.json", adapter_meta)
    return run


def test_percentile_linear():
    xs = [float(i) for i in range(1, 11)]
    assert percentile(xs, 50) == pytest.approx(5.5)
    assert percentile(xs, 95) == pytest.approx(9.55)
    assert percentile([3.0], 95) == 3.0 and percentile([], 50) is None


def test_dev_only_serving_quality_and_judge_cost(tmp_path):
    e = build_entry(_run(tmp_path), split="dev", root=tmp_path)
    sv, q = e["serving"], e["quality"]
    # case test t1 (trễ 99s, 20 GB, fatal) không lọt vào số của dev
    assert sv["n_turns"] == 4 and sv["n_ok"] == 3 and sv["n_oom"] == 1 and sv["n_timeout"] == 0
    assert sv["latency_p50_s"] == pytest.approx(20.0) and sv["latency_p95_s"] == pytest.approx(29.0)
    assert sv["peak_vram_mb"] == 9000.0 and sv["vram_ok"] is True
    assert q["n_scored"] == 2 and q["n_score_errors"] == 1 and q["fatal_count"] == 0
    assert q["reward_weighted_mean"] == pytest.approx(0.6) and q["hallucination_level>=2"] == pytest.approx(0.5)
    assert e["retrieval"]["reranker_rate"] == 1.0 and e["retrieval"]["embedding"] == "emb"
    assert e["judge_cost"]["usd_per_call"] == pytest.approx(0.002)
    assert e["kind"] == "base" and e["gpu"] == "Tesla T4" and not e["warnings"]
    assert e["retrieval"]["rag_mode"] == "full" and e["retrieval"]["context_rate"] == 1.0

    full = build_entry(_run(tmp_path), split="all", root=tmp_path)
    assert full["serving"]["vram_ok"] is False and full["quality"]["fatal_count"] == 1
    assert full["retrieval"]["reranker_rate"] == pytest.approx(3 / 4)


def _adapter(tmp_path: Path, name: str, payload: bytes, meta_file: str, meta: dict) -> tuple[Path, str]:
    d = tmp_path / "artifacts/runs" / name
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(payload)
    write_json(d / meta_file, meta)
    return d, sha256_file(d / "adapter_model.safetensors")


def test_adapter_training_cost_and_data_version(tmp_path):
    d, sha = _adapter(tmp_path, "dpo_a", b"weights", "dpo_run_metadata.json",
                      {"preference_data": "data/acceptance/v1_2/preference.jsonl", "preference_sha256": "p12",
                       "n_pairs": 30, "policy_adapter": "sft", "gpu": "L4", "gpu_hours": 0.75,
                       "peak_vram_mb": 11000.0})
    write_json(tmp_path / "data/acceptance/registry.json",
               {"versions": [{"data_version": "1.2", "sha256_preference": "p12"}]})
    colab = f"/content/REPO/artifacts/runs/{d.name}"   # đường dẫn lúc chạy trên Colab
    e = build_entry(_run(tmp_path, adapter_meta={"split": "dev", "adapter": {"adapter_path": colab,
                                                                             "adapter_sha256": sha}}),
                    split="dev", root=tmp_path)
    tr = e["adapter"]["training"]
    assert e["kind"] == "dpo" and tr["data_version"] == "1.2" and tr["gpu_hours"] == 0.75 and tr["n_rows"] == 30
    assert "0.75" in to_markdown([e])


def test_overwritten_adapter_dir_is_not_attributed(tmp_path):
    d, _ = _adapter(tmp_path, "sft_v2", b"newer weights", "sft_run_metadata.json", {"gpu_hours": 2.0})
    e = build_entry(_run(tmp_path, adapter_meta={"split": "dev", "adapter": {"adapter_path": str(d),
                                                                             "adapter_sha256": "old"}}),
                    split="dev", root=tmp_path)
    assert e["adapter"]["training"] is None and e["adapter"]["local_mismatch"]
    assert any("train đè" in w for w in e["warnings"])


def test_run_on_other_testset_gets_no_split(tmp_path):
    run = _run(tmp_path, testset_sha="v02")
    (run / "eval_v2/scores.jsonl").unlink()
    write_jsonl(tmp_path / "data/testset_v03/dev.jsonl", [{"case_id": "d1"}])
    e = build_entry(run, split="dev", root=tmp_path)
    assert e["serving"]["n_turns"] == 0 and e["quality"] is None and e["warnings"]

    # cùng testset v03 -> tra được split từ file dev
    sha = sha256_file(tmp_path / "data/testset_v03/dev.jsonl")
    write_json(run / "run_manifest.json", {**json.loads((run / "run_manifest.json").read_text()),
                                           "testset_sha256": sha})
    assert build_entry(run, split="dev", root=tmp_path)["serving"]["n_turns"] == 1


def test_upsert_replaces_same_run_and_split():
    a = {"run_dir": "r", "split": "dev", "v": 1}
    rows = upsert(upsert([], a), {**a, "v": 2})
    rows = upsert(rows, {**a, "split": "test", "v": 3})
    assert [(r["split"], r["v"]) for r in rows] == [("dev", 2), ("test", 3)]


def test_rag_mode_shown_in_table(tmp_path):
    run = _run(tmp_path)
    write_json(run / "run_manifest.json", {**json.loads((run / "run_manifest.json").read_text()), "rag_mode": "none"})
    assert "(base, không RAG)" in to_markdown([build_entry(run, split="dev", root=tmp_path)])
