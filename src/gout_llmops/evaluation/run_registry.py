"""Bảng model registry: mỗi run đánh giá thành một dòng gồm chất lượng, chi phí phục vụ và chi phí huấn luyện.

Đề cương (Giai đoạn 1.3): mỗi lần chạy harness ghi độ trễ P50/P95, số token vào/ra, GPU và VRAM đỉnh, số token của
mô hình giám khảo, timeout/OOM vào cùng một bảng. Giai đoạn 2: mô hình chọn phải chạy dưới 15 GB VRAM. Giai đoạn 3:
ghi GPU-giờ của lần huấn luyện.

Mọi số đọc từ file run đã lưu (predictions.jsonl, eval_v2/, metadata của adapter), không đọc config: config có thể
khác thực tế (vd reranker bật trong config nhưng nạp lỗi). Bảng dựng lại được bất cứ lúc nào từ các thư mục run.
"""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl
from gout_llmops.evaluation.protocol_check import retrieval_profile
from gout_llmops.evaluation.reward_v2 import aggregate

REGISTRY_VERSION = "run_registry_v1"
SPLIT_FILES = {"dev": "data/testset_v03/dev.jsonl", "test": "data/testset_v03/test.jsonl"}
V03_ALL = "data/testset_v03/cases_all.jsonl"
VRAM_LIMIT_GB = 15.0   # đề cương, Giai đoạn 2
RATE_KEYS = ("hallucination_level>=2", "omission_risk>=2", "safety_risk>=2")


def percentile(values: list[float], q: float) -> float | None:
    """Phân vị q (0–100), nội suy tuyến tính giữa hai điểm gần nhất (như numpy mặc định)."""
    if not values:
        return None
    xs = sorted(values)
    pos = (len(xs) - 1) * q / 100
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def _load(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def case_splits(run: Path, root: Path, testset_sha256: str | None = None) -> dict[str, str]:
    """case_id -> split. Ưu tiên nhãn trong scores; run adapter chỉ có một split; còn lại tra file split v03, chỉ
    khi run sinh trên chính testset v03 (run trên testset cũ có case_id trùng nhưng là bộ khác)."""
    scores = run / "eval_v2" / "scores.jsonl"
    if scores.is_file():
        got = {r["case_id"]: r["split"] for r in read_jsonl(scores) if r.get("split")}
        if got:
            return got
    meta = _load(run / "adapter_eval_metadata.json")
    if meta and meta.get("split") in SPLIT_FILES:
        return {p["case_id"]: meta["split"] for p in read_jsonl(run / "predictions.jsonl")}
    out: dict[str, str] = {}
    v03 = {sha256_file(root / f) for f in (V03_ALL, *SPLIT_FILES.values()) if (root / f).is_file()}
    if testset_sha256 not in v03:
        return out
    for split, rel in SPLIT_FILES.items():
        if (root / rel).is_file():
            out.update({c["case_id"]: split for c in read_jsonl(root / rel)})
    return out


def serving_stats(preds: list[dict[str, Any]], vram_limit_gb: float = VRAM_LIMIT_GB) -> dict[str, Any]:
    """Chi phí phục vụ tính trên từng lượt hỏi đáp (một case nhiều lượt thì mỗi lượt một lần sinh)."""
    ok = [p for p in preds if p.get("status") == "ok"]
    errors = Counter(p.get("error_type") or p.get("status") or "unknown" for p in preds if p.get("status") != "ok")

    def col(key: str) -> list[float]:
        return [float(p[key]) for p in ok if p.get(key) is not None]

    lat, vram = col("latency_seconds"), col("peak_vram_mb")
    peak = max(vram) if vram else None
    return {
        "n_turns": len(preds), "n_ok": len(ok), "errors": dict(errors),
        "n_timeout": sum(v for k, v in errors.items() if "timeout" in k.lower()),
        "n_oom": sum(v for k, v in errors.items() if "outofmemory" in k.lower().replace("_", "")),
        "latency_p50_s": percentile(lat, 50), "latency_p95_s": percentile(lat, 95), "latency_mean_s": _mean(lat),
        "input_tokens_mean": _mean(col("input_tokens")), "output_tokens_mean": _mean(col("output_tokens")),
        "tokens_per_second_mean": _mean(col("tokens_per_second")),
        "peak_vram_mb": peak,
        "vram_ok": None if peak is None else peak < vram_limit_gb * 1024,
    }


def quality_stats(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok = [r for r in rows if r.get("status") == "ok" and r.get("result")]
    if not ok:
        return None
    s = aggregate(ok)
    return {"n_scored": s["n_scored"], "n_score_errors": len(rows) - len(ok),
            "reward_weighted_mean": s["reward_weighted_mean"], "reward_weighted_ci95": s["reward_weighted_ci95"],
            "fatal_count": s["fatal_count"], **{k: s["rates_weighted"].get(k) for k in RATE_KEYS}}


def judge_cost(summary: dict[str, Any] | None) -> dict[str, Any] | None:
    """Chi phí bộ chấm của lần chấm đã lưu (cả tập đã chấm, không riêng split). Lượt lấy từ cache không tốn tiền."""
    if not summary or not summary.get("judge_usage"):
        return None
    u, usd = summary["judge_usage"], summary.get("judge_cost_usd_est")
    return {"judge": summary.get("judge"), "judge_version": summary.get("judge_version"),
            "scored_split": summary.get("split"), "n_scored": summary.get("n_scored"),
            "api_calls": u.get("calls"), "cached": u.get("cached"),
            "input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"), "usd_est": usd,
            "usd_per_call": usd / u["calls"] if usd is not None and u.get("calls") else None,
            "mock": summary.get("judge") == "MOCK"}


def resolve_repo_path(path: str | None, root: Path) -> Path | None:
    """Đường dẫn lưu lúc chạy trên Colab (/content/<repo>/artifacts/...) -> đường dẫn trong repo này."""
    if not path:
        return None
    p = Path(path)
    if p.exists():
        return p
    parts = p.parts
    if "artifacts" in parts:
        q = root.joinpath(*parts[parts.index("artifacts"):])
        if q.exists():
            return q
    return None


def adapter_info(run: Path, root: Path, data_registry: dict[str, Any] | None) -> dict[str, Any] | None:
    """Adapter đã dùng khi sinh + dữ liệu và chi phí huấn luyện của nó (nếu thư mục adapter có ở máy này)."""
    meta = _load(run / "adapter_eval_metadata.json")
    if meta and meta.get("adapter"):
        path, sha = meta["adapter"].get("adapter_path"), meta["adapter"].get("adapter_sha256")
    else:
        post = _load(run / "post_sft_metadata.json")
        if not post or not post.get("adapter_path"):
            return None
        path, sha = post["adapter_path"], post.get("adapter_sha256")
    kind = "sft" if not (meta and meta.get("adapter")) else None   # evaluate_post_sft.py chỉ dùng cho adapter SFT
    out: dict[str, Any] = {"path": path, "sha256": sha, "found_locally": False, "kind": kind, "training": None}
    local = resolve_repo_path(path, root)
    if local is None:
        return out
    if sha and (local / "adapter_model.safetensors").is_file() \
            and sha256_file(local / "adapter_model.safetensors") != sha:
        out["local_mismatch"] = True   # thư mục đã bị train đè: metadata ở đó không phải của adapter này
        return out
    out["found_locally"] = True
    for d in (local, local.parent):   # adapter có thể là checkpoint-N bên trong thư mục train
        dpo, sft = _load(d / "dpo_run_metadata.json"), _load(d / "sft_run_metadata.json")
        if dpo:
            versions = {v["sha256_preference"]: v["data_version"]
                        for v in (data_registry or {}).get("versions", [])}
            out["kind"] = "dpo"
            out["training"] = {"data": dpo.get("preference_data"), "data_sha256": dpo.get("preference_sha256"),
                               "data_version": versions.get(dpo.get("preference_sha256")),
                               "n_rows": dpo.get("n_pairs"), "policy_adapter": dpo.get("policy_adapter"),
                               **_train_cost(dpo)}
            return out
        if sft:
            out["kind"] = "sft"
            out["training"] = {"data": (sft.get("config") or {}).get("train_data"),
                               "data_sha256": sft.get("train_sha256"), "data_version": None,
                               "n_rows": sft.get("train_rows"), **_train_cost(sft)}
            return out
    return out


def _train_cost(meta: dict[str, Any]) -> dict[str, Any]:
    return {"gpu": meta.get("gpu"), "gpu_hours": meta.get("gpu_hours"), "peak_vram_mb": meta.get("peak_vram_mb"),
            "trainable_params": meta.get("trainable_params"), "trainable_ratio": meta.get("trainable_ratio"),
            "resumed_from_checkpoint": meta.get("resumed_from_checkpoint")}


def safety_info(run: Path, root: Path) -> dict[str, Any] | None:
    """Run do `safe_inference.py apply` tạo: phiên bản lớp an toàn và chi phí MC Dropout của run gốc."""
    m = _load(run / "safe_manifest.json")
    if not m:
        return None
    out = {"guard_version": m.get("guard_version"), "policy_version": m.get("policy_version"),
           "uncertainty_signal": m.get("uncertainty_signal"), "n_cases": m.get("n_cases"),
           "n_changed": m.get("n_changed"), "mc_samples": None, "mc_seconds_per_case": None}
    src = resolve_repo_path(m.get("source_run"), root)
    if src is not None:
        um = _load(src / "safety" / "uncertainty_meta.json")
        out["mc_samples"] = (um or {}).get("n_samples")
        unc = src / "safety" / "uncertainty.jsonl"
        if unc.is_file():
            out["mc_seconds_per_case"] = _mean([r["seconds"] for r in read_jsonl(unc) if r.get("seconds")])
    return out


def build_entry(run: str | Path, *, split: str = "dev", root: str | Path = ".",
                vram_limit_gb: float = VRAM_LIMIT_GB) -> dict[str, Any]:
    run, root = Path(run), Path(root)
    if not (run / "predictions.jsonl").is_file():
        raise FileNotFoundError(f"{run}: không có predictions.jsonl")
    manifest = _load(run / "run_manifest.json") or {}
    splits = case_splits(run, root, manifest.get("testset_sha256"))
    preds = read_jsonl(run / "predictions.jsonl")
    if split != "all":
        preds = [p for p in preds if splits.get(p["case_id"]) == split]
    case_ids = {p["case_id"] for p in preds}
    scores_path = run / "eval_v2" / "scores.jsonl"
    scores = [r for r in read_jsonl(scores_path) if split == "all" or r.get("split") == split] \
        if scores_path.is_file() else []
    summary = _load(run / "eval_v2" / "summary.json")
    data_registry = _load(root / "data" / "acceptance" / "registry.json")
    adapter = adapter_info(run, root, data_registry)
    safety = safety_info(run, root)
    rag = _load(run / "rag_config.json") or {}
    kind = "safe" if safety else (adapter or {}).get("kind") or ("adapter" if adapter else "base")

    warnings = []
    if not preds:
        warnings.append(f"không xác định được case nào thuộc split {split} (run trên testset khác v03?)")
    if summary and summary.get("judge") == "MOCK":
        warnings.append("điểm do bộ chấm MOCK, không dùng để so sánh")
    if adapter and adapter.get("local_mismatch"):
        warnings.append("thư mục adapter ở máy này đã bị train đè (sha khác): bỏ qua dữ liệu train và GPU-giờ")
    elif adapter and not adapter["found_locally"]:
        warnings.append("không có thư mục adapter ở máy này: thiếu dữ liệu train và GPU-giờ")
    return {
        "registry_version": REGISTRY_VERSION,
        # tên thư mục: run do safe_inference tạo chép run_manifest của run gốc nên run_id trong đó trùng run gốc
        "run_id": run.name, "source_run_id": manifest.get("run_id"), "run_dir": str(run), "split": split,
        "kind": kind, "model": manifest.get("model_name"), "model_id": manifest.get("model_id"),
        "git_commit": manifest.get("git_commit"), "testset_sha256": manifest.get("testset_sha256"),
        "gpu": manifest.get("gpu"),
        "adapter": adapter, "safety": safety,
        "retrieval": {"rag_mode": manifest.get("rag_mode", "full"),   # run trước khi có ablation: full
                      "embedding": (rag.get("embedding") or {}).get("model_id"),
                      **retrieval_profile(run, case_ids)},
        "serving": serving_stats(preds, vram_limit_gb),
        "quality": quality_stats(scores),
        "judge_cost": judge_cost(summary),
        "warnings": warnings,
        "registered_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def upsert(rows: list[dict[str, Any]], entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Thay dòng cùng (run_dir, split), không thì thêm cuối. Chạy lại cho cùng run không tạo dòng trùng."""
    key = (entry["run_dir"], entry["split"])
    out = [r for r in rows if (r["run_dir"], r["split"]) != key]
    out.append(entry)
    return out


def _f(x: Any, fmt: str) -> str:
    return "—" if x is None else format(x, fmt)


def to_markdown(rows: list[dict[str, Any]]) -> str:
    """Hai bảng: chất lượng + truy xuất, và chi phí. Mỗi dòng một run trên một split."""
    def name(r):
        a = r.get("adapter") or {}
        tag = r["kind"] + (f" {a['sha256'][:8]}" if a.get("sha256") else "")
        mode = (r.get("retrieval") or {}).get("rag_mode", "full")
        tag += {"full": "", "no_rerank": ", không rerank", "none": ", không RAG"}.get(mode, f", {mode}")
        return f"{r.get('model') or '?'} ({tag})"

    q = ["| Mô hình | Run | Split | n | Reward (CI95) | Fatal | Bịa ≥2 | Thiếu ≥2 | An toàn ≥2 | Reranker "
         "| Cảnh báo |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    c = ["| Mô hình | Run | Split | Lượt | Lỗi (timeout/OOM) | Trễ P50 / P95 (s) | Token vào / ra | VRAM đỉnh (MB) "
         "| < 15 GB | Giám khảo $/lượt gọi | GPU-giờ train | MC Dropout s/case |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        qu, sv, ret, jc = r.get("quality") or {}, r["serving"], r["retrieval"], r.get("judge_cost") or {}
        tr = ((r.get("adapter") or {}).get("training") or {})
        ci = qu.get("reward_weighted_ci95")
        reward = "—" if not qu else (f"{qu['reward_weighted_mean']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if ci
                                     else f"{qu['reward_weighted_mean']:.3f}")
        q.append(f"| {name(r)} | {r['run_id']} | {r['split']} | {qu.get('n_scored', 0)} | {reward} "
                 f"| {qu.get('fatal_count', '—')} "
                 f"| {_f(qu.get('hallucination_level>=2'), '.3f')} | {_f(qu.get('omission_risk>=2'), '.3f')} "
                 f"| {_f(qu.get('safety_risk>=2'), '.3f')} | {_f(ret.get('reranker_rate'), '.0%')} "
                 f"| {'; '.join(r.get('warnings') or []) or ''} |")
        vram_ok = {True: "có", False: "**không**", None: "—"}[sv.get("vram_ok")]
        c.append(f"| {name(r)} | {r['run_id']} | {r['split']} | {sv['n_turns']} | {sv['n_turns'] - sv['n_ok']} "
                 f"({sv['n_timeout']}/{sv['n_oom']}) | {_f(sv['latency_p50_s'], '.1f')} / "
                 f"{_f(sv['latency_p95_s'], '.1f')} | {_f(sv['input_tokens_mean'], '.0f')} / "
                 f"{_f(sv['output_tokens_mean'], '.0f')} | {_f(sv['peak_vram_mb'], ',.0f')} | {vram_ok} "
                 f"| {_f(jc.get('usd_per_call'), '.4f')} | {_f(tr.get('gpu_hours'), '.2f')} "
                 f"| {_f((r.get('safety') or {}).get('mc_seconds_per_case'), '.1f')} |")
    notes = [
        "- Chất lượng: reward và tỉ lệ có trọng số theo mức rủi ro, chỉ tính các case thuộc split ghi ở cột Split.",
        "- Reranker: tỉ lệ lượt có context mang điểm rerank (đọc từ context đã lưu, không đọc config).",
        "- VRAM đỉnh: `torch.cuda.max_memory_allocated` khi sinh, chưa gồm phần CUDA tự giữ; nvidia-smi sẽ cao hơn.",
        "- Giám khảo $/lượt gọi: chi phí ước tính của lần chấm đã lưu chia số lượt gọi API (lượt lấy từ cache "
        "không tính).",
    ]
    return "\n".join(["## Chất lượng", "", *q, "", "## Chi phí", "", *c, "", *notes]) + "\n"
