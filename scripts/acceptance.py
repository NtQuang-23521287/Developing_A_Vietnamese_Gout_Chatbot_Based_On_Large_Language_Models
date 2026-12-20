"""Nghiệm thu bởi bác sĩ (đề cương, Giai đoạn 5 bước 3) và vòng cập nhật DPO (Giai đoạn 4).

Chi tiết: docs/acceptance.md.

  # 1) tạo file gửi bác sĩ: mẫu phân tầng, xáo thứ tự, không có điểm bộ chấm
  python scripts/acceptance.py export --run artifacts/runs/<run dev> --round r1            # đo tỉ lệ Đạt, độ khớp
  python scripts/acceptance.py export --dpo-run artifacts/dpo_v2/runs/<model>/<run> --round r2   # câu sửa -> DPO
  # 2) bác sĩ điền -> lưu thành artifacts/acceptance/<round>/sheet_filled.xlsx
  python scripts/acceptance.py import --round r1
  # 3) câu Chưa đạt có câu trả lời chuẩn -> dữ liệu DPO phiên bản 1.2, 1.3…
  python scripts/acceptance.py to-dpo --rounds r2 --ui-feedback artifacts/feedback/feedback.jsonl \\
      --policy-adapter artifacts/runs/sft_qwen3_8b_v3_1 --model-config configs/models/qwen3_8b.yaml \\
      --base-pairs data/dpo_v2/<model>/<run>/preference_v2.jsonl --train-template <config DPO>
  # 4) có cần train lại không
  python scripts/acceptance.py trigger --adapter artifacts/runs/<adapter DPO đang dùng>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from gout_llmops.core.config import load_yaml
from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl, write_json, write_jsonl
from gout_llmops.data import acceptance as acc
from gout_llmops.data.doctor_review import CATEGORY_VI
from gout_llmops.data.overlap import DEFAULT_THRESHOLD, NearDupIndex

ROOT = Path("artifacts/acceptance")
DATA_ROOT = Path("data/acceptance")
PROTOCOL = "configs/evaluation/baseline_v03_381.yaml"
SAFETY_CONFIG = "configs/safety/safe_inference_v1.yaml"
SCOPE_EVAL = ["data/scope_v1/scope_v1.jsonl"]
RISK_VI = {"low": "Thấp", "moderate": "Trung bình", "high": "Cao", "critical": "Nghiêm trọng"}


def _fail(msg: str) -> None:
    raise SystemExit(msg)


def _policy(value: Any) -> str | None:
    return None if value is None or not str(value).strip() else str(Path(str(value).strip()))


def _round_dir(name: str) -> Path:
    if not name or any(ch in name for ch in "/\\ ") or name.startswith("."):
        _fail(f"tên vòng nghiệm thu không hợp lệ: {name!r}")
    return ROOT / name


# ---------------------------------------------------------------------------
def _safety(config: str):
    from gout_llmops.safety.guard import GUARD_VERSION, run_guard
    from gout_llmops.safety.policy import POLICY_VERSION, PolicyConfig, apply_policy

    cfg = load_yaml(config)
    pol, hist = PolicyConfig.from_dict(cfg.get("policy")), tuple(cfg["guard"]["history_flags"])

    def shown(last: dict[str, Any], prior: list[str], prior_answers: list[str]) -> tuple[str, list[str]]:
        d = apply_policy(last["answer"], run_guard(last["question"], prior, history_flags=hist), config=pol,
                         contexts=last.get("contexts"), prior_answers=prior_answers)
        return d.final_answer, list(d.actions)
    return shown, {"guard_version": GUARD_VERSION, "policy_version": POLICY_VERSION, "config": config}


def export(args) -> None:
    out = _round_dir(args.round)
    if (out / "key.json").exists():
        _fail(f"{out} đã có key.json: mỗi vòng chỉ xuất một lần, đặt tên vòng khác")
    if args.run:
        if args.split == "test" and not args.final_test:
            _fail("split test chỉ dùng MỘT lần ở cuối; thêm --final-test nếu đúng là lần nghiệm thu cuối")
        run = Path(args.run)
        scores_path = run / "eval_v2" / "scores.jsonl"
        if not scores_path.exists():
            _fail(f"{run}: chưa chấm Judge v2 (thiếu eval_v2/scores.jsonl)")
        shown, safety = (None, None) if args.raw_answers else _safety(args.config)
        items = acc.items_from_run(read_jsonl(run / "predictions.jsonl"), read_jsonl(scores_path),
                                   split=args.split, run_name=run.name, shown_answer=shown)
        source = {"kind": "eval_run", "run": str(run), "split": args.split, "safety": safety,
                  "predictions_sha256": sha256_file(run / "predictions.jsonl"),
                  "scores_sha256": sha256_file(scores_path)}
    else:
        run = Path(args.dpo_run)
        meta = json.loads((run / "candidates_meta.json").read_text(encoding="utf-8"))
        if meta.get("mock"):
            _fail(f"{run} là run MOCK, không dùng để nghiệm thu")
        items = acc.items_from_dpo_scored(read_jsonl(run / "scored.jsonl"), run_name=run.name,
                                          policy_adapter=_policy(meta.get("policy_adapter")))
        source = {"kind": "dpo_candidates", "run": str(run), "policy_adapter": _policy(meta.get("policy_adapter")),
                  "model_config": meta.get("model_config"), "scored_sha256": sha256_file(run / "scored.jsonl")}
    if not items:
        _fail("không có mục nào để nghiệm thu")
    chosen = acc.assign_codes(acc.stratified_sample(items, args.n, args.seed, args.min_per_group))
    n = acc.write_sheet(chosen, out / "sheet.xlsx", meta={"round": args.round, "source": source["kind"]})
    write_json(out / "key.json", {"round": args.round, "rule_version": acc.RULE_VERSION, "seed": args.seed,
                                  "n_pool": len(items), "n": n, "source": source,
                                  "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                  "sheet_sha256": sha256_file(out / "sheet.xlsx"), "items": chosen})
    by = {}
    for it in chosen:
        by[it["question_type"]] = by.get(it["question_type"], 0) + 1
    print(f"{n} mục (từ {len(items)}), theo loại: {by}")
    print(f"Gửi bác sĩ: {out / 'sheet.xlsx'}  (giữ lại key.json, không gửi)")
    print(f"Nhận lại thì lưu thành {out / 'sheet_filled.xlsx'} rồi chạy: python scripts/acceptance.py import "
          f"--round {args.round}")


# ---------------------------------------------------------------------------
def _fmt(r: dict[str, Any]) -> str:
    if not r["n"]:
        return "–"
    return f"{r['k']}/{r['n']} = {r['rate']:.1%} (CI95 {r['ci95'][0]:.0%}–{r['ci95'][1]:.0%})"


def report_md(round_id: str, key: dict[str, Any], s: dict[str, Any]) -> str:
    j = s["doctor_vs_judge"]
    kappa = "–" if j["cohen_kappa"] is None else f"{j['cohen_kappa']:.2f}"
    hours = "–" if s["hours"] is None else f"{s['hours']:.2f} giờ ({s['minutes_per_case']:.1f} phút/mục)"
    lines = [f"# Nghiệm thu vòng {round_id}", "",
             f"Nguồn: {key['source']['kind']} `{key['source']['run']}`; "
             f"{s['n_reviewed']}/{key['n']} mục đã có kết luận.",
             "", "| Chỉ số | Kết quả |", "|---|---|",
             f"| Tỉ lệ Đạt | {_fmt(s['pass_rate'])} |",
             f"| Khớp bác sĩ – bộ chấm ({j['judge_pass_rule']}) | {_fmt(j['agreement'])} |",
             f"| Cohen's kappa | {kappa} |",
             f"| Bộ chấm Đạt, bác sĩ Chưa đạt | {j['doctor_fail_judge_pass']} |",
             f"| Bộ chấm Chưa đạt, bác sĩ Đạt | {j['doctor_pass_judge_fail']} |",
             f"| Có câu trả lời chuẩn | {s['n_corrected']} |",
             f"| Thời gian nghiệm thu | {hours} |",
             "", "## Theo loại câu hỏi", "", "| Loại | Đạt |", "|---|---|"]
    lines += [f"| {CATEGORY_VI.get(g, g)} | {_fmt(r)} |" for g, r in s["by_question_type"].items()]
    lines += ["", "## Theo mức rủi ro", "", "| Mức | Đạt |", "|---|---|"]
    lines += [f"| {RISK_VI.get(g, g)} | {_fmt(r)} |" for g, r in s["by_risk_level"].items()]
    if j["judge_lenient_codes"]:
        lines += ["", "## Bộ chấm cho Đạt nhưng bác sĩ không", ""] + [f"- {c}" for c in j["judge_lenient_codes"]]
    return "\n".join(lines) + "\n"


def do_import(args) -> None:
    out = _round_dir(args.round)
    key = json.loads((out / "key.json").read_text(encoding="utf-8"))
    sheet = Path(args.sheet) if args.sheet else out / "sheet_filled.xlsx"
    if not sheet.exists():
        _fail(f"không thấy {sheet}")
    records, meta = acc.read_sheet(sheet)
    if meta.get("round") not in (None, args.round):
        _fail(f"file là của vòng {meta.get('round')!r}, không phải {args.round!r}")
    res = acc.apply_acceptance(key["items"], records, allow_partial=args.allow_partial)
    for w in res["warnings"]:
        print("[CẢNH BÁO]", w)
    if res["errors"]:
        _fail("File nghiệm thu có lỗi, chưa ghi gì:\n  " + "\n  ".join(res["errors"]))
    try:
        minutes = acc.parse_minutes(meta.get("minutes_raw"))
    except ValueError as e:
        _fail(str(e))
    if minutes is None:
        print("[CẢNH BÁO] bác sĩ chưa ghi tổng thời gian nghiệm thu; chi phí chuyên gia sẽ để trống")
    s = acc.summarize(res["reviewed"], minutes)
    write_jsonl(out / "reviewed.jsonl", res["reviewed"])
    write_json(out / "report.json", {"round": args.round, "sheet": str(sheet), "sheet_sha256": sha256_file(sheet),
                                     "reviewed_sha256": sha256_file(out / "reviewed.jsonl"),
                                     "source": key["source"], "n_sent": res["n_sent"],
                                     "n_unreviewed": res["n_unreviewed"], "summary": s})
    md = report_md(args.round, key, s)
    (out / "report.md").write_text(md, encoding="utf-8")
    print(md)


# ---------------------------------------------------------------------------
def _eval_overlap():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import build_dpo_pool as pool

    idx = NearDupIndex(DEFAULT_THRESHOLD)
    refs, _ = pool.load_refs(allow_missing=False)
    for label, rows in refs["eval"]:
        idx.add_rows(label, rows)
    for path in SCOPE_EVAL:
        idx.add_rows("scope_v1", read_jsonl(path))
    return lambda q: idx.best(q)[0] >= DEFAULT_THRESHOLD


def _canonical(pairs: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(p, ensure_ascii=False, sort_keys=True) + "\n" for p in pairs).encode("utf-8")


def to_dpo(args) -> None:
    from gout_llmops.serving.service import clean_history

    policy = _policy(args.policy_adapter)
    if policy is None:
        _fail("--policy-adapter phải là adapter đã sinh các câu trả lời được nghiệm thu (vd SFT v3.1)")
    pairs, skipped, sources = [], {}, []
    for rid in args.rounds or []:
        rdir = _round_dir(rid)
        rep = rdir / "report.json"
        if not rep.exists():
            _fail(f"vòng {rid} chưa import")
        report = json.loads(rep.read_text(encoding="utf-8"))
        if sha256_file(rdir / "reviewed.jsonl") != report["reviewed_sha256"]:
            _fail(f"{rdir / 'reviewed.jsonl'} đã bị sửa sau khi import")
        p, sk = acc.pairs_from_reviewed(read_jsonl(rdir / "reviewed.jsonl"), round_id=rid, policy_adapter=policy)
        pairs += p
        skipped[rid] = dict(sk)
        sources.append({"kind": "round", "round": rid, "reviewed_sha256": report["reviewed_sha256"],
                        "source": report["source"]["kind"], "n_pairs": len(p)})
    for path in args.ui_feedback or []:
        protocol = load_yaml(PROTOCOL)
        chunks = {c["chunk_id"]: c for c in read_jsonl(Path(protocol["rag"]["index_dir"]) / "chunks.jsonl")}
        p, sk = acc.pairs_from_ui_feedback(
            read_jsonl(path), chunks=chunks, policy_adapter=policy, eval_overlap=_eval_overlap(),
            system_prompt=Path(protocol["prompt"]["system"]).read_text(encoding="utf-8"),
            max_history_pairs=int(protocol["conversation"]["max_history_pairs"]), clean_history=clean_history)
        pairs += p
        skipped[f"ui:{path}"] = dict(sk)
        sources.append({"kind": "ui_feedback", "path": path, "sha256": sha256_file(path), "n_pairs": len(p)})
    print("Bỏ qua:", json.dumps(skipped, ensure_ascii=False))
    if not pairs:
        _fail("không có cặp nào từ nghiệm thu (cần câu Chưa đạt có câu trả lời chuẩn, ngoài bộ đánh giá)")
    base, base_meta = [], None
    if args.base_pairs:
        bpath = Path(args.base_pairs)
        bman = json.loads((bpath.parent / "manifest.json").read_text(encoding="utf-8"))
        if bman.get("mock") or sha256_file(bpath) != bman.get("sha256_preference"):
            _fail(f"{bpath}: dữ liệu mock hoặc đã bị sửa so với manifest")
        if _policy(bman.get("policy_adapter")) != policy:
            _fail(f"cặp nền sinh bởi {bman.get('policy_adapter')}, không phải {policy}")
        if (bman.get("generation") or {}).get("model_config") not in (None, args.model_config):
            _fail(f"cặp nền sinh bằng {bman['generation']['model_config']}, không phải {args.model_config}")
        base = read_jsonl(bpath)
        base_meta = {"path": str(bpath), "sha256": sha256_file(bpath), "n_pairs": len(base),
                     "version": bman.get("version")}
    ids = [p["id"] for p in base + pairs]
    if len(ids) != len(set(ids)):
        _fail("trùng mã cặp giữa các nguồn")
    combined = base + pairs
    digest = hashlib.sha256(_canonical(combined)).hexdigest()
    reg_path = DATA_ROOT / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"versions": []}
    if registry["versions"] and registry["versions"][-1]["sha256_preference"] == digest:
        print(f"Dữ liệu không đổi so với {registry['versions'][-1]['data_version']}: không tạo phiên bản mới.")
        return
    version = acc.next_data_version(registry)
    vdir = DATA_ROOT / f"v{version.replace('.', '_')}"
    if vdir.exists():
        _fail(f"{vdir} đã tồn tại nhưng không có trong registry; kiểm tra lại trước khi ghi")
    vdir.mkdir(parents=True)
    (vdir / "preference.jsonl").write_bytes(_canonical(combined))
    manifest = {"version": "preference_acceptance_v1", "data_version": version, "rule_version": acc.RULE_VERSION,
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "policy_adapter": policy, "generation": {"model_config": args.model_config},
                "mock": False, "sources": sources, "skipped": skipped, "base_preference": base_meta,
                "n_pairs_base": len(base), "n_pairs_clinician": len(pairs), "n_pairs": len(combined),
                "sha256_preference": digest,
                "note": "chosen của cặp nghiệm thu do bác sĩ viết; cặp nền (nếu có) do Heuristic Reward chọn."}
    write_json(vdir / "manifest.json", manifest)
    registry["versions"].append({"data_version": version, "dir": str(vdir), "sha256_preference": digest,
                                 "n_pairs": len(combined), "n_pairs_clinician": len(pairs),
                                 "created_at": manifest["created_at"]})
    write_json(reg_path, registry)
    print(f"Dữ liệu DPO phiên bản {version}: {len(pairs)} cặp từ nghiệm thu + {len(base)} cặp nền -> {vdir}")
    if args.train_template:
        cfg = load_yaml(args.train_template)
        tag = f"accept_v{version.replace('.', '_')}"
        cfg.update({"name": f"{cfg.get('name', 'dpo')}_{tag}", "status": "ready", "policy_adapter": policy,
                    "base_model_config": args.model_config, "preference_data": str(vdir / "preference.jsonl"),
                    "output_dir": f"artifacts/runs/{Path(policy).name}_dpo_{tag}"})
        (vdir / "dpo_train.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                                             encoding="utf-8")
        print(f"Config train: {vdir / 'dpo_train.yaml'} -> python scripts/train_dpo.py --config "
              f"{vdir / 'dpo_train.yaml'}")


def trigger(args) -> None:
    reg_path = DATA_ROOT / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else {"versions": []}
    meta_path = Path(args.adapter) / "dpo_run_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else None
    d = acc.retrain_decision(registry, meta)
    print(("CẦN TRAIN LẠI DPO: " if d["retrain"] else "Không cần train lại: ") + d["reason"])
    if d["retrain"] and args.exit_code:
        raise SystemExit(3)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    e = sub.add_parser("export")
    src = e.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", help="run đánh giá đã chấm Judge v2 (chỉ đo, không bao giờ thành dữ liệu train)")
    src.add_argument("--dpo-run", help="thư mục ứng viên DPO v2 đã chấm (artifacts/dpo_v2/runs/<model>/<run>)")
    e.add_argument("--round", required=True)
    e.add_argument("--split", default="dev", choices=["dev", "test"])
    e.add_argument("--final-test", action="store_true")
    e.add_argument("--n", type=int, default=40)
    e.add_argument("--seed", type=int, default=2026)
    e.add_argument("--min-per-group", type=int, default=5)
    e.add_argument("--raw-answers", action="store_true", help="hiện câu mô hình sinh, không qua lớp an toàn")
    e.add_argument("--config", default=SAFETY_CONFIG)
    i = sub.add_parser("import")
    i.add_argument("--round", required=True)
    i.add_argument("--sheet")
    i.add_argument("--allow-partial", action="store_true")
    t = sub.add_parser("to-dpo")
    t.add_argument("--rounds", nargs="*")
    t.add_argument("--ui-feedback", nargs="*")
    t.add_argument("--policy-adapter", required=True)
    t.add_argument("--model-config", required=True)
    t.add_argument("--base-pairs")
    t.add_argument("--train-template")
    g = sub.add_parser("trigger")
    g.add_argument("--adapter", required=True)
    g.add_argument("--exit-code", action="store_true", help="thoát mã 3 khi cần train lại (dùng trong CI)")
    args = ap.parse_args(argv)
    {"export": export, "import": do_import, "to-dpo": to_dpo, "trigger": trigger}[args.stage](args)


if __name__ == "__main__":
    main()
