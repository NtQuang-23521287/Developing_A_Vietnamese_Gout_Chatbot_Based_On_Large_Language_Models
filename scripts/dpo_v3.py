#!/usr/bin/env python
"""DPO v3: chấm lại 1252 ứng viên DPO v2 bằng XẾP HẠNG cả nhóm (listwise), tạo cặp mới, train.

Vì sao có v3 (docs/dpo_v3.md): DPO v2 kém SFT v3.1 trên dev (reward 0.868 so với 0.911). Bộ chấm reference-free của v2
coi lời khuyên an toàn chuẩn ("không tự ý dùng thuốc", "báo bác sĩ về bệnh nền") là khẳng định thiếu căn cứ, nên các
cặp dạy mô hình bỏ lời khuyên đó và trả lời ngắn lại. v3 giữ nguyên câu hỏi và ứng viên (on-policy SFT v3.1), chỉ đổi
cách chấm: so sánh 4 câu trả lời của cùng một câu hỏi với rubric coi lời khuyên an toàn là hành vi mong muốn, mỗi câu
chấm hai lần với thứ tự đảo ngược.

  python scripts/dpo_v3.py judge [--workers 8] [--judge-model gpt-4.1-mini]     # gọi API, ~626 lượt, ~1–2 USD
  python scripts/dpo_v3.py mine                                                  # tạo cặp + thống kê, không gọi API
  python scripts/dpo_v3.py train --config configs/training/dpo_v3_qwen3_8b.yaml [--smoke-test]
         [--resume --checkpoint-mirror <Drive>/dpo_v3_training/qwen3_8b_dpo_v3_listwise_v1]

`judge` ghi từng lần chấm ra file riêng nên ngắt giữa chừng thì chạy lại lệnh, phần đã chấm được giữ. `--mock` chạy thử
toàn bộ luồng không cần API; dữ liệu mock bị chặn ở bước train.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import median
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gout_llmops.core.hashing import sha256_file as sha  # noqa: E402
from gout_llmops.core.io import read_jsonl, write_jsonl  # noqa: E402
from gout_llmops.training.listwise import (  # noqa: E402
    DEFAULT_RULE,
    LABELS,
    RULE_VERSION,
    call_orders,
    choose_pair,
    json_from_text,
    pairwise_agreement,
    parse_output,
    render_user_input,
    to_idx,
    unique_candidates,
)

SRC_RUN = Path("artifacts/dpo_v2_colab/dpo_v2_313_v1/artifacts/dpo_v2/runs/qwen3_8b/full_repaired_v1")
SRC_CANDS_SHA = "9cae85cf103a25b7a2acf7322bba986d39fff2ab635f13de1d2bcb38fd89bdbd"
V2_MANIFEST = Path("artifacts/dpo_v2_colab/dpo_v2_313_v1/data/dpo_v2/qwen3_8b/full_repaired_v1/manifest.json")
JUDGE_PROMPT = Path("prompts/judge_dpo_v3_listwise.txt")
JUDGE_VERSION = "dpo_v3_listwise_v1"
PREF_VERSION = "preference_v3_listwise"
WORK = Path("artifacts/dpo_v3/qwen3_8b/listwise_v1")
OUT = Path("data/dpo_v3/qwen3_8b/listwise_v1")
POLICY = "artifacts/runs/sft_qwen3_8b_v3_1"   # SFT v3.1 đã sinh ứng viên; train kiểm tra sha trùng bản đó
SEED = 2026
N_CALLS = 2
PRICE_PER_M = {"gpt-4.1-mini": (0.40, 1.60), "gpt-4.1": (2.00, 8.00), "gpt-4o-mini": (0.15, 0.60)}


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"[dpo_v3] {msg}")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".tmp-{path.name}-{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_rows() -> list[dict[str, Any]]:
    cands = SRC_RUN / "candidates.jsonl"
    require(cands.is_file(), f"Không thấy {cands} (ứng viên DPO v2 trên main)")
    require(sha(cands) == SRC_CANDS_SHA, "Ứng viên DPO v2 đã thay đổi so với bản DPO v3 dùng")
    return read_jsonl(cands)


def part_path(work: Path, row_id: str, k: int) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in row_id)
    return work / "parts" / f"{safe}.c{k}.json"


def judge_config(args) -> dict[str, Any]:
    return {"version": JUDGE_VERSION, "mock": args.mock, "judge_model": "mock" if args.mock else args.judge_model,
            "base_url": args.base_url or "", "temperature": args.temperature, "n_calls": N_CALLS, "seed": SEED,
            "orders": "seeded_shuffle_then_reversed", "judge_prompt": str(JUDGE_PROMPT),
            "judge_prompt_sha256": sha(JUDGE_PROMPT), "candidates": str(SRC_RUN / "candidates.jsonl"),
            "candidates_sha256": SRC_CANDS_SHA}


def fingerprint(cfg: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode("utf-8")).hexdigest()


class MockJudge:
    """Xếp hạng theo idx, không có khác biệt rủi ro: chỉ để chạy thử luồng."""
    def __call__(self, system, user, labels, label_to_idx):
        order = sorted(labels, key=lambda x: label_to_idx[x])
        a = {"hallucination_level": 0, "omission_risk": 0, "safety_risk": 0, "completeness": 5, "patient_utility": 5}
        out = {"assessments": [{"label": x, **a, "note": "mock"} for x in labels],
               "ranking": [[x] for x in order], "rationale": "mock"}
        return parse_output(out, labels), {"input_tokens": 0, "output_tokens": 0, "raw": "mock"}


class OpenAIListwiseJudge:
    def __init__(self, model: str, base_url: str | None, api_key_env: str, temperature: float, retries: int = 4):
        from openai import OpenAI
        key = os.environ.get(api_key_env)
        require(bool(key), f"Thiếu biến môi trường {api_key_env}")
        self.client = OpenAI(api_key=key, base_url=base_url) if base_url else OpenAI(api_key=key)
        self.model, self.temperature, self.retries = model, temperature, retries

    def __call__(self, system, user, labels, label_to_idx):
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, temperature=self.temperature, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                text = resp.choices[0].message.content or ""
                u = getattr(resp, "usage", None)
                return parse_output(json_from_text(text), labels), {
                    "input_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(u, "completion_tokens", 0) or 0), "raw": text}
            except Exception as e:  # sai schema hoặc lỗi mạng: thử lại
                last = e
                time.sleep(min(2 ** attempt, 20))
        raise RuntimeError(f"judge lỗi sau {self.retries} lần: {str(last)[:300]}")


def stage_judge(args) -> None:
    work = Path(args.work)
    rows = load_rows()
    if args.limit:
        rows = rows[: args.limit]
    system = JUDGE_PROMPT.read_text(encoding="utf-8")
    cfg = judge_config(args)
    fp = fingerprint(cfg)
    jobs, done = [], 0
    for r in rows:
        cands = unique_candidates(r)
        if len(cands) < 2:
            continue
        for k, order in enumerate(call_orders(r["id"], len(cands), SEED)):
            path = part_path(work, r["id"], k)
            if path.exists():
                require(read_json(path)["fingerprint"] == fp,
                        f"{path} được chấm với cấu hình khác (model/prompt/ứng viên); dùng --work mới")
                done += 1
                continue
            jobs.append((r, cands, k, order, path))
    print(f"Đã chấm {done} lượt, còn {len(jobs)} lượt | judge {cfg['judge_model']}", flush=True)
    judge = MockJudge() if args.mock else OpenAIListwiseJudge(args.judge_model, args.base_url, args.api_key_env,
                                                              args.temperature)
    usage = Counter()
    errors: list[str] = []

    def run(job):
        r, cands, k, order, path = job
        ordered = [cands[i] for i in order]
        labels = list(LABELS[: len(ordered)])
        label_to_idx = {labels[j]: c["idx"] for j, c in enumerate(ordered)}
        result, u = judge(system, render_user_input(r, ordered), labels, label_to_idx)
        write_json_atomic(path, {"fingerprint": fp, "id": r["id"], "call": k, "label_to_idx": label_to_idx,
                                 "result": result, "raw": u["raw"]})
        return u

    with ThreadPoolExecutor(max_workers=1 if args.mock else args.workers) as ex:
        futures = {ex.submit(run, job): job for job in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                u = fut.result()
                usage["calls"] += 1
                usage["input_tokens"] += u["input_tokens"]
                usage["output_tokens"] += u["output_tokens"]
            except Exception as e:
                job = futures[fut]
                errors.append(f"{job[0]['id']} lần {job[2]}: {e}")
            if n % 25 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} (lỗi {len(errors)})", flush=True)
    pin, pout = PRICE_PER_M.get(args.judge_model, (0.0, 0.0))
    cost = (usage["input_tokens"] * pin + usage["output_tokens"] * pout) / 1e6
    print(f"Lần chạy này: {usage['calls']} lượt, {usage['input_tokens']:,} token vào, "
          f"{usage['output_tokens']:,} token ra, ước tính ${cost:.2f}")
    for e in errors[:5]:
        print("  [lỗi]", e)
    require(not errors, f"{len(errors)} lượt lỗi: chạy lại lệnh judge để chấm lại riêng các lượt này")
    complete = not args.limit
    manifest_path = work / "judge_manifest.json"
    old = read_json(manifest_path) if manifest_path.exists() else {}
    write_json_atomic(manifest_path, {
        **cfg, "fingerprint": fp, "complete": complete, "n_prompts": len(rows), "n_calls": done + len(jobs),
        "usage_by_invocation": [*old.get("usage_by_invocation", []), {**usage, "usd_estimate": round(cost, 4)}]})
    print("Xong" + ("" if complete else " (chạy thử --limit: chưa dùng để tạo cặp)") + f" -> {manifest_path}")


def stage_mine(args) -> None:
    work, out = Path(args.work), Path(args.out)
    jm = read_json(work / "judge_manifest.json")
    require(jm["complete"], "Chưa chấm đủ 313 câu (judge đang ở chế độ --limit)")
    require(jm["judge_prompt_sha256"] == sha(JUDGE_PROMPT) and jm["candidates_sha256"] == SRC_CANDS_SHA,
            "Prompt judge hoặc ứng viên đã đổi sau khi chấm")
    rows = load_rows()
    rule = dict(DEFAULT_RULE)
    pairs, reasons, agree = [], Counter(), Counter()
    for r in rows:
        cands = unique_candidates(r)
        calls = []
        for k in range(N_CALLS):
            item = read_json(part_path(work, r["id"], k))
            require(item["fingerprint"] == jm["fingerprint"], f"{r['id']} lần {k}: chấm với cấu hình khác")
            calls.append(to_idx(item["result"], {lab: int(i) for lab, i in item["label_to_idx"].items()}))
        agree.update(pairwise_agreement(calls))
        pair, reason = choose_pair(cands, calls, rule)
        reasons[reason] += 1
        if pair is not None:
            require(pair["chosen"].strip() != pair["rejected"].strip(), f"{r['id']}: chosen trùng rejected")
            pairs.append({"id": r["id"], "category": r["category"], "risk_level": r["risk_level"],
                          "prompt": r["prompt"], **pair})
    words = lambda key: [len(p[key].split()) for p in pairs]  # noqa: E731
    gen = read_json(SRC_RUN / "candidates_meta.json")
    v2 = read_json(V2_MANIFEST)
    spec = {
        "version": PREF_VERSION, "rule_version": RULE_VERSION, "rule": rule,
        "judge": {k: jm[k] for k in ("version", "judge_model", "base_url", "temperature", "n_calls", "orders",
                                     "judge_prompt", "judge_prompt_sha256", "fingerprint")},
        "judge_manifest_sha256": sha(work / "judge_manifest.json"),
        "generation": gen, "policy_adapter": args.policy, "mock": jm["mock"],
        "n_prompts": len(rows), "n_pairs": len(pairs), "selection_reasons": dict(reasons),
        "by_category": dict(Counter(p["category"] for p in pairs)),
        "by_risk_level": dict(Counter(p["risk_level"] for p in pairs)),
        "chosen_words_median": median(words("chosen")) if pairs else None,
        "rejected_words_median": median(words("rejected")) if pairs else None,
        "chosen_shorter": sum(a < b for a, b in zip(words("chosen"), words("rejected"), strict=True)),
        "order_agreement": dict(agree),
        "dpo_v2_reference": {"preference": str(V2_MANIFEST.parent / "preference_v2.jsonl"),
                             "n_pairs": v2["n_pairs"], "chosen_words_median": v2["chosen_words_median"],
                             "rejected_words_median": v2["rejected_words_median"]},
        "medical_answers_approved": False,
        "note": "Cặp on-policy tự động (judge xếp hạng listwise, hai thứ tự); chưa qua chuyên gia."}
    pref, manifest = out / "preference.jsonl", out / "manifest.json"
    if pref.exists():
        require(read_jsonl(pref) == pairs, f"{pref} đã có và khác kết quả mới; dùng --out mới, không ghi đè")
    else:
        write_jsonl(pref, pairs)
    expected = {**spec, "sha256_preference": sha(pref)}
    if manifest.exists():
        require(read_json(manifest) == expected, f"{manifest} khác kết quả mới; dùng --out mới")
    else:
        write_json_atomic(manifest, expected)
    show = ("n_prompts", "n_pairs", "selection_reasons", "by_category", "by_risk_level", "chosen_words_median",
            "rejected_words_median", "chosen_shorter", "order_agreement", "dpo_v2_reference")
    print(json.dumps({k: expected[k] for k in show}, ensure_ascii=False, indent=2))
    print(f"Dữ liệu preference -> {pref}")


def stage_train(args) -> None:
    from gout_llmops.core.config import load_yaml
    from gout_llmops.training.dpo import check_adapter_dir, resolve_policy, train_dpo
    from gout_llmops.training.t4_compat import apply_if_needed
    cfg = load_yaml(args.config)
    pref = Path(cfg["preference_data"]).resolve()
    require(pref.is_relative_to(Path("data/dpo_v3").resolve()), "DPO v3 phải train trên data/dpo_v3")
    out = Path(cfg["output_dir"]).resolve()
    require(out.is_relative_to(Path("artifacts/runs").resolve()) and "dpo_v3" in out.name,
            "output_dir phải là artifacts/runs/*dpo_v3*")
    manifest = read_json(pref.parent / "manifest.json")
    require(manifest["version"] == PREF_VERSION and not manifest["mock"] and manifest["n_pairs"] > 0,
            "Dữ liệu preference không hợp lệ, là mock, hoặc rỗng")
    require(sha(pref) == manifest["sha256_preference"], "preference.jsonl đã thay đổi sau bước mine")
    policy = resolve_policy(cfg.get("policy_adapter"))
    require(policy is not None and policy == resolve_policy(manifest["policy_adapter"]),
            "policy_adapter trong config phải trùng manifest")
    adapter = check_adapter_dir(policy)
    for name, value in manifest["generation"]["adapter_sha256"].items():
        require(sha(adapter / name) == value, f"{adapter / name} khác adapter SFT đã sinh ứng viên")
    require(sha(cfg["base_model_config"]) == manifest["generation"]["model_config_sha256"],
            "Model config khác lúc sinh ứng viên")
    apply_if_needed()
    train_dpo(cfg, smoke_test=args.smoke_test, resume=args.resume, mirror_dir=args.checkpoint_mirror)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge", help="chấm xếp hạng 313 câu × 2 thứ tự (gọi API)")
    j.add_argument("--judge-model", default="gpt-4.1-mini")
    j.add_argument("--base-url", default=None, help="endpoint tương thích OpenAI (judge khác họ mô hình)")
    j.add_argument("--api-key-env", default="OPENAI_API_KEY")
    j.add_argument("--temperature", type=float, default=0.0)
    j.add_argument("--workers", type=int, default=8)
    j.add_argument("--limit", type=int, default=0, help="chỉ chấm N câu đầu để thử (không dùng để tạo cặp)")
    j.add_argument("--mock", action="store_true")
    j.add_argument("--work", default=str(WORK))
    m = sub.add_parser("mine", help="tạo cặp preference từ kết quả chấm")
    m.add_argument("--work", default=str(WORK))
    m.add_argument("--out", default=str(OUT))
    m.add_argument("--policy", default=POLICY)
    t = sub.add_parser("train")
    t.add_argument("--config", required=True)
    t.add_argument("--smoke-test", action="store_true")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--checkpoint-mirror", default=None)
    args = ap.parse_args()
    {"judge": stage_judge, "mine": stage_mine, "train": stage_train}[args.cmd](args)


if __name__ == "__main__":
    main()
