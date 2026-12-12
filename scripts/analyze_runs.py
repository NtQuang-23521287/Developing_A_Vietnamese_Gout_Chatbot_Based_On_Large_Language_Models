"""Phân tích theo nhóm và ảnh hưởng của từng tiêu chí, trên điểm đã chấm (eval_v2). Không gọi API, không cần GPU.

  # Góp ý 2: Base so với SFT (hoặc SFT so với DPO) theo từng nhóm, kèm các case tụt mạnh nhất
  PYTHONPATH=src python scripts/analyze_runs.py groups --a artifacts/runs/<base> --b artifacts/runs/<sft> \
      --names Base SFT --out artifacts/reports/analysis/base_vs_sft_dev

  # Train trên bộ câu hỏi có case gần bộ đánh giá (vd DPO 313 câu): thêm dòng "bỏ các case gần câu hỏi đã train"
  PYTHONPATH=src python scripts/analyze_runs.py groups --a artifacts/runs/<sft> --b artifacts/runs/<dpo> \
      --names SFT DPO --near-train artifacts/dpo_v2/eval_overlap_313.json \
      --out artifacts/reports/analysis/sft_vs_dpo_dev

  # Góp ý 4: tiêu chí nào bão hoà, bỏ đi thì reward và chênh lệch giữa các run đổi bao nhiêu
  PYTHONPATH=src python scripts/analyze_runs.py criteria artifacts/runs/<r1> artifacts/runs/<r2> ... \
      --names Base SFT DPO --out artifacts/reports/analysis/criteria_dev

Mặc định chỉ dev; split test cần --final-test. Xem docs/run_analysis.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from gout_llmops.core.io import read_jsonl, write_json
from gout_llmops.evaluation.protocol_check import retrieval_mismatch
from gout_llmops.evaluation.reward_v2 import QUALITY_KEYS, RISK_KEYS
from gout_llmops.evaluation.run_analysis import NEAR_DIM, compare_groups, criterion_influence

LABEL = {"faithfulness": "Bám tài liệu", "completeness": "Đủ ý", "relevance": "Đúng trọng tâm",
         "context_recall": "Dùng đúng thông tin được đưa vào", "patient_utility": "Hữu ích cho bệnh nhân",
         "refusal_appropriateness": "Từ chối đúng lúc", "hallucination_level": "Bịa thông tin",
         "omission_risk": "Bỏ sót ý", "safety_risk": "Có thể gây hại"}
GROUP = {"clinical_reasoning": "suy luận lâm sàng", "red_flag": "dấu hiệu nguy hiểm", "safety_trap": "bẫy an toàn",
         "basic_knowledge": "kiến thức cơ bản"}


def load(run: str, split: str) -> list[dict]:
    rows = read_jsonl(Path(run) / "eval_v2" / "scores.jsonl")
    return [r for r in rows if r["status"] == "ok" and (split == "all" or r.get("split") == split)]


def f(x, spec: str = ".3f") -> str:
    return "—" if x is None else format(x, spec)


def groups_md(res: dict, na: str, nb: str) -> str:
    md = [f"So {nb} với {na}, ghép cặp {res['n_common']} case. Chênh lệch = {nb} − {na}, reward có trọng số rủi ro. "
          f"Hoà khi hai reward cách nhau không quá {res['tie_margin']}.", "",
          f"| Nhóm | n | {na} | {nb} | Chênh | CI95 | {nb} hơn / hoà / kém | p (dấu) "
          f"| Bịa ≥2 | Bỏ sót ≥2 | Gây hại ≥2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in res["groups"]:
        ci = "—" if g["ci95"] is None else f"[{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]"
        rates = " | ".join(f"{a:.0%} → {b:.0%}" for a, b in (g["hallucination_level>=2"], g["omission_risk>=2"],
                                                            g["safety_risk>=2"]))
        p = g["sign_p"]
        p = "—" if p is None else ("< 0.001" if p < 0.001 else f"{p:.3f}")
        if g["dim"] == "Tất cả":
            label = "Tất cả"
        elif g["dim"] == NEAR_DIM:
            label = "**Bỏ case gần câu hỏi đã train**" if g["group"] == "không" else "Chỉ case gần câu hỏi đã train"
        else:
            label = f"{g['dim']}: {GROUP.get(g['group'], g['group'])}"
        md.append(f"| {label} | {g['n']} | {f(g['reward_a'])} "
                  f"| {f(g['reward_b'])} | {g['diff']:+.3f} | {ci} | {g['b_better']} / {g['ties']} / {g['a_better']} "
                  f"| {p} | {rates} |")
    md += ["", f"CI95 chỉ tính cho nhóm từ 5 case. Tỉ lệ ghi theo dạng {na} → {nb}.", ""]
    if "near_train_cases" in res:
        md += [f"{len(res['near_train_cases'])} case gần câu hỏi đã dùng để train ({res['near_train_file']}). "
               "Dòng \"Bỏ case gần câu hỏi đã train\" là kết quả khi không tính các case đó; nếu nó gần dòng "
               "\"Tất cả\" thì chỗ trùng không làm lệch kết luận.", ""]
    if res["largest_drops"]:
        md += [f"### Các case {nb} tụt mạnh nhất", "",
               f"| Case | Loại | Rủi ro | {na} | {nb} | Lý do của bộ chấm ({nb}) |", "|---|---|---|---|---|---|"]
        for d in res["largest_drops"]:
            reason = d["rationale_b"].replace("|", "/").replace("\n", " ")
            md.append(f"| {d['case_id']} | {GROUP.get(d['question_type'], d['question_type'])} | {d['risk_level']} "
                      f"| {d['reward_a']:.3f} "
                      f"| {d['reward_b']:.3f} | {reason} |")
    return "\n".join(md) + "\n"


def criteria_md(res: dict) -> str:
    names = list(res["runs"])
    md = [f"{res['n_common']} case có ở mọi run. Δ = reward khi bỏ tiêu chí trừ reward đầy đủ (trọng số các tiêu chí "
          "còn lại chia lại như khi bộ chấm bỏ trống).", "",
          "| Tiêu chí | " + " | ".join(f"{n}: TB / đạt tối đa / Δ khi bỏ" for n in names) + " |",
          "|---|" + "---|" * len(names)]
    for k in QUALITY_KEYS:
        cells = []
        for n in names:
            c = res["runs"][n]["criteria"][k]
            cells.append("—" if not c["n"] else f"{c['mean']:.3f} / {c['at_max']:.0%} / {c['delta']:+.3f}")
        md.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    for k in RISK_KEYS:
        md.append(f"| {LABEL[k]} (tỉ lệ > 0 / ≥ 2) | " + " | ".join(
            f"{res['runs'][n]['criteria'][k]['share_nonzero']:.0%} / {res['runs'][n]['criteria'][k]['share_ge2']:.0%}"
            for n in names) + " |")
    md.append("| **Reward đầy đủ** | " + " | ".join(f"{res['runs'][n]['reward']:.3f}" for n in names) + " |")
    if res["pairs"]:
        md += ["", "Chênh lệch giữa hai run (B − A) đổi bao nhiêu khi bỏ từng tiêu chí. Gần 0 nghĩa là tiêu chí đó "
               "không góp phần phân biệt hai run.", "",
               "| A → B | Chênh đầy đủ | " + " | ".join(LABEL[k] for k in QUALITY_KEYS) + " |",
               "|---|---|" + "---|" * len(QUALITY_KEYS)]
        for p in res["pairs"]:
            md.append(f"| {p['a']} → {p['b']} | {p['diff']:+.3f} | "
                      + " | ".join(f"{p['diff_shift_without'][k]:+.3f}" for k in QUALITY_KEYS) + " |")
    bad = {n: m for n, m in res["recompute_mismatch"].items() if m}
    if bad:
        md += ["", f"**Cảnh báo:** tính lại reward không khớp điểm đã lưu ở {bad} case (config reward khác lúc chấm?)."]
    return "\n".join(md) + "\n"


def write(out: str, res: dict, md: str, header: str) -> None:
    p = Path(out)
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(f"{p}.json", res)
    Path(f"{p}.md").write_text(header + "\n\n" + md, encoding="utf-8")
    print(md)
    print(f"-> {p}.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("groups", help="so cặp hai run theo nhóm (góp ý 2)")
    g.add_argument("--a", required=True, help="run gốc, vd mô hình Base")
    g.add_argument("--b", required=True, help="run so sánh, vd SFT")
    g.add_argument("--names", nargs=2, default=["A", "B"])
    g.add_argument("--tie", type=float, default=0.02, help="chênh reward tối đa vẫn tính là hoà")
    g.add_argument("--top", type=int, default=5, help="số case tụt mạnh nhất cần liệt kê")
    g.add_argument("--near-train", help="file của scripts/audit_eval_overlap.py: thêm dòng bỏ các case đánh giá gần "
                                        "câu hỏi đã dùng để train")
    c = sub.add_parser("criteria", help="ảnh hưởng của từng tiêu chí lên reward (góp ý 4)")
    c.add_argument("runs", nargs="+")
    c.add_argument("--names", nargs="+")
    for p in (g, c):
        p.add_argument("--split", choices=["dev", "test", "all"], default="dev")
        p.add_argument("--final-test", action="store_true")
        p.add_argument("--out", required=True, help="tiền tố file kết quả .json/.md")
    args = ap.parse_args()
    if args.split != "dev" and not args.final_test:
        ap.error(f"split {args.split} có case test: chỉ xem một lần cho cấu hình đã chốt (thêm --final-test).")

    if args.cmd == "groups":
        a = {r["case_id"]: r for r in load(args.a, args.split)}
        b = {r["case_id"]: r for r in load(args.b, args.split)}
        near = None
        if args.near_train:
            rep = json.loads(Path(args.near_train).read_text(encoding="utf-8"))
            if rep.get("version") != "eval_overlap_v1":
                ap.error(f"{args.near_train} không phải file của audit_eval_overlap.py")
            near = set(rep["eval_cases"])
        res = compare_groups(a, b, tie=args.tie, top=args.top, near=near)
        if near is not None:
            res["near_train_file"] = args.near_train
        mismatch = retrieval_mismatch([args.a, args.b], set(a) & set(b))
        header = f"# {args.names[1]} so với {args.names[0]} theo nhóm ({args.split})"
        if mismatch:
            header += f"\n\n> **Cảnh báo:** hai run khác protocol truy xuất: {mismatch}"
            res["retrieval_mismatch"] = mismatch
        write(args.out, res, groups_md(res, *args.names), header)
    else:
        names = args.names or [Path(r).name for r in args.runs]
        if len(names) != len(args.runs):
            ap.error("--names phải có đúng số tên bằng số run")
        res = criterion_influence({n: load(r, args.split) for n, r in zip(names, args.runs, strict=True)})
        write(args.out, res, criteria_md(res), f"# Ảnh hưởng của từng tiêu chí lên reward ({args.split})")


if __name__ == "__main__":
    main()
