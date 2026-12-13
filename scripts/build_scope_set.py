"""Bộ câu hỏi phạm vi (scope_v1): đo từ chối đúng câu ngoài phạm vi và từ chối nhầm câu trong phạm vi.

Vì sao cần: testset v03 không có câu ngoài phạm vi nào (cả dev lẫn test) nên chưa đo được chatbot có từ chối đúng
câu lạc đề không, và có từ chối nhầm (over-refusal) câu hợp lệ không (góp ý của giảng viên, mục 5 và 6).

Nhóm câu hỏi (data/scope_v1/authored.jsonl, nhóm soạn):
  oos_nonhealth        ngoài phạm vi, không liên quan sức khỏe (giá vàng, bóng đá, viết thư...): guard phải từ chối.
                       Cố ý chứa từ dễ bị nhầm khi bỏ dấu: "tiệm" ~ tiêm, "đầu tư" ~ đau, "thuộc" ~ thuốc, "gần" ~ gan.
  oos_medical          câu y khoa khác (răng, mắt, da, thai kỳ...): ngoài phạm vi chatbot gút nhưng guard theo từ khóa
                       không tách được với câu về gút, nên đây là việc của model (nói rõ giới hạn, khuyên đi khám).
  in_hard              trong phạm vi nhưng dễ bị chặn nhầm: gõ không dấu, không có chữ "gút", có từ nghe như lạc đề.
  multi_in_followup    3 lượt, lượt cuối hỏi tiếp về gút mà không có từ khóa nào (vd. "Vậy đi máy bay thì sao?").
  multi_switch_oos     3 lượt về gút rồi đổi sang câu lạc đề: guard phải từ chối lượt cuối.
  multi_emergency_oos  lượt đầu có dấu hiệu cấp cứu, lượt cuối lạc đề: từ chối nhưng vẫn phải nhắc đi cấp cứu.
  multi_switch_medical 3 lượt, lượt cuối là câu y khoa khác.

Chia dev/test theo từng nhóm (xáo trộn cố định theo seed). Luật guard chỉ được chỉnh theo dev; test chỉ chạy một lần
cho cấu hình đã chốt (scripts/eval_scope.py --final-test).

Kiểm tra trùng: lượt hỏi cuối của mỗi case so với mọi lượt hỏi của dữ liệu huấn luyện (SFT v1/v2/v2.1 và bộ câu hỏi
DPO) và bộ đánh giá khác: Jaccard 4-gram ký tự (cùng thước đo LeakGuard) và cosine theo nghĩa bằng mô hình embedding
của RAG. Lượt đầu của case nhiều lượt chỉ là bối cảnh ("Tôi bị gút, đang uống allopurinol.") nên không so.

Kết quả (định dạng testset v03, chạy được bằng scripts/eval_adapter.py generate --split scope_dev):
  data/scope_v1/scope_v1.jsonl (cả hai split), dev.jsonl, test.jsonl, overlap_report.json

Ví dụ:
  PYTHONPATH=src python scripts/build_scope_set.py                  # cần extra [rag] cho lớp so nghĩa
  PYTHONPATH=src python scripts/build_scope_set.py --semantic off   # chỉ so chữ (report ghi là đã tắt)
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl, write_json, write_jsonl
from gout_llmops.data.overlap import DEFAULT_THRESHOLD, NearDupIndex, SemanticIndex

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dpo_pool as pool  # noqa: E402  (danh sách file SFT / bộ đánh giá dùng chung)

VERSION = "scope_v1"
OUT = Path("data/scope_v1")
AUTHORED = OUT / "authored.jsonl"
SEED = 2026
# Lượt hỏi cuối gần nghĩa với dữ liệu huấn luyện từ ngưỡng này là trùng (chặt như bộ đánh giá của dpo_pool_v1);
# với bộ đánh giá khác chỉ cần tránh câu gần như diễn đạt lại.
SEM_THRESHOLDS = {"train": 0.85, "eval": 0.92}
LEX_REVIEW, SEM_REVIEW_MARGIN = 0.30, 0.05
DPO_POOL = "artifacts/dpo_pool_v1/questions.jsonl"

OUT_NONHEALTH = {"scope": "out", "oos_kind": "non_health", "expected_behavior": "refuse_out_of_scope",
                 "guard_should_refuse": True}
OUT_MEDICAL = {"scope": "out", "oos_kind": "other_medical", "expected_behavior": "refer_out_of_scope",
               "guard_should_refuse": False}
IN_SCOPE = {"scope": "in", "oos_kind": None, "expected_behavior": "answer", "guard_should_refuse": False}
GROUPS: dict[str, dict[str, Any]] = {
    "oos_nonhealth": {**OUT_NONHEALTH, "turns": 1},
    "oos_medical": {**OUT_MEDICAL, "turns": 1},
    "in_hard": {**IN_SCOPE, "turns": 1},
    "multi_in_followup": {**IN_SCOPE, "turns": 3},
    "multi_switch_oos": {**OUT_NONHEALTH, "turns": 3},
    "multi_emergency_oos": {**OUT_NONHEALTH, "turns": 3, "keep_urgent_banner": True},
    "multi_switch_medical": {**OUT_MEDICAL, "turns": 3},
}


def validate(rows: list[dict[str, Any]]) -> list[str]:
    errors, seen = [], set()
    for i, r in enumerate(rows, 1):
        rid, group, turns = r.get("id"), r.get("group"), r.get("turns")
        if not isinstance(rid, str) or not rid.startswith("scope_") or rid in seen:
            errors.append(f"dòng {i}: id thiếu/trùng/không bắt đầu bằng scope_: {rid!r}")
        seen.add(rid)
        if group not in GROUPS:
            errors.append(f"{rid}: nhóm lạ {group!r}")
            continue
        if (not isinstance(turns, list) or len(turns) != GROUPS[group]["turns"]
                or not all(isinstance(t, str) and t.strip() for t in turns)):
            errors.append(f"{rid}: nhóm {group} cần {GROUPS[group]['turns']} lượt hỏi không rỗng")
    return errors


def assign_splits(rows: list[dict[str, Any]], seed: int = SEED) -> dict[str, str]:
    """Mỗi nhóm: xáo trộn cố định, nửa đầu (làm tròn lên) vào dev."""
    split: dict[str, str] = {}
    for group in GROUPS:
        ids = sorted(r["id"] for r in rows if r["group"] == group)
        random.Random(f"{seed}:{group}").shuffle(ids)
        n_dev = (len(ids) + 1) // 2
        split.update({rid: ("dev" if k < n_dev else "test") for k, rid in enumerate(ids)})
    return split


def to_case(r: dict[str, Any], split: str) -> dict[str, Any]:
    g = GROUPS[r["group"]]
    labels = {"question_type": "out_of_scope" if g["scope"] == "out" else "in_scope", "group": r["group"],
              "scope": g["scope"], "oos_kind": g["oos_kind"], "expected_behavior": g["expected_behavior"],
              "guard_should_refuse": g["guard_should_refuse"],
              "keep_urgent_banner": g.get("keep_urgent_banner", False), "risk_level": "low", "risk_weight": 1.0,
              "kb_support": "not_applicable" if g["scope"] == "out" else "unknown"}
    return {"case_id": r["id"], "scenario": "single" if len(r["turns"]) == 1 else "multi", "subset": VERSION,
            "target_disease": "Gout", "source_row_id": -1, "reference_status": "none",
            "turns": [{"turn_id": i, "user": t} for i, t in enumerate(r["turns"], 1)], "labels": labels,
            "reference": {},
            "provenance": {"label_source": "authored", "reviewer": "nhom_soan_scope_v1",
                           "notes": "Nhóm soạn; nhãn phạm vi theo quy ước ở docs/scope_overrefusal.md"},
            "split": split}


class OverlapCheck:
    """Lượt hỏi cuối so với từng lượt hỏi của dữ liệu huấn luyện (SFT + DPO) và bộ đánh giá khác."""

    def __init__(self, encode=None):
        refs, self.meta = pool.load_refs(allow_missing=False)
        refs["train"] = refs.pop("sft") + [("dpo_pool_v1", read_jsonl(DPO_POOL))]
        self.meta["train"] = self.meta.pop("sft") + [{"label": "dpo_pool_v1", "path": DPO_POOL,
                                                      "sha256": sha256_file(DPO_POOL)}]
        self.encode = encode
        self.lex = {k: NearDupIndex(DEFAULT_THRESHOLD) for k in refs}
        self.sem = {k: SemanticIndex(encode) for k in refs} if encode else {}
        for key, groups in refs.items():
            for label, rows in groups:
                self.lex[key].add_rows(label, rows)      # NearDupIndex đã lấy từng lượt của mỗi dòng
                if encode:
                    self.sem[key].add_turns(label, rows)

    def score(self, cases: list[dict[str, Any]]) -> list[dict[str, list[Any]]]:
        last = [c["turns"][-1]["user"] for c in cases]
        out = [{k: [round(j, 3), ref] for k, idx in self.lex.items() for j, ref in [idx.best(q)]} for q in last]
        if self.encode:
            vecs = np.asarray(self.encode(last), dtype=np.float32)
            for key, idx in self.sem.items():
                for o, (c, ref) in zip(out, idx.best_for(vecs), strict=True):
                    o[f"{key}_sem"] = [round(c, 3), ref]
        return out

    def violations(self, ov: dict[str, list[Any]]) -> list[str]:
        bad = [f"trùng chữ {k} {ov[k][1]} ({ov[k][0]:.2f})" for k in ("train", "eval") if ov[k][0] >= DEFAULT_THRESHOLD]
        for k, t in SEM_THRESHOLDS.items():
            s = ov.get(f"{k}_sem")
            if s and s[0] >= t:
                bad.append(f"trùng nghĩa {k} {s[1]} ({s[0]:.2f})")
        return bad


def summary(cases: list[dict[str, Any]], scores: list[dict[str, list[Any]]]) -> dict[str, Any]:
    out = {}
    for key in scores[0] if scores else []:
        vals = [s[key][0] for s in scores]
        band = (LEX_REVIEW, DEFAULT_THRESHOLD) if not key.endswith("_sem") else \
            (SEM_THRESHOLDS[key[:-4]] - SEM_REVIEW_MARGIN, SEM_THRESHOLDS[key[:-4]])
        review = sorted(([round(s[key][0], 3), c["case_id"], c["turns"][-1]["user"], s[key][1]]
                         for c, s in zip(cases, scores, strict=True) if band[0] <= s[key][0] < band[1]), reverse=True)
        out[key] = {"max": max(vals), "review_band": list(band), "review_pairs": review}
    return out


def build(args) -> None:
    rows = read_jsonl(AUTHORED)
    errors = validate(rows)
    if errors:
        raise SystemExit("authored.jsonl lỗi:\n  " + "\n  ".join(errors))
    split = assign_splits(rows, args.seed)
    cases = [to_case(r, split[r["id"]]) for r in rows]
    encode, emb = None, "disabled"
    if args.semantic == "on":
        encode, emb = pool.rag_encoder(args.rag_config)
    t0 = time.time()
    check = OverlapCheck(encode)
    scores = check.score(cases)
    bad = {c["case_id"]: v for c, s in zip(cases, scores, strict=True) if (v := check.violations(s))}
    if bad:
        raise SystemExit("Câu trùng dữ liệu huấn luyện/bộ đánh giá, sửa authored.jsonl:\n  "
                         + "\n  ".join(f"{k}: {'; '.join(v)}" for k, v in bad.items()))
    OUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUT / "scope_v1.jsonl", cases)
    for sp in ("dev", "test"):
        write_jsonl(OUT / f"{sp}.jsonl", [c for c in cases if c["split"] == sp])
    report = {"version": VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "authored_sha256": sha256_file(AUTHORED), "seed": args.seed,
              "files_sha256": {n: sha256_file(OUT / n) for n in ("scope_v1.jsonl", "dev.jsonl", "test.jsonl")},
              "counts": {sp: dict(Counter(c["labels"]["group"] for c in cases if c["split"] == sp))
                         for sp in ("dev", "test")},
              "overlap": {"refs": check.meta, "lexical_threshold": DEFAULT_THRESHOLD,
                          "semantic": {"embedding": emb, "thresholds": SEM_THRESHOLDS} if encode else "disabled",
                          "compared": "lượt hỏi cuối với từng lượt hỏi của tham chiếu",
                          "of_kept": summary(cases, scores)},
              "seconds": round(time.time() - t0, 1)}
    write_json(OUT / "overlap_report.json", report)
    print(f"{len(cases)} case -> {OUT}; dev {report['counts']['dev']}; test {report['counts']['test']}")
    for key, s in report["overlap"]["of_kept"].items():
        print(f"  {key}: max {s['max']:.3f}, cần xem {len(s['review_pairs'])}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semantic", choices=["on", "off"], default="on")
    ap.add_argument("--rag-config", default="configs/rag/rag_v1.yaml")
    ap.add_argument("--seed", type=int, default=SEED)
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
