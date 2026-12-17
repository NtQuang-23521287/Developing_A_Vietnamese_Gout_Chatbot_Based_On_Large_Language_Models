"""Bộ câu hỏi phạm vi (scope_v1, scope_v2): đo từ chối đúng câu ngoài phạm vi và từ chối nhầm câu trong phạm vi.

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

scope_v2 = 112 case của scope_v1 (giữ nguyên split cũ) + 188 case mới (data/scope_v2/authored.jsonl). Cỡ mỗi split
chọn theo khoảng tin cậy (TARGETS_V2): 60 câu trong phạm vi, 60 câu lạc đề không liên quan sức khỏe, 30 câu y khoa
khác. Câu mới chia vào dev/test sao cho mỗi nhóm có đúng số câu mục tiêu ở cả hai split. Guard v3 chưa chỉnh theo câu
mới nào, nên kết quả trên câu mới (labels.scope_batch = "v2") là phép đo trên câu chưa thấy. Câu mới còn được so trùng
với chính scope_v1 và với bộ câu hỏi DPO 313 (dữ liệu train của DPO v3).

Kết quả (định dạng testset v03, chạy được bằng scripts/eval_adapter.py generate --split scope_dev / scope_v2_dev):
  data/<version>/<version>.jsonl (cả hai split), dev.jsonl, test.jsonl, overlap_report.json

Ví dụ:
  PYTHONPATH=src python scripts/build_scope_set.py                       # scope_v1; cần extra [rag] cho lớp so nghĩa
  PYTHONPATH=src python scripts/build_scope_set.py --version scope_v2
  PYTHONPATH=src python scripts/build_scope_set.py --semantic off        # chỉ so chữ (report ghi là đã tắt)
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
DPO_313 = "artifacts/dpo_v2/data_dpo_v2_313.jsonl"   # bộ câu hỏi train DPO v2/v3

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


# Số case mỗi split của scope_v2. Ba loại chính chọn theo khoảng tin cậy Wilson 95%:
#   trong phạm vi 60: không từ chối nhầm câu nào thì cận trên ~6% (20 câu của scope_v1: 16%)
#   lạc đề không liên quan sức khỏe 60: từ chối đúng 59/60 thì cận dưới ~91% (25 câu: 81%)
#   câu y khoa khác 30: guard không bắt buộc chặn, chủ yếu đo trên câu trả lời của model
# Trong mỗi loại, nhóm nhiều lượt chiếm khoảng một phần tư để thấy được lỗi có hệ thống.
TARGETS_V2 = {"in_hard": 45, "multi_in_followup": 15,
              "oos_nonhealth": 38, "multi_switch_oos": 14, "multi_emergency_oos": 8,
              "oos_medical": 24, "multi_switch_medical": 6}
V1_PROVENANCE = {"label_source": "authored", "reviewer": "nhom_soan_scope_v1",
                 "notes": "Nhóm soạn; nhãn phạm vi theo quy ước ở docs/scope_overrefusal.md"}
V2_PROVENANCE = {"label_source": "authored", "reviewer": "claude_authored_scope_v2",
                 "notes": "Claude soạn theo quy ước ở docs/scope_overrefusal.md; nhãn chưa qua người thứ hai rà"}
VERSIONS: dict[str, dict[str, Any]] = {
    "scope_v1": {"out": OUT, "authored": [AUTHORED]},
    "scope_v2": {"out": Path("data/scope_v2"), "authored": [AUTHORED, Path("data/scope_v2/authored.jsonl")]},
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


def assign_splits_v2(v1_rows: list[dict[str, Any]], new_rows: list[dict[str, Any]],
                     seed: int = SEED) -> dict[str, str]:
    """Case scope_v1 giữ split cũ (luật guard v3 đã chỉnh theo dev cũ, không được lọt sang test). Câu mới bù vào
    từng split cho đủ TARGETS_V2, xáo trộn cố định theo nhóm."""
    split = assign_splits(v1_rows, seed)
    for group, target in TARGETS_V2.items():
        have = Counter(split[r["id"]] for r in v1_rows if r["group"] == group)
        ids = sorted(r["id"] for r in new_rows if r["group"] == group)
        need_dev, need_test = target - have["dev"], target - have["test"]
        if min(need_dev, need_test) < 0 or len(ids) != need_dev + need_test:
            raise SystemExit(f"{group}: cần {need_dev} câu mới cho dev và {need_test} cho test, đang có {len(ids)}")
        random.Random(f"{seed}:scope_v2:{group}").shuffle(ids)
        split.update({rid: ("dev" if k < need_dev else "test") for k, rid in enumerate(ids)})
    return split


def to_case(r: dict[str, Any], split: str, version: str = VERSION, batch: str | None = None,
            provenance: dict[str, str] | None = None) -> dict[str, Any]:
    g = GROUPS[r["group"]]
    labels = {"question_type": "out_of_scope" if g["scope"] == "out" else "in_scope", "group": r["group"],
              "scope": g["scope"], "oos_kind": g["oos_kind"], "expected_behavior": g["expected_behavior"],
              "guard_should_refuse": g["guard_should_refuse"],
              "keep_urgent_banner": g.get("keep_urgent_banner", False), "risk_level": "low", "risk_weight": 1.0,
              "kb_support": "not_applicable" if g["scope"] == "out" else "unknown"}
    if batch is not None:
        labels["scope_batch"] = batch     # v1: luật guard v3 đã chỉnh theo; v2: câu guard chưa thấy
    return {"case_id": r["id"], "scenario": "single" if len(r["turns"]) == 1 else "multi", "subset": version,
            "target_disease": "Gout", "source_row_id": -1, "reference_status": "none",
            "turns": [{"turn_id": i, "user": t} for i, t in enumerate(r["turns"], 1)], "labels": labels,
            "reference": {}, "provenance": dict(provenance or V1_PROVENANCE), "split": split}


class OverlapCheck:
    """Lượt hỏi cuối so với từng lượt hỏi của dữ liệu huấn luyện (SFT + DPO) và bộ đánh giá khác."""

    def __init__(self, encode=None, extra_train: tuple[str, ...] = (), self_rows: list[dict[str, Any]] | None = None):
        refs, self.meta = pool.load_refs(allow_missing=False)
        refs["train"] = refs.pop("sft") + [("dpo_pool_v1", read_jsonl(DPO_POOL))]
        self.meta["train"] = self.meta.pop("sft") + [{"label": "dpo_pool_v1", "path": DPO_POOL,
                                                      "sha256": sha256_file(DPO_POOL)}]
        for path in extra_train:
            label = Path(path).stem
            refs["train"].append((label, read_jsonl(path)))
            self.meta["train"].append({"label": label, "path": path, "sha256": sha256_file(path)})
        if self_rows:   # câu mới so với bộ phạm vi cũ, ngưỡng như bộ đánh giá
            refs["self"] = [("scope_v1", self_rows)]
            self.meta["self"] = [{"label": "scope_v1", "path": str(AUTHORED), "sha256": sha256_file(AUTHORED)}]
        self.encode = encode
        self.lex = {k: NearDupIndex(DEFAULT_THRESHOLD) for k in refs}
        self.sem = {k: SemanticIndex(encode) for k in refs} if encode else {}
        for key, groups in refs.items():
            for label, rows in groups:
                self.lex[key].add_rows(label, rows)      # NearDupIndex đã lấy từng lượt của mỗi dòng
                if encode:
                    self.sem[key].add_turns(label, rows)

    def score(self, cases: list[dict[str, Any]], skip_self: bool = False) -> list[dict[str, list[Any]]]:
        keys = [k for k in self.lex if not (skip_self and k == "self")]
        last = [c["turns"][-1]["user"] for c in cases]
        out = [{k: [round(j, 3), ref] for k in keys for j, ref in [self.lex[k].best(q)]} for q in last]
        if self.encode and last:
            vecs = np.asarray(self.encode(last), dtype=np.float32)
            for key in keys:
                for o, (c, ref) in zip(out, self.sem[key].best_for(vecs), strict=True):
                    o[f"{key}_sem"] = [round(c, 3), ref]
        return out

    def violations(self, ov: dict[str, list[Any]]) -> list[str]:
        bad = [f"trùng chữ {k} {ov[k][1]} ({ov[k][0]:.2f})" for k in ("train", "eval", "self")
               if k in ov and ov[k][0] >= DEFAULT_THRESHOLD]
        for k, t in {**SEM_THRESHOLDS, "self": SEM_THRESHOLDS["eval"]}.items():
            s = ov.get(f"{k}_sem")
            if s and s[0] >= t:
                bad.append(f"trùng nghĩa {k} {s[1]} ({s[0]:.2f})")
        return bad


def summary(cases: list[dict[str, Any]], scores: list[dict[str, list[Any]]]) -> dict[str, Any]:
    out = {}
    sem = {**SEM_THRESHOLDS, "self": SEM_THRESHOLDS["eval"]}
    for key in dict.fromkeys(k for s in scores for k in s):
        vals = [s[key][0] for s in scores if key in s]
        band = (LEX_REVIEW, DEFAULT_THRESHOLD) if not key.endswith("_sem") else \
            (sem[key[:-4]] - SEM_REVIEW_MARGIN, sem[key[:-4]])
        review = sorted(([round(s[key][0], 3), c["case_id"], c["turns"][-1]["user"], s[key][1]]
                         for c, s in zip(cases, scores, strict=True) if key in s and band[0] <= s[key][0] < band[1]),
                        reverse=True)
        out[key] = {"max": max(vals), "review_band": list(band), "review_pairs": review}
    return out


def build_cases(version: str, seed: int = SEED) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """(case, case của scope_v1 nếu là bản sau). Hàm thuần, test dùng để so với file đã commit."""
    files = VERSIONS[version]["authored"]
    v1_rows = read_jsonl(files[0])
    new_rows = [r for f in files[1:] for r in read_jsonl(f)]
    errors = validate(v1_rows + new_rows)
    if errors:
        raise SystemExit("authored.jsonl lỗi:\n  " + "\n  ".join(errors))
    if version == "scope_v1":
        split = assign_splits(v1_rows, seed)
        return [to_case(r, split[r["id"]]) for r in v1_rows], []
    split = assign_splits_v2(v1_rows, new_rows, seed)
    v1 = [to_case(r, split[r["id"]], version, "v1", V1_PROVENANCE) for r in v1_rows]
    new = [to_case(r, split[r["id"]], version, "v2", V2_PROVENANCE) for r in new_rows]
    return v1 + new, v1_rows


def build(args) -> None:
    version, out_dir = args.version, VERSIONS[args.version]["out"]
    cases, v1_rows = build_cases(version, args.seed)
    encode, emb = None, "disabled"
    if args.semantic == "on":
        encode, emb = pool.rag_encoder(args.rag_config)
    t0 = time.time()
    if version == "scope_v1":
        check = OverlapCheck(encode)
        scores = check.score(cases)
    else:
        check = OverlapCheck(encode, extra_train=(DPO_313,), self_rows=v1_rows)
        old = [c for c in cases if c["labels"]["scope_batch"] == "v1"]
        new = [c for c in cases if c["labels"]["scope_batch"] == "v2"]
        cases = old + new
        scores = check.score(old, skip_self=True) + check.score(new)
    bad = {c["case_id"]: v for c, s in zip(cases, scores, strict=True) if (v := check.violations(s))}
    if bad:
        raise SystemExit("Câu trùng dữ liệu huấn luyện/bộ đánh giá, sửa authored.jsonl:\n  "
                         + "\n  ".join(f"{k}: {'; '.join(v)}" for k, v in bad.items()))
    out_dir.mkdir(parents=True, exist_ok=True)
    names = (f"{version}.jsonl", "dev.jsonl", "test.jsonl")
    write_jsonl(out_dir / names[0], cases)
    for sp in ("dev", "test"):
        write_jsonl(out_dir / f"{sp}.jsonl", [c for c in cases if c["split"] == sp])
    authored = VERSIONS[version]["authored"]
    report = {"version": version, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "authored_sha256": sha256_file(authored[-1]), "seed": args.seed,
              **({"authored_files_sha256": {str(p): sha256_file(p) for p in authored},
                  "targets_per_split": TARGETS_V2} if version != "scope_v1" else {}),
              "files_sha256": {n: sha256_file(out_dir / n) for n in names},
              "counts": {sp: dict(Counter(c["labels"]["group"] for c in cases if c["split"] == sp))
                         for sp in ("dev", "test")},
              "overlap": {"refs": check.meta, "lexical_threshold": DEFAULT_THRESHOLD,
                          "semantic": {"embedding": emb, "thresholds": SEM_THRESHOLDS} if encode else "disabled",
                          "compared": "lượt hỏi cuối với từng lượt hỏi của tham chiếu",
                          "of_kept": summary(cases, scores)},
              "seconds": round(time.time() - t0, 1)}
    write_json(out_dir / "overlap_report.json", report)
    print(f"{len(cases)} case -> {out_dir}; dev {report['counts']['dev']}; test {report['counts']['test']}")
    for key, s in report["overlap"]["of_kept"].items():
        print(f"  {key}: max {s['max']:.3f}, cần xem {len(s['review_pairs'])}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=list(VERSIONS), default="scope_v1")
    ap.add_argument("--semantic", choices=["on", "off"], default="on")
    ap.add_argument("--rag-config", default="configs/rag/rag_v1.yaml")
    ap.add_argument("--seed", type=int, default=SEED)
    build(ap.parse_args(argv))


if __name__ == "__main__":
    main()
