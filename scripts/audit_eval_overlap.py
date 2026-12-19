"""Case đánh giá nào gần câu hỏi đã dùng để train (DPO, SFT)? Không gọi API, không cần GPU.

Dùng khi train trên một bộ câu hỏi chưa được lọc theo nghĩa với bộ đánh giá, vd bộ DPO v2 313 câu (`dpo_v2_313`, chỉ
lọc theo chữ). Ba lớp so sánh giống hệt luật đã lọc `dpo_pool_v1` (xem gout_llmops.data.overlap.near_pairs): Jaccard
ký tự >= 0.40, cosine cả hội thoại >= 0.85, cosine lượt hỏi cuối với từng lượt của case đánh giá >= 0.85, với đúng mô
hình embedding của RAG.

  PYTHONPATH=src python scripts/audit_eval_overlap.py \
      --train artifacts/dpo_v2/data_dpo_v2_313.jsonl --out artifacts/dpo_v2/eval_overlap_313.json

File kết quả liệt kê từng case dev/test bị chạm tới kèm câu train gần nhất. Đưa nó vào
`scripts/analyze_runs.py groups --near-train <file>` để mọi bảng so sánh có thêm dòng "bỏ các case gần dữ liệu train".
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import yaml

from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl, write_json
from gout_llmops.data.overlap import DEFAULT_SEM_EVAL, DEFAULT_THRESHOLD, near_pairs, sentence_encoder, user_turns

VERSION = "eval_overlap_v1"


def encoder(rag_config: str):
    emb = yaml.safe_load(Path(rag_config).read_text(encoding="utf-8"))["embedding"]
    try:
        enc = sentence_encoder(emb["model_id"], emb.get("revision"))
    except ImportError as e:
        raise SystemExit("So theo nghĩa cần sentence-transformers (pip install -e '.[rag]'). "
                         "Cố ý chỉ so chữ: --semantic off.") from e
    return enc, {"model_id": emb["model_id"], "revision": emb.get("revision"), "rag_config": rag_config}


def build_report(train_path: str, train: list[dict], evals: dict[str, tuple[str, list[dict]]],
                 pairs: list[dict], method: dict) -> dict:
    labels, split_of = {}, {}
    for split, (_, rows) in evals.items():
        for r in rows:
            split_of[r["case_id"]] = split
            labels[r["case_id"]] = r.get("labels", {})
    first_turn = {str(r.get("id")): user_turns(r)[0] for r in train}
    cases: dict[str, dict] = {}
    for p in pairs:
        c = cases.setdefault(p["eval_id"], {"split": split_of[p["eval_id"]],
                                            "question_type": labels[p["eval_id"]].get("question_type"),
                                            "risk_level": labels[p["eval_id"]].get("risk_level"), "matches": []})
        c["matches"].append({**{k: p[k] for k in ("train_id", "kind", "score")},
                             "train_first_turn": first_turn.get(p["train_id"], "")[:200]})
    for c in cases.values():
        c["matches"].sort(key=lambda m: -m["score"])
    by_type = Counter((c["split"], c["question_type"]) for c in cases.values())
    return {
        "version": VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train": {"path": train_path, "sha256": sha256_file(train_path), "n": len(train)},
        "eval": [{"split": s, "path": p, "sha256": sha256_file(p), "n": len(rows)} for s, (p, rows) in evals.items()],
        "method": method,
        "summary": {
            "train_rows_near": len({p["train_id"] for p in pairs}),
            "eval_cases_near": dict(Counter(c["split"] for c in cases.values())),
            "eval_cases_total": {s: len(rows) for s, (_, rows) in evals.items()},
            "by_kind": dict(Counter(p["kind"] for p in pairs)),
            "by_split_question_type": {f"{s}/{q}": n for (s, q), n in sorted(by_type.items())},
        },
        "eval_cases": dict(sorted(cases.items())),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True, help="jsonl câu hỏi đã dùng để train (id, turns)")
    ap.add_argument("--eval", nargs="+", default=["data/testset_v03/dev.jsonl", "data/testset_v03/test.jsonl"],
                    help="các split của bộ đánh giá; tên split lấy theo tên file")
    ap.add_argument("--rag-config", default="configs/rag/rag_v1.yaml", help="lấy mô hình embedding của RAG")
    ap.add_argument("--semantic", choices=["on", "off"], default="on")
    ap.add_argument("--lex-threshold", type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--sem-threshold", type=float, default=DEFAULT_SEM_EVAL)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    train = read_jsonl(args.train)
    evals = {Path(p).stem: (p, read_jsonl(p)) for p in args.eval}
    if len(evals) != len(args.eval):
        ap.error("hai file --eval trùng tên split")
    enc, emb = encoder(args.rag_config) if args.semantic == "on" else (None, None)
    pairs = near_pairs(train, [r for _, rows in evals.values() for r in rows], lex_threshold=args.lex_threshold,
                       encode=enc, sem_threshold=args.sem_threshold)
    method = {"lexical": {"metric": "Jaccard 4-gram ký tự, lượt hỏi bất kỳ của hai bên",
                          "threshold": args.lex_threshold},
              "semantic": ({"metric": "cosine cả hội thoại; cosine lượt hỏi cuối của câu train với từng lượt của "
                                      "case đánh giá", "threshold": args.sem_threshold, "embedding": emb}
                           if enc else "disabled")}
    rep = build_report(args.train, train, evals, pairs, method)
    write_json(args.out, rep)
    s = rep["summary"]
    print(f"{s['train_rows_near']}/{len(train)} câu train gần ít nhất một case đánh giá")
    for split, n in s["eval_cases_total"].items():
        print(f"  {split}: {s['eval_cases_near'].get(split, 0)}/{n} case bị chạm tới")
    print(f"  theo lớp: {s['by_kind']}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
