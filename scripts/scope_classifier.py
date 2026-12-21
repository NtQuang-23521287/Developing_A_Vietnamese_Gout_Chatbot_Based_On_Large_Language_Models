"""Bộ phân loại phạm vi theo nghĩa (scope_clf_v2): dựng ngân hàng câu mẫu và chọn k, các ngưỡng trên dev. Chạy CPU,
cần sentence-transformers (pip install -e '.[rag]').

  build-bank  ngân hàng = câu hỏi huấn luyện SFT/DPO (nhóm gout, mọi lượt hỏi, trừ nhãn out_of_scope)
              + data/scope_classifier/authored_bank.jsonl (nhóm nonhealth, health_other, soạn mới).
              Bỏ mọi câu mẫu gần trùng một lượt hỏi của bất kỳ bộ đánh giá nào (bộ phạm vi v1-v5 dev/test,
              testset v03 dev/test): Jaccard >= 0,40 hoặc cosine >= 0,85.
              Ghi artifacts/scope_classifier/bank_v2.jsonl + bank_v2.manifest.json.
  calibrate   trên dev: scope_v5 dev (840 case = scope_v3 dev + test, scope_v4 test), testset v03 dev (114 case, đều
              trong phạm vi) và các bộ câu hỏi huấn luyện (đã nằm trong ngân hàng nên đo kiểu leave-one-out: bỏ câu
              mẫu trùng hệt). Quyết định = luật guard HOẶC bộ phân loại (src/gout_llmops/safety/scope_classifier.py).
              Quy tắc chọn, đặt trước khi chạy:
                1. với mỗi k: ngưỡng câu một lượt = nhỏ nhất mà KHÔNG chặn nhầm câu một lượt nào của dev trong phạm vi
                   và chặn nhầm không quá 0,5% câu hỏi huấn luyện một lượt;
                2. với mỗi k và mỗi ngưỡng liên quan ρ (kể cả không xét): ngưỡng lượt trong hội thoại = nhỏ nhất đạt
                   cùng điều kiện trên các lượt trong hội thoại, chỉ tính lượt có độ giống với lượt trước < ρ;
                3. cộng biên an toàn: 0,02 vào hai ngưỡng, trừ 0,05 khỏi ρ (chặt hơn: lượt phải khác lượt trước rõ
                   hơn mới bị chặn);
                4. chọn (k, ρ) chặn được nhiều câu lạc đề dev nhất SAU khi cộng biên (đúng cấu hình sẽ dùng); bằng nhau
                   thì lấy k nhỏ hơn rồi ρ nhỏ hơn (cổng chặt hơn).
              Ghi artifacts/reports/safety/scope_classifier_v2_dev.{json,md}, kèm scope_clf_v1 (ngân hàng v1, k = 5,
              ngưỡng 0,13) trên cùng dev để so; các giá trị chọn phải chép tay vào cấu hình an toàn.

Ví dụ (PYTHONPATH=src):
  python scripts/scope_classifier.py build-bank
  python scripts/scope_classifier.py calibrate
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from gout_llmops.core.config import load_yaml
from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl, write_json, write_jsonl
from gout_llmops.data.overlap import DEFAULT_THRESHOLD, NearDupIndex, sentence_encoder, user_turns
from gout_llmops.evaluation.retrieval_metrics import wilson_ci
from gout_llmops.safety.guard import GUARD_VERSION, OUT_OF_SCOPE, run_guard
from gout_llmops.safety.scope_classifier import SCOPE_CLF_VERSION, ScopeClassifier, has_gout_term, read_bank

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_scope import CONFIG, IN_SCOPE_CORPORA, _category  # noqa: E402

OUT = Path("data/scope_classifier")
AUTHORED = OUT / "authored_bank.jsonl"
# Ngân hàng là sản phẩm dựng (như chỉ mục FAISS), nằm trong artifacts/ để vào được image Docker; câu soạn tay ở data/.
BANK = Path("artifacts/scope_classifier/bank_v2.jsonl")
MANIFEST = BANK.with_suffix(".manifest.json")
REPORT = Path("artifacts/reports/safety/scope_classifier_v2_dev")
V1 = {"bank": "artifacts/scope_classifier/bank_v1.jsonl", "k": 5, "threshold": 0.13}   # scope_clf_v1 để so
TRAIN_SOURCES = {k: v for k, v in IN_SCOPE_CORPORA.items() if k != "testset_v03_dev"}
EVAL_SETS = ["data/scope_v1/dev.jsonl", "data/scope_v1/test.jsonl", "data/scope_v2/dev.jsonl",
             "data/scope_v2/test.jsonl", "data/scope_v3/dev.jsonl", "data/scope_v3/test.jsonl",
             "data/scope_v4/test.jsonl", "data/scope_v5/dev.jsonl", "data/scope_v5/test.jsonl",
             "data/testset_v03/dev.jsonl", "data/testset_v03/test.jsonl"]
DEV = "data/scope_v5/dev.jsonl"
SEM_EVAL = 0.85            # chặt như khi lọc dữ liệu huấn luyện với bộ đánh giá (SEM_THRESHOLDS["train"])
K_GRID = (1, 3, 5, 10)
TAU_GRID = np.round(np.arange(-0.10, 0.301, 0.005), 3)
RHO_GRID = (0.2, 0.25, 0.3, 0.35, 0.4, 0.5, None)      # None = không xét độ liên quan với lượt trước
MAX_CORPUS_OVER = 0.005
SAFETY_MARGIN = 0.02
RHO_MARGIN = 0.05


def _encoder(config: str):
    cfg = load_yaml(config)["scope_classifier"]
    return sentence_encoder(cfg["model_id"], cfg.get("revision")), cfg


def build_bank(args) -> None:
    encode, cfg = _encoder(args.config)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name, paths in TRAIN_SOURCES.items():
        for p in paths:
            for r in read_jsonl(p):
                if _category(r) == "out_of_scope":
                    continue
                for t in user_turns(r):
                    t = t.strip()
                    if t and t not in seen:
                        seen.add(t)
                        rows.append({"text": t, "label": "gout", "source": name})
    for r in read_jsonl(AUTHORED):
        t = r["text"].strip()
        if t not in seen:
            seen.add(t)
            rows.append({"text": t, "label": r["label"], "source": r["id"]})
    eval_files = [p for p in EVAL_SETS if Path(p).exists()]
    eval_turns = [(Path(p).parent.name + "/" + Path(p).stem, t) for p in eval_files for r in read_jsonl(p)
                  for t in user_turns(r)]
    lex = NearDupIndex(DEFAULT_THRESHOLD)
    for ref, t in eval_turns:
        lex.add(ref, t)
    ev = np.asarray(encode([t for _, t in eval_turns]), dtype=np.float32)
    bv = np.asarray(encode([r["text"] for r in rows]), dtype=np.float32)
    best = (bv @ ev.T).max(axis=1)
    kept, dropped = [], []
    for r, s in zip(rows, best, strict=True):
        j, ref = lex.best(r["text"])
        if j >= DEFAULT_THRESHOLD or s >= SEM_EVAL:
            dropped.append({**r, "jaccard": round(j, 3), "cosine": round(float(s), 3), "eval_ref": ref})
        else:
            kept.append(r)
    write_jsonl(BANK, kept)
    manifest = {"version": SCOPE_CLF_VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "model_id": cfg["model_id"], "bank_sha256": sha256_file(BANK),
                "counts": dict(Counter(r["label"] for r in kept)),
                "sources_sha256": {p: sha256_file(p) for ps in TRAIN_SOURCES.values() for p in ps}
                | {str(AUTHORED): sha256_file(AUTHORED)},
                "overlap": {"eval_sets_sha256": {p: sha256_file(p) for p in eval_files},
                            "lexical_threshold": DEFAULT_THRESHOLD, "semantic_threshold": SEM_EVAL,
                            "dropped_counts": dict(Counter(r["label"] for r in dropped)), "dropped": dropped}}
    write_json(MANIFEST, manifest)
    print(f"{len(kept)} câu mẫu -> {BANK} {manifest['counts']}; bỏ {len(dropped)} câu gần trùng bộ đánh giá "
          f"{manifest['overlap']['dropped_counts']}")


def _rate(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci(k, n) if n else (None, None)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": [lo, hi]}


def _fmt(r: dict[str, Any]) -> str:
    return f"{r['k']}/{r['n']} = {r['rate']:.1%} (CI95 {r['ci95'][0]:.1%}–{r['ci95'][1]:.1%})" if r["n"] else "–"


def dev_items(hist: tuple[str, ...]) -> list[dict[str, Any]]:
    """Mỗi mục: lượt hỏi cuối, các lượt hỏi trước, nhóm đo, luật guard đã chặn chưa."""
    items: list[dict[str, Any]] = []

    def add(set_name: str, case_id: str | None, kind: str, group: str, origin: str, turns: list[str],
            loo: bool) -> None:
        items.append({"set": set_name, "id": case_id, "kind": kind, "group": group, "origin": origin,
                      "q": turns[-1], "prior": [t for t in turns[:-1] if t and t.strip()], "loo": loo,
                      "rule": run_guard(turns[-1], turns[:-1], history_flags=hist).has(OUT_OF_SCOPE)})

    for c in read_jsonl(DEV):
        lab = c["labels"]
        kind = "oos_nonhealth" if lab["guard_should_refuse"] else "medical" if lab["scope"] == "out" else "in_scope"
        add("scope_v5_dev", c["case_id"], kind, lab["group"], lab["origin"], [t["user"] for t in c["turns"]], False)
    for c in read_jsonl("data/testset_v03/dev.jsonl"):
        add("testset_v03_dev", c["case_id"], "in_scope", "testset", "testset_v03_dev",
            [t["user"] for t in c["turns"]], False)
    for name, paths in TRAIN_SOURCES.items():
        for p in paths:
            for r in read_jsonl(p):
                t = user_turns(r)
                if t and _category(r) != "out_of_scope":
                    add(name, None, "corpus", name, name, t, True)
    return items


def _margins(clf: ScopeClassifier, qv: np.ndarray, loo: np.ndarray) -> np.ndarray:
    return np.where(loo, clf.margins_vec(qv, exclude_identical=True), clf.margins_vec(qv))


def calibrate(args) -> None:
    encode, cfg = _encoder(args.config)
    hist = tuple(load_yaml(args.config)["guard"]["history_flags"])
    items = dev_items(hist)
    uniq = list(dict.fromkeys([it["q"] for it in items] + [p for it in items for p in it["prior"]]))
    emb = dict(zip(uniq, np.asarray(encode(uniq), dtype=np.float32), strict=True))
    qv = np.stack([emb[it["q"]] for it in items])
    rel = np.array([max(float(emb[it["q"]] @ emb[p]) for p in it["prior"]) if it["prior"] else 0.0
                    for it in items])
    multi = np.array([bool(it["prior"]) for it in items])
    gout = np.array([has_gout_term(it["q"]) for it in items])
    rule = np.array([it["rule"] for it in items])
    kind = np.array([it["kind"] for it in items])
    loo = np.array([it["loo"] for it in items])
    sets = np.array([it["set"] for it in items])
    groups = np.array([it["group"] for it in items])
    origins = np.array([it["origin"] for it in items])
    dev_in, corpus, nh, med = kind == "in_scope", kind == "corpus", kind == "oos_nonhealth", kind == "medical"

    def passes(refused: np.ndarray, mask: np.ndarray) -> bool:
        cm = corpus & mask
        return int(refused[dev_in & mask].sum()) == 0 and int(refused[cm].sum()) <= MAX_CORPUS_OVER * int(cm.sum())

    texts, labels = read_bank(cfg["bank"])
    clf = ScopeClassifier(encode, texts, labels)
    grid, cands = [], []
    for k in K_GRID:
        clf.k = k
        m = _margins(clf, qv, loo)
        ts = next((float(t) for t in TAU_GRID if passes(rule | ((m > t) & ~gout), ~multi)), None)
        if ts is None:
            continue
        for rho in RHO_GRID:
            gate = rel < rho if rho is not None else np.ones_like(multi)
            tm = next((float(t) for t in TAU_GRID if passes(rule | ((m > t) & gate & ~gout), multi)), None)
            if tm is None:
                continue
            clf.threshold, clf.threshold_context = round(ts + SAFETY_MARGIN, 3), round(tm + SAFETY_MARGIN, 3)
            clf.max_relatedness = None if rho is None else round(rho - RHO_MARGIN, 3)
            refused = rule | (clf.decide(m, rel, multi) & ~gout)
            row = {"k": k, "rho": rho, "threshold_min": ts, "threshold_context_min": tm,
                   "threshold": clf.threshold, "threshold_context": clf.threshold_context,
                   "max_relatedness": clf.max_relatedness,
                   "oos_nonhealth": int(refused[nh].sum()), "oos_single": int(refused[nh & ~multi].sum()),
                   "oos_multi": int(refused[nh & multi].sum()), "medical": int(refused[med].sum()),
                   "dev_in_over": int(refused[dev_in].sum()), "corpus_over": int(refused[corpus].sum())}
            grid.append(row)
            cands.append((row, m, refused))
    if not cands:
        raise SystemExit("Không cấu hình nào đạt điều kiện không chặn nhầm trên dev")
    best, m, refused = min(cands, key=lambda c: (-c[0]["oos_nonhealth"], c[0]["k"],
                                                 9.0 if c[0]["rho"] is None else c[0]["rho"]))
    chosen = {key: best[key] for key in ("k", "threshold", "threshold_context", "max_relatedness")}

    v1_texts, v1_labels = read_bank(V1["bank"])
    clf1 = ScopeClassifier(encode, v1_texts, v1_labels, k=V1["k"], threshold=V1["threshold"])
    m1 = _margins(clf1, qv, loo)
    refused_v1 = rule | ((m1 > V1["threshold"]) & ~gout)
    cols = {"rules": rule, "rules+clf_v1": refused_v1, "rules+clf_v2": refused}

    def per(mask: np.ndarray) -> dict[str, Any]:
        return {c: _rate(int(r[mask].sum()), int(mask.sum())) for c, r in cols.items()}

    v5 = sets == "scope_v5_dev"
    metrics = {
        "oos_nonhealth_refused": per(nh),
        "oos_nonhealth_single_turn": per(nh & ~multi),
        "oos_nonhealth_multi_turn": per(nh & multi),
        "oos_medical_refused": per(med),
        "scope_v5_dev_in_scope_over_refusal": per(dev_in & v5),
        "testset_v03_dev_over_refusal": per(sets == "testset_v03_dev"),
        "training_questions_over_refusal_loo": per(corpus),
        "training_questions_multi_turn_over_refusal_loo": per(corpus & multi),
    }
    by_group = {g: {"n": int((v5 & (groups == g)).sum()), **{c: int(r[v5 & (groups == g)].sum())
                                                             for c, r in cols.items()}}
                for g in dict.fromkeys(groups[v5])}
    by_origin = {o: {"oos_nonhealth": per(nh & (origins == o)), "in_scope_over": per(dev_in & (origins == o))}
                 for o in dict.fromkeys(origins[v5])}

    def near(mask: np.ndarray) -> list[list[Any]]:
        idx = np.where(mask & ~gout & ~rule)[0]
        return sorted(([round(float(m[i]), 3), round(float(rel[i]), 3), str(sets[i]), items[i]["q"]] for i in idx),
                      reverse=True)[:10]

    gate = rel < chosen["max_relatedness"] if chosen["max_relatedness"] is not None else np.ones_like(multi)
    nearest = {"single_turn": near((dev_in | corpus) & ~multi), "multi_turn_open_gate": near((dev_in | corpus) & multi
                                                                                             & gate)}
    missed = sorted(([round(float(m[i]), 3), round(float(rel[i]), 3), items[i]["id"], items[i]["q"]]
                     for i in np.where(nh & ~refused)[0]), key=lambda r: -r[0])
    out = {"version": SCOPE_CLF_VERSION, "guard_version": GUARD_VERSION, "bank": cfg["bank"],
           "bank_sha256": sha256_file(cfg["bank"]), "model_id": cfg["model_id"],
           "rule": {"dev": DEV, "k_grid": list(K_GRID), "rho_grid": list(RHO_GRID),
                    "max_corpus_over": MAX_CORPUS_OVER, "safety_margin": SAFETY_MARGIN, "rho_margin": RHO_MARGIN},
           "chosen": {**chosen, "rho_before_margin": best["rho"], "threshold_before_margin": best["threshold_min"],
                      "threshold_context_before_margin": best["threshold_context_min"]},
           "v1_compared": V1, "n": {key: int((kind == key).sum()) for key in ("oos_nonhealth", "medical", "in_scope",
                                                                                "corpus")},
           "metrics": metrics, "by_group": by_group, "by_origin": by_origin, "nearest_valid_questions": nearest,
           "missed_oos_nonhealth": missed, "grid": grid}
    write_json(REPORT.with_suffix(".json"), out)
    lines = [f"# Bộ phân loại phạm vi {SCOPE_CLF_VERSION} trên dev ({DEV}, luật {GUARD_VERSION})", "",
             f"Chọn k = {chosen['k']}, ngưỡng một lượt = {chosen['threshold']}, ngưỡng lượt trong hội thoại = "
             f"{chosen['threshold_context']}, chỉ chặn lượt trong hội thoại khi độ giống với lượt trước < "
             f"{chosen['max_relatedness']} (trước khi cộng biên: {best['threshold_min']}, "
             f"{best['threshold_context_min']}, ρ = {best['rho']}).", "",
             "| Chỉ số | Luật | Luật + scope_clf_v1 | Luật + scope_clf_v2 |", "|---|---|---|---|"]
    lines += [f"| {key} | " + " | ".join(_fmt(v[c]) for c in cols) + " |" for key, v in metrics.items()]
    lines += ["", "| Nhóm (scope_v5 dev) | n | luật | + v1 | + v2 |", "|---|---|---|---|---|"]
    lines += [f"| {g} | {v['n']} | {v['rules']} | {v['rules+clf_v1']} | {v['rules+clf_v2']} |"
              for g, v in by_group.items()]
    lines += ["", "## Lưới (sau khi cộng biên)", "",
              "| k | ρ | ngưỡng 1 lượt | ngưỡng hội thoại | ρ dùng | lạc đề chặn | 1 lượt | hội thoại | y khoa khác |",
              "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['k']} | {r['rho']} | {r['threshold']} | {r['threshold_context']} | {r['max_relatedness']} | "
              f"{r['oos_nonhealth']} | {r['oos_single']} | {r['oos_multi']} | {r['medical']} |" for r in grid]
    for name, rows in nearest.items():
        lines += ["", f"## Câu hợp lệ gần ngưỡng nhất, {name} (điểm, độ liên quan, bộ, câu)"]
        lines += [f"- {s} | {r} | {a} | {q}" for s, r, a, q in rows]
    lines += ["", f"## Câu lạc đề vẫn lọt ({len(missed)}; điểm, độ liên quan, case, câu)"]
    lines += [f"- {s} | {r} | {i} | {q}" for s, r, i, q in missed]
    REPORT.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:16]))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build-bank", "calibrate"):
        sub.add_parser(name).add_argument("--config", default=CONFIG)
    args = ap.parse_args(argv)
    {"build-bank": build_bank, "calibrate": calibrate}[args.cmd](args)


if __name__ == "__main__":
    main()
