"""Ghi run đánh giá vào bảng model registry (chất lượng + chi phí), theo đề cương Giai đoạn 1.3.

  PYTHONPATH=src python scripts/model_registry.py artifacts/runs/<run> [<run> ...]      # thêm / cập nhật
  PYTHONPATH=src python scripts/model_registry.py --scan artifacts/runs                 # mọi run có ở máy này
  PYTHONPATH=src python scripts/model_registry.py                                        # chỉ in lại bảng

Mặc định chỉ tính trên dev (mọi quyết định chọn mô hình dựa trên dev). Split test hoặc all cần --final-test.
Kết quả: artifacts/reports/model_registry.jsonl (mỗi dòng một run trên một split) và model_registry.md.
Xem docs/model_registry.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from gout_llmops.core.io import read_jsonl, write_jsonl
from gout_llmops.evaluation.run_registry import VRAM_LIMIT_GB, build_entry, to_markdown, upsert

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "artifacts/reports/model_registry.jsonl"   # artifacts/reports được notebook đồng bộ lên Drive


def find_runs(base: Path) -> list[Path]:
    return sorted(p.parent for p in base.rglob("predictions.jsonl") if "safety" not in p.parent.parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", help="thư mục run (có predictions.jsonl)")
    ap.add_argument("--scan", help="tìm mọi run bên dưới thư mục này")
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    ap.add_argument("--final-test", action="store_true", help="cho phép split test/all (chỉ ở lần đánh giá cuối)")
    ap.add_argument("--vram-limit-gb", type=float, default=VRAM_LIMIT_GB)
    ap.add_argument("--registry", default=str(REGISTRY))
    args = ap.parse_args()
    if args.split != "dev" and not args.final_test:
        ap.error(f"split {args.split} có case test: chỉ xem một lần cho cấu hình đã chốt. Thêm --final-test nếu "
                 "đúng là lần đánh giá cuối.")

    reg = Path(args.registry)
    rows = read_jsonl(reg) if reg.is_file() else []
    explicit = {Path(r).resolve() for r in args.runs}
    runs = [Path(r) for r in args.runs] + (find_runs(Path(args.scan)) if args.scan else [])
    for run in runs:
        run = run.resolve()
        entry = build_entry(run, split=args.split, root=ROOT, vram_limit_gb=args.vram_limit_gb)
        if entry["serving"]["n_turns"] == 0 and run not in explicit:   # vd run trên testset v02: không có dev v03
            print(f"bỏ qua {run.name}: {'; '.join(entry['warnings'])}")
            continue
        if run.is_relative_to(ROOT):   # khóa của dòng không phụ thuộc máy / thư mục đang đứng
            entry["run_dir"] = str(run.relative_to(ROOT))
        rows = upsert(rows, entry)
        q = entry["quality"] or {}
        print(f"{entry['run_id']} [{entry['kind']}, {args.split}] reward={q.get('reward_weighted_mean')} "
              f"P95={entry['serving']['latency_p95_s']} VRAM={entry['serving']['peak_vram_mb']}"
              + (f" | CẢNH BÁO: {'; '.join(entry['warnings'])}" if entry["warnings"] else ""))
    if runs:
        reg.parent.mkdir(parents=True, exist_ok=True)
        write_jsonl(reg, rows)
    md = to_markdown(rows)
    reg.with_suffix(".md").write_text("# Model registry\n\n" + md, encoding="utf-8")
    print(md)
    print(f"-> {reg} | {reg.with_suffix('.md')}")


if __name__ == "__main__":
    main()
