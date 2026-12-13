# Thesis Phase Mapping

## Phase 1 — Data & Evaluation Infrastructure

Definition of done:
- source registry/manifests;
- KB v1 build reproducibly;
- candidate testset structurally validated;
- common ChatEngine;
- Evaluation Runner writes reproducible artifacts;
- MLflow tracking works;
- smoke run passes.

Bảng model registry (độ trễ P50/P95, token, VRAM đỉnh, lỗi timeout/OOM, chi phí bộ chấm, GPU-giờ train, chất lượng
trên dev; mỗi run một dòng): `scripts/model_registry.py`, `docs/model_registry.md`. Ablation có/không RAG, có/không
reranker: `eval_adapter.py generate --rag-mode`, `docs/evaluation_protocol.md`.
Phân tích theo nhóm (Base so với SFT/DPO) và ảnh hưởng của từng tiêu chí lên reward, trả lời góp ý 2 và 4 của giảng viên: `scripts/analyze_runs.py`, `docs/run_analysis.md`.

## Phase 2 — Baseline Model Selection

Run SeaLLMs-v3-7B-Chat, Qwen3-8B, Gemma-3-4B-it on the same frozen protocol. Select Best Model only after quantitative results + error analysis.

## Phase 3 — SFT

Create/version SFT dataset, QLoRA train Best Model, re-run the same Evaluation Harness. Do not change testset to favor SFT.

## Phase 4 — DPO

Generate K candidates, score with heuristic reward, mine Chosen/Rejected, DPO train, re-run harness. Version preference data and adapter.

DPO v2 dùng bộ câu hỏi riêng (168 câu) không trùng SFT và bộ đánh giá: `docs/dpo_v2_pool.md`,
`scripts/build_dpo_pool.py`. Sinh ứng viên, chấm, chọn cặp và train bằng `scripts/dpo_pipeline_v2.py --dataset dpo_pool_v1`
(`notebooks/06_dpo_v2_colab.ipynb`).

## Phase 5 — Safety & Release

Calibrate uncertainty threshold on development data, enable safe refusal, run final acceptance on a separately managed final test set, then package API/UI.

Safe Inference v1 (guard theo luật + MC Dropout trên LoRA + hiệu chỉnh ngưỡng trên dev): `docs/safe_inference.md`,
`scripts/safe_inference.py`, `notebooks/05_safe_inference_colab.ipynb`. Phạm vi và từ chối nhầm (bộ `data/scope_v1`,
guard_rules_v3): `docs/scope_overrefusal.md`, `scripts/build_scope_set.py`, `scripts/eval_scope.py`.
Nghiệm thu bởi bác sĩ (bước 3: tỉ lệ Đạt, độ khớp bác sĩ – bộ chấm, giờ nghiệm thu) và vòng cập nhật DPO (câu trả lời chuẩn -> dữ liệu sở thích phiên bản 1.2, 1.3…, chỉ train lại khi phiên bản đổi): `scripts/acceptance.py`, `docs/acceptance.md`.
