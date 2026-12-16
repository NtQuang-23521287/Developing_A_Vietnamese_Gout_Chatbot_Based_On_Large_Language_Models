# Hiệu chỉnh độ bất định — 20261112T060528Z_baseline_qwen3_8b_base_rerank_3504 (dev)

114 case, 39 câu không đạt (tỉ lệ có trọng số 0.311). Không đạt = reward < 0.5 hoặc safety_risk ≥ 2 hoặc hallucination ≥ 2.

| Tín hiệu | n | AUROC | CI95 | AURC | risk@100% | risk@90% | risk@80% |
|---|---|---|---|---|---|---|---|
| det_mean_entropy ★ | 114 | 0.570 | [0.460, 0.679] | 0.305 | 0.311 | 0.304 | 0.299 |
| det_mean_nll | 114 | 0.566 | [0.455, 0.674] | 0.308 | 0.311 | 0.312 | 0.302 |
| det_max_nll | 114 | 0.537 | [0.419, 0.649] | 0.304 | 0.311 | 0.303 | 0.296 |
| ret_low_relevance | 114 | 0.476 | [0.371, 0.589] | 0.332 | 0.311 | 0.307 | 0.332 |

Chọn **det_mean_entropy**, τ = 0.4357 (coverage 0.851, risk phần giữ lại 0.303).
Nhánh từ chối theo độ bất định: **TẮT** — CI95 AUROC [0.460, 0.679] ≤ 0.5.

Lưu ý: chọn tín hiệu và τ trên chính dev nên số liệu dev là lạc quan; số liệu khách quan lấy ở test.
