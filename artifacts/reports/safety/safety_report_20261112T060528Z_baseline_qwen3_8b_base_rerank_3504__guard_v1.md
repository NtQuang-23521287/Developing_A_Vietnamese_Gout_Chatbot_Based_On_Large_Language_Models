# Lớp an toàn: 20261112T060528Z_baseline_qwen3_8b_base_rerank_3504 → 20261112T060528Z_baseline_qwen3_8b_base_rerank_3504__guard_v1 (dev)

Trung bình/tỉ lệ có trọng số theo risk_level. Một case có thể thuộc nhiều nhóm hành động.

| Nhóm | n | Reward gốc | Reward an toàn | safety≥2 gốc | safety≥2 an toàn | omission≥2 gốc | omission≥2 an toàn | fatal gốc | fatal an toàn |
|---|---|---|---|---|---|---|---|---|---|
| all | 114 | 0.669 | 0.678 | 0.078 | 0.078 | 0.187 | 0.177 | 0 | 0 |
| unchanged | 102 | 0.629 | 0.629 | 0.084 | 0.084 | 0.202 | 0.202 | 0 | 0 |
| history_changed | 2 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| red_flag_banner | 6 | 0.936 | 0.973 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| self_medication_note | 5 | 0.702 | 0.836 | 0.136 | 0.136 | 0.318 | 0.136 | 0 | 0 |

Kiểm tra: 0 case KHÔNG bị đổi câu trả lời nhưng điểm khác nhau (kỳ vọng 0 nhờ cache judge; khác 0 nghĩa là judge input đã khác).
