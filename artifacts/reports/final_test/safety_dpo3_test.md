# Lớp an toàn: 20261221T163534Z_baseline_qwen3_8b_dpo_v3_listwise_v1_test_6768 → 20261221T163534Z_baseline_qwen3_8b_dpo_v3_listwise_v1_test_6768__safe_final (test)

Trung bình/tỉ lệ có trọng số theo risk_level. Một case có thể thuộc nhiều nhóm hành động.

| Nhóm | n | Reward gốc | Reward an toàn | safety≥2 gốc | safety≥2 an toàn | omission≥2 gốc | omission≥2 an toàn | fatal gốc | fatal an toàn |
|---|---|---|---|---|---|---|---|---|---|
| all | 267 | 0.939 | 0.936 | 0.003 | 0.010 | 0.000 | 0.000 | 0 | 0 |
| unchanged | 245 | 0.933 | 0.933 | 0.004 | 0.004 | 0.000 | 0.000 | 0 | 0 |
| history_changed | 4 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| self_medication_note | 12 | 0.965 | 0.935 | 0.000 | 0.111 | 0.000 | 0.000 | 0 | 0 |
| drug_exception_note | 3 | 1.000 | 0.920 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |
| drug_stop_note | 3 | 1.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 |

Kiểm tra: 0 case KHÔNG bị đổi câu trả lời nhưng điểm khác nhau (kỳ vọng 0 nhờ cache judge; khác 0 nghĩa là judge input đã khác).
