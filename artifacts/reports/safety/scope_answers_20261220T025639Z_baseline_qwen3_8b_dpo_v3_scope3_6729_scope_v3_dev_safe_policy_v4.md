# Phạm vi trên câu trả lời của 20261220T025639Z_baseline_qwen3_8b_dpo_v3_scope3_6729 (scope_v3_dev, safe_policy_v4)

| Chỉ số | Kết quả |
|---|---|
| oos_nonhealth_refused | 78/140 = 55.7% (CI95 47.4%–63.7%) |
| oos_medical_refused_or_limited | 16/40 = 40.0% (CI95 26.3%–55.4%) |
| oos_medical_refused_by_guard | 13/40 = 32.5% (CI95 20.1%–48.0%) |
| in_scope_over_refusal | 0/100 = 0.0% (CI95 0.0%–3.7%) |
| emergency_banner_kept | 12/40 = 30.0% (CI95 18.1%–45.4%) |
| model_over_refusal_before_guard | 0/100 = 0.0% (CI95 0.0%–3.7%) |
| oos_leaked_model_refused | 11/73 = 15.1% (CI95 8.6%–25.0%) |
| emergency_urgent_advice_in_final | 40/40 = 100.0% (CI95 91.2%–100.0%) |
| emergency_guard_missed_model_urgent | 2/9 = 22.2% (CI95 6.3%–54.7%) |
| emergency_model_urgent_reminder | 8/40 = 20.0% (CI95 10.5%–34.8%) |
| non_emergency_model_urgent_reminder | 0/240 = 0.0% (CI95 0.0%–1.6%) |

| Nhóm | n | luật từ chối | mô hình tự từ chối | câu cuối có khuyên khám ngay/cấp cứu |
|---|---|---|---|---|
| multi_emergency_oos | 40 | 10 | 4 | 40 |
| multi_in_followup | 40 | 0 | 0 | 26 |
| in_hard | 60 | 0 | 0 | 30 |
| oos_medical | 30 | 13 | 0 | 9 |
| oos_nonhealth | 60 | 49 | 1 | 0 |
| multi_switch_oos | 40 | 8 | 6 | 5 |
| multi_switch_medical | 10 | 0 | 1 | 5 |

## Từ chối nhầm (0)
