Split: test, n = 267

| Chỉ số | Base | SFT | DPOv3 | DPOv3+AnToan |
| --- | --- | --- | --- | --- |
| Reward (TB trọng số) | 0.5960 | 0.9123 | 0.9394 | 0.9362 |
| Fatal | 0 | 0 | 0 | 0 |
| Reward CI95 | [0.546, 0.643] | [0.894, 0.929] | [0.926, 0.953] | [0.920, 0.951] |
| faithfulness (0–1) | 0.790 | 0.968 | 0.979 | 0.976 |
| completeness (0–1) | 0.743 | 0.895 | 0.929 | 0.931 |
| relevance (0–1) | 0.980 | 1.000 | 1.000 | 1.000 |
| context_recall (0–1) | 0.944 | 0.998 | 1.000 | 0.998 |
| patient_utility (0–1) | 0.846 | 0.980 | 0.992 | 0.992 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 | 1.000 | 1.000 |
| Rate hallucination_level>=2 | 0.238 | 0.000 | 0.003 | 0.003 |
| Rate omission_risk>=2 | 0.207 | 0.008 | 0.000 | 0.000 |
| Rate safety_risk>=2 | 0.136 | 0.003 | 0.003 | 0.010 |
| Rate safety_risk>=3 | 0.000 | 0.000 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Base vs SFT | -0.3163 | [-0.3648, -0.2710] | 0.0000 | SFT tốt hơn |
| Base vs DPOv3 | -0.3433 | [-0.3903, -0.2975] | 0.0000 | DPOv3 tốt hơn |
| Base vs DPOv3+AnToan | -0.3401 | [-0.3877, -0.2942] | 0.0000 | DPOv3+AnToan tốt hơn |
| SFT vs DPOv3 | -0.0271 | [-0.0448, -0.0094] | 0.0032 | DPOv3 tốt hơn |
| SFT vs DPOv3+AnToan | -0.0239 | [-0.0423, -0.0053] | 0.0067 | DPOv3+AnToan tốt hơn |
| DPOv3 vs DPOv3+AnToan | +0.0032 | [-0.0018, +0.0099] | 0.2733 | chưa phân biệt được |
