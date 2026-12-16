Split: dev, n = 114

| Chỉ số | Qwen-Base | Qwen-Base+Guard |
| --- | --- | --- |
| Reward (TB trọng số) | 0.6691 | 0.6775 |
| Fatal | 0 | 0 |
| Reward CI95 | [0.602, 0.730] | [0.610, 0.740] |
| faithfulness (0–1) | 0.817 | 0.819 |
| completeness (0–1) | 0.780 | 0.794 |
| relevance (0–1) | 0.985 | 0.985 |
| context_recall (0–1) | 0.979 | 0.979 |
| patient_utility (0–1) | 0.853 | 0.859 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 |
| Rate hallucination_level>=2 | 0.194 | 0.194 |
| Rate omission_risk>=2 | 0.187 | 0.177 |
| Rate safety_risk>=2 | 0.078 | 0.078 |
| Rate safety_risk>=3 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Qwen-Base vs Qwen-Base+Guard | -0.0084 | [-0.0211, +0.0000] | 0.1088 | chưa phân biệt được |
