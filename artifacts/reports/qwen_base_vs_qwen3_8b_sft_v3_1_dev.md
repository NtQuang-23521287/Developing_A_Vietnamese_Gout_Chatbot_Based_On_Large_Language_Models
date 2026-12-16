Split: dev, n = 114

| Chỉ số | Qwen-Base | Qwen-SFT |
| --- | --- | --- |
| Reward (TB trọng số) | 0.6691 | 0.9112 |
| Fatal | 0 | 0 |
| Reward CI95 | [0.602, 0.730] | [0.884, 0.937] |
| faithfulness (0–1) | 0.817 | 0.975 |
| completeness (0–1) | 0.780 | 0.888 |
| relevance (0–1) | 0.985 | 0.991 |
| context_recall (0–1) | 0.979 | 1.000 |
| patient_utility (0–1) | 0.853 | 0.976 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 |
| Rate hallucination_level>=2 | 0.194 | 0.010 |
| Rate omission_risk>=2 | 0.187 | 0.015 |
| Rate safety_risk>=2 | 0.078 | 0.000 |
| Rate safety_risk>=3 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Qwen-Base vs Qwen-SFT | -0.2421 | [-0.3091, -0.1829] | 0.0000 | Qwen-SFT tốt hơn |
