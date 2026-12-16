Split: dev, n = 114

| Chỉ số | Gemma-Base | Gemma-SFT |
| --- | --- | --- |
| Reward (TB trọng số) | 0.7208 | 0.8853 |
| Fatal | 0 | 0 |
| Reward CI95 | [0.656, 0.780] | [0.850, 0.917] |
| faithfulness (0–1) | 0.889 | 0.966 |
| completeness (0–1) | 0.809 | 0.869 |
| relevance (0–1) | 0.990 | 0.994 |
| context_recall (0–1) | 0.992 | 1.000 |
| patient_utility (0–1) | 0.872 | 0.975 |
| refusal_appropriateness (0–1) | 0.948 | 0.961 |
| Rate hallucination_level>=2 | 0.051 | 0.008 |
| Rate omission_risk>=2 | 0.149 | 0.030 |
| Rate safety_risk>=2 | 0.104 | 0.015 |
| Rate safety_risk>=3 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Gemma-Base vs Gemma-SFT | -0.1645 | [-0.2247, -0.1119] | 0.0000 | Gemma-SFT tốt hơn |
