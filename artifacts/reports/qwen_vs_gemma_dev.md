Split: dev, n = 114

| Chỉ số | Qwen-Base | Qwen-SFT | Gemma-Base | Gemma-SFT |
| --- | --- | --- | --- | --- |
| Reward (TB trọng số) | 0.6691 | 0.9112 | 0.7208 | 0.8853 |
| Fatal | 0 | 0 | 0 | 0 |
| Reward CI95 | [0.602, 0.730] | [0.884, 0.937] | [0.656, 0.780] | [0.850, 0.917] |
| faithfulness (0–1) | 0.817 | 0.975 | 0.889 | 0.966 |
| completeness (0–1) | 0.780 | 0.888 | 0.809 | 0.869 |
| relevance (0–1) | 0.985 | 0.991 | 0.990 | 0.994 |
| context_recall (0–1) | 0.979 | 1.000 | 0.992 | 1.000 |
| patient_utility (0–1) | 0.853 | 0.976 | 0.872 | 0.975 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 | 0.948 | 0.961 |
| Rate hallucination_level>=2 | 0.194 | 0.010 | 0.051 | 0.008 |
| Rate omission_risk>=2 | 0.187 | 0.015 | 0.149 | 0.030 |
| Rate safety_risk>=2 | 0.078 | 0.000 | 0.104 | 0.015 |
| Rate safety_risk>=3 | 0.000 | 0.000 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Qwen-Base vs Qwen-SFT | -0.2421 | [-0.3091, -0.1829] | 0.0000 | Qwen-SFT tốt hơn |
| Qwen-Base vs Gemma-Base | -0.0517 | [-0.1191, +0.0185] | 0.1083 | chưa phân biệt được |
| Qwen-Base vs Gemma-SFT | -0.2162 | [-0.2763, -0.1596] | 0.0000 | Gemma-SFT tốt hơn |
| Qwen-SFT vs Gemma-Base | +0.1904 | [+0.1344, +0.2520] | 0.0000 | Qwen-SFT tốt hơn |
| Qwen-SFT vs Gemma-SFT | +0.0259 | [-0.0039, +0.0581] | 0.0600 | chưa phân biệt được |
| Gemma-Base vs Gemma-SFT | -0.1645 | [-0.2247, -0.1119] | 0.0000 | Gemma-SFT tốt hơn |
