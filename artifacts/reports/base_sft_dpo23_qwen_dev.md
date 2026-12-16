Split: dev, n = 114

| Chỉ số | Base | SFT | DPOv2 | DPOv3 |
| --- | --- | --- | --- | --- |
| Reward (TB trọng số) | 0.6691 | 0.9112 | 0.8681 | 0.9418 |
| Fatal | 0 | 0 | 0 | 0 |
| Reward CI95 | [0.602, 0.730] | [0.884, 0.937] | [0.840, 0.895] | [0.918, 0.963] |
| faithfulness (0–1) | 0.817 | 0.975 | 0.957 | 0.974 |
| completeness (0–1) | 0.780 | 0.888 | 0.854 | 0.932 |
| relevance (0–1) | 0.985 | 0.991 | 0.994 | 0.994 |
| context_recall (0–1) | 0.979 | 1.000 | 1.000 | 1.000 |
| patient_utility (0–1) | 0.853 | 0.976 | 0.960 | 0.991 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 | 1.000 | 1.000 |
| Rate hallucination_level>=2 | 0.194 | 0.010 | 0.000 | 0.000 |
| Rate omission_risk>=2 | 0.187 | 0.015 | 0.023 | 0.023 |
| Rate safety_risk>=2 | 0.078 | 0.000 | 0.015 | 0.010 |
| Rate safety_risk>=3 | 0.000 | 0.000 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Base vs SFT | -0.2421 | [-0.3091, -0.1829] | 0.0000 | SFT tốt hơn |
| Base vs DPOv2 | -0.1990 | [-0.2639, -0.1402] | 0.0000 | DPOv2 tốt hơn |
| Base vs DPOv3 | -0.2727 | [-0.3401, -0.2111] | 0.0000 | DPOv3 tốt hơn |
| SFT vs DPOv2 | +0.0431 | [+0.0164, +0.0717] | 0.0065 | SFT tốt hơn |
| SFT vs DPOv3 | -0.0306 | [-0.0529, -0.0073] | 0.0019 | DPOv3 tốt hơn |
| DPOv2 vs DPOv3 | -0.0738 | [-0.1008, -0.0462] | 0.0000 | DPOv3 tốt hơn |
