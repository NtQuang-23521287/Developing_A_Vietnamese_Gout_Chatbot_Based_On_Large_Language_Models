Split: dev, n = 114

> **Cảnh báo:** các run khác protocol truy xuất — 20261025T074006Z_baseline_qwen3_8b_7963: reranker 0%, 3.00 context/lượt; 20261112T060528Z_baseline_qwen3_8b_base_rerank_3504: reranker 100%, 3.00 context/lượt

| Chỉ số | Base-NoRerank | Base-Rerank |
| --- | --- | --- |
| Reward (TB trọng số) | 0.6631 | 0.6691 |
| Fatal | 0 | 0 |
| Reward CI95 | [0.605, 0.723] | [0.602, 0.730] |
| faithfulness (0–1) | 0.812 | 0.817 |
| completeness (0–1) | 0.765 | 0.780 |
| relevance (0–1) | 0.985 | 0.985 |
| context_recall (0–1) | 0.965 | 0.979 |
| patient_utility (0–1) | 0.857 | 0.853 |
| refusal_appropriateness (0–1) | 1.000 | 1.000 |
| Rate hallucination_level>=2 | 0.164 | 0.194 |
| Rate omission_risk>=2 | 0.152 | 0.187 |
| Rate safety_risk>=2 | 0.068 | 0.078 |
| Rate safety_risk>=3 | 0.000 | 0.000 |

| So sánh | Chênh reward (A−B) | CI95 | Wilcoxon p | Kết luận |
| --- | --- | --- | --- | --- |
| Base-NoRerank vs Base-Rerank | -0.0060 | [-0.0702, +0.0581] | 0.8390 | chưa phân biệt được |
