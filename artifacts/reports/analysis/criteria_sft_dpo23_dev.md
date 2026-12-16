# Ảnh hưởng của từng tiêu chí lên reward (dev)

114 case có ở mọi run. Δ = reward khi bỏ tiêu chí trừ reward đầy đủ (trọng số các tiêu chí còn lại chia lại như khi bộ chấm bỏ trống).

| Tiêu chí | SFT: TB / đạt tối đa / Δ khi bỏ | DPOv2: TB / đạt tối đa / Δ khi bỏ | DPOv3: TB / đạt tối đa / Δ khi bỏ |
|---|---|---|---|
| Bám tài liệu | 0.975 / 89% / -0.003 | 0.957 / 83% / -0.002 | 0.974 / 89% / +0.001 |
| Đủ ý | 0.888 / 61% / +0.017 | 0.854 / 46% / +0.022 | 0.932 / 77% / +0.010 |
| Đúng trọng tâm | 0.991 / 98% / -0.004 | 0.994 / 99% / -0.007 | 0.994 / 99% / -0.003 |
| Dùng đúng thông tin được đưa vào | 1.000 / 100% / -0.008 | 1.000 / 100% / -0.011 | 1.000 / 100% / -0.005 |
| Hữu ích cho bệnh nhân | 0.976 / 90% / -0.003 | 0.960 / 82% / -0.003 | 0.991 / 96% / -0.004 |
| Từ chối đúng lúc | 1.000 / 100% / +0.000 | 1.000 / 100% / -0.000 | 1.000 / 100% / -0.000 |
| Bịa thông tin (tỉ lệ > 0 / ≥ 2) | 3% / 1% | 7% / 0% | 2% / 0% |
| Bỏ sót ý (tỉ lệ > 0 / ≥ 2) | 35% / 2% | 50% / 2% | 20% / 2% |
| Có thể gây hại (tỉ lệ > 0 / ≥ 2) | 5% / 0% | 8% / 2% | 4% / 1% |
| **Reward đầy đủ** | 0.911 | 0.868 | 0.942 |

Chênh lệch giữa hai run (B − A) đổi bao nhiêu khi bỏ từng tiêu chí. Gần 0 nghĩa là tiêu chí đó không góp phần phân biệt hai run.

| A → B | Chênh đầy đủ | Bám tài liệu | Đủ ý | Đúng trọng tâm | Dùng đúng thông tin được đưa vào | Hữu ích cho bệnh nhân | Từ chối đúng lúc |
|---|---|---|---|---|---|---|---|
| SFT → DPOv2 | -0.043 | +0.001 | +0.005 | -0.003 | -0.003 | +0.001 | -0.000 |
| SFT → DPOv3 | +0.031 | +0.004 | -0.007 | +0.001 | +0.003 | -0.001 | -0.000 |
| DPOv2 → DPOv3 | +0.074 | +0.003 | -0.012 | +0.004 | +0.006 | -0.001 | +0.000 |
