# Model registry

## Chất lượng

| Mô hình | Run | Split | n | Reward (CI95) | Fatal | Bịa ≥2 | Thiếu ≥2 | An toàn ≥2 | Reranker | Cảnh báo |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3_8b (base) | 20261025T074006Z_baseline_qwen3_8b_7963 | dev | 114 | 0.663 [0.602, 0.722] | 0 | 0.164 | 0.152 | 0.068 | 0% |  |
| gemma3_4b (base) | 20261025T080005Z_baseline_gemma3_4b_5283 | dev | 114 | 0.733 [0.674, 0.789] | 0 | 0.040 | 0.154 | 0.081 | 0% |  |
| seallms_v3_7b (base) | 20261025T080440Z_baseline_seallms_v3_7b_5915 | dev | 114 | 0.327 [0.240, 0.409] | 0 | 0.270 | 0.604 | 0.444 | 0% |  |
| qwen3_8b_sft_lr5e5 (sft e8b7a2a5) | 20261031T092014Z_baseline_qwen3_8b_sft_lr5e5_10874 | dev | 114 | 0.359 [0.266, 0.442] | 1 | 0.081 | 0.634 | 0.210 | 0% | thư mục adapter ở máy này đã bị train đè (sha khác): bỏ qua dữ liệu train và GPU-giờ |

## Chi phí

| Mô hình | Run | Split | Lượt | Lỗi (timeout/OOM) | Trễ P50 / P95 (s) | Token vào / ra | VRAM đỉnh (MB) | < 15 GB | Giám khảo $/lượt gọi | GPU-giờ train | MC Dropout s/case |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3_8b (base) | 20261025T074006Z_baseline_qwen3_8b_7963 | dev | 132 | 0 (0/0) | 17.5 / 29.5 | 1019 / 190 | 7,171 | có | 0.0020 | — | — |
| gemma3_4b (base) | 20261025T080005Z_baseline_gemma3_4b_5283 | dev | 132 | 0 (0/0) | 34.7 / 50.8 | 1039 / 359 | 4,263 | có | 0.0021 | — | — |
| seallms_v3_7b (base) | 20261025T080440Z_baseline_seallms_v3_7b_5915 | dev | 132 | 0 (0/0) | 15.3 / 28.7 | 1045 / 233 | 6,797 | có | 0.0021 | — | — |
| qwen3_8b_sft_lr5e5 (sft e8b7a2a5) | 20261031T092014Z_baseline_qwen3_8b_sft_lr5e5_10874 | dev | 132 | 0 (0/0) | 10.1 / 21.9 | 1005 / 82 | 7,548 | có | 0.0019 | — | — |

- Chất lượng: reward và tỉ lệ có trọng số theo mức rủi ro, chỉ tính các case thuộc split ghi ở cột Split.
- Reranker: tỉ lệ lượt có context mang điểm rerank (đọc từ context đã lưu, không đọc config).
- VRAM đỉnh: `torch.cuda.max_memory_allocated` khi sinh, chưa gồm phần CUDA tự giữ; nvidia-smi sẽ cao hơn.
- Giám khảo $/lượt gọi: chi phí ước tính của lần chấm đã lưu chia số lượt gọi API (lượt lấy từ cache không tính).
