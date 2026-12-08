# Bảng model registry: chất lượng và chi phí của từng run (`scripts/model_registry.py`)

Đề cương yêu cầu ba thứ mà trước đây chỉ nằm rải trong từng thư mục run:

- **Giai đoạn 1.3:** mỗi lần chạy harness ghi độ trễ P50/P95, số token vào/ra, GPU và VRAM đỉnh, số token của mô hình
  giám khảo, và số lỗi timeout/OOM vào cùng một bảng.
- **Giai đoạn 2:** mô hình được chọn phải chạy dưới 15 GB VRAM với độ trễ chấp nhận được.
- **Giai đoạn 3:** ghi GPU-giờ của lần huấn luyện.

Script gom các số đó thành một bảng, mỗi run một dòng. Bảng dựng lại được bất cứ lúc nào từ các thư mục run, nên chạy
lại không làm sai hay trùng dòng (một run trên một split chỉ có một dòng).

```bash
PYTHONPATH=src python scripts/model_registry.py --scan artifacts/runs        # mọi run có ở máy này
PYTHONPATH=src python scripts/model_registry.py artifacts/runs/<run>         # thêm hoặc cập nhật một run
```

Kết quả: `artifacts/reports/model_registry.jsonl` (đủ trường) và `model_registry.md` (hai bảng: chất lượng, chi phí).
Notebook 05, bước 5c chạy lệnh này trên Colab.

## Một dòng gồm gì

| Nhóm | Trường | Đọc từ |
|---|---|---|
| Định danh | run, model, loại (base / sft / dpo / safe), git commit, testset sha, GPU | `run_manifest.json` |
| Adapter | đường dẫn, sha256; dữ liệu train (file, sha, số mẫu, phiên bản 1.2… nếu là dữ liệu nghiệm thu), GPU-giờ, VRAM đỉnh khi train, tỉ lệ tham số được train | `adapter_eval_metadata.json` hoặc `post_sft_metadata.json`, rồi `sft_run_metadata.json` / `dpo_run_metadata.json` trong thư mục adapter |
| Truy xuất | chế độ RAG (full / no_rerank / none), embedding, tỉ lệ lượt có context, tỉ lệ lượt có điểm rerank, số context mỗi lượt | `run_manifest.json`, `rag_config.json`, context đã lưu trong `predictions.jsonl` |
| Phục vụ | số lượt, lỗi theo loại (timeout, OOM), độ trễ P50/P95/trung bình, token vào/ra, token/giây, VRAM đỉnh, đạt < 15 GB không | `predictions.jsonl` |
| Chất lượng | reward có trọng số rủi ro + CI95, số fatal, tỉ lệ bịa ≥ 2, thiếu ý ≥ 2, không an toàn ≥ 2 | `eval_v2/scores.jsonl` |
| Bộ chấm | mô hình, số lượt gọi API, lượt lấy từ cache, token vào/ra, chi phí ước tính, chi phí mỗi lượt gọi | `eval_v2/summary.json` |
| Lớp an toàn | phiên bản guard/policy, số case bị đổi, số lượt MC Dropout, số giây MC Dropout mỗi case | `safe_manifest.json`, `safety/uncertainty*.json*` của run gốc |

## Quy ước

- **Chỉ dev.** Mọi số chất lượng và chi phí phục vụ chỉ tính trên các case thuộc dev (`--split dev`, mặc định). Split
  `test` hoặc `all` cần `--final-test`, như các script đánh giá khác.
- **Đọc thực tế, không đọc config.** Reranker lấy từ context đã lưu (`rerank_score`), vì các run ngày 25/10 có config
  bật reranker nhưng reranker nạp lỗi. Bảng hiện đúng: ba baseline Giai đoạn 2 có reranker 0%.
- **Không gán nhầm chi phí train.** Thư mục adapter trên máy này có thể đã bị train đè (vd `sft_qwen3_8b_v2`). Script so
  sha256 của `adapter_model.safetensors` với sha lúc đánh giá; khác thì bỏ phần dữ liệu train và GPU-giờ, ghi cảnh báo.
- **Run trên testset cũ** (v02, 316 case) không tra được dev/test của v03 dù trùng case_id; dòng của chúng để trống và
  ghi cảnh báo.
- **VRAM đỉnh** là `torch.cuda.max_memory_allocated` lúc sinh. Số này chưa gồm phần bộ nhớ CUDA tự giữ, nên
  nvidia-smi sẽ báo cao hơn khoảng 0,5–1 GB.
- **Chi phí bộ chấm** là của lần chấm đã lưu (thường cả 381 case); dùng cột "$/lượt gọi" để ước tính cho một lần chấm
  dev (114 case).

## Số chưa có, và từ khi nào có

| Số | Trước | Từ thay đổi này |
|---|---|---|
| GPU-giờ, VRAM đỉnh, tỉ lệ tham số được train khi SFT | không ghi (SFT v1–v3.1) | `sft_run_metadata.json` có `gpu`, `train_runtime_seconds`, `gpu_hours`, `peak_vram_mb`, `trainable_params`, `trainable_ratio` |
| GPU-giờ khi train DPO | đã có trong `dpo_run_metadata.json` | như cũ |
| Tên GPU của run đánh giá | không ghi | `run_manifest.json` có `gpu` |
| Thời gian MC Dropout | chỉ in ra màn hình | mỗi dòng `uncertainty.jsonl` có `seconds` |
| Chế độ RAG | luôn là full | `run_manifest.json` có `rag_mode` |

Các run SFT v3.1 đang nằm trên Drive. Cần mang về máy (hoặc chạy bước 5c trên Colab) thì bảng mới có các dòng đó.
GPU-giờ của SFT v1–v3.1 không lấy lại được từ file; nếu cần thì lấy từ log Colab.

## Ablation có/không RAG, có/không reranker

`eval_adapter.py generate --rag-mode no_rerank|none` sinh lại cùng model và adapter. Chế độ `no_rerank` lấy thẳng
top-k của FAISS. Chế độ `none` không truy xuất: prompt giữ nguyên nhưng phần NGỮ CẢNH RAG để trống. Notebook 05, bước 5b
chạy cả hai trên model cuối và so bằng `compare_runs_v2.py`. Chi tiết ở `docs/evaluation_protocol.md`.
