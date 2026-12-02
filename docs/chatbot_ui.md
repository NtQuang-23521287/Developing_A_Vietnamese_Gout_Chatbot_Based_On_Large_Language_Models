# Chatbot có giao diện (Giai đoạn 5)

Giao diện Streamlit gọi API FastAPI; API dựng chatbot từ đúng các thành phần đã đánh giá:

```text
Trình duyệt ── Streamlit (src/gout_llmops/serving/streamlit_app.py, cổng 8501)
                   │  POST /api/chat {question, history}
                   ▼
               FastAPI (src/gout_llmops/serving/api.py, cổng 8000)
                   │
               ChatService (src/gout_llmops/serving/service.py)
                   │
               SafeChatEngine: guard ─► RAG (MiniLM + FAISS lấy 12, reranker giữ 3) ─► Qwen3-8B + adapter ─► policy
```

## Cùng giao thức với đánh giá

`configs/serving/serve_v1.yaml` trỏ tới đúng cấu hình đã dùng khi chấm dev, nên câu trả lời trên giao diện giống câu
trả lời đã chấm với cùng mô hình:

| Thành phần | Lấy từ |
|---|---|
| System prompt, RAG, số cặp lịch sử (2), giới hạn input (4096 token), max_new_tokens (512) | `configs/evaluation/baseline_v03_381.yaml` (cùng `PROTOCOL` của `scripts/eval_adapter.py`) |
| Mô hình, lượng tử hoá 4-bit, sinh greedy | `configs/models/qwen3_8b.yaml` |
| Adapter | `adapter_path` (mặc định SFT v3.1), ghi đè bằng `GOUT_ADAPTER` |
| Guard + policy | `configs/safety/safe_inference_v1.yaml` — giống `scripts/safe_inference.py apply` |

Từ chối theo độ bất định đang tắt (chưa tín hiệu nào đủ tin cậy, mục 6.3 báo cáo). Lịch sử gửi lên mỗi lượt là
câu trả lời **cuối** người dùng đã thấy; guard xét mọi lượt người dùng trong đó (dấu hiệu nguy hiểm ở lượt trước
vẫn còn hiệu lực).

## Chạy

| Ở đâu | Lệnh |
|---|---|
| Colab GPU (mô hình thật, link công khai) | `notebooks/05_chatbot_ui_colab.ipynb` |
| Máy có GPU | `pip install -e ".[serve]"` rồi `python scripts/run_chatbot.py [--adapter <dir>] [--tunnel]` |
| Máy không GPU (chỉ thử giao diện) | `python scripts/run_chatbot.py --mock` |

Chế độ thử (`--mock`, `GOUT_MOCK=1`) không nạp mô hình: truy xuất bằng đếm từ khoá trên 86 chunk, câu trả lời chỉ
trích đoạn tài liệu đầu tiên, guard và policy chạy thật. Chỉ dùng để làm và kiểm thử giao diện, **không** dùng để
đánh giá.

Link công khai đi qua Cloudflare Quick Tunnel (không cần tài khoản), dạng `https://<ngẫu nhiên>.trycloudflare.com`,
chỉ sống khi tiến trình còn chạy. Log ở `logs/chatbot_{api,ui,tunnel}.log`.

## API

| Endpoint | Việc |
|---|---|
| `GET /health` | `status`: `loading` / `ready` / `error`; khi ready kèm mô hình, adapter, cách truy xuất, phiên bản guard và policy |
| `POST /api/chat` | vào `{question, history}`; ra `answer` (câu cuối), `answer_raw` (trước lớp an toàn), `safety` (hành động, cờ, luật, mức độ), `sources`, `latency_seconds` |
| `POST /api/feedback` | nghiệm thu: `verdict` = `dat` / `chua_dat`; chưa đạt thì cần `corrected_answer` hoặc `note` |

Mô hình được nạp ở luồng nền; trong lúc nạp `/api/chat` trả 503. Mô hình sinh tuần tự (một câu hỏi một lúc), nên
nhiều người dùng cùng lúc sẽ phải chờ nhau.

## Giao diện

- Cảnh báo nổi bật trên câu trả lời: đỏ khi có dấu hiệu cần cấp cứu, vàng khi cần đi khám sớm hoặc có phản ứng thuốc.
- "Nguồn tài liệu đã dùng": 3 đoạn KB đã đưa vào prompt.
- Công tắc "Hiện chi tiết lớp an toàn": lớp an toàn đã làm gì, luật nào khớp, câu trả lời gốc của mô hình.
- Công tắc "Chế độ nghiệm thu (bác sĩ)": đánh giá Đạt / Chưa đạt, sửa câu trả lời, ghi chú — theo đề cương,
  Giai đoạn 5 bước 3.

## Dữ liệu nghiệm thu

Mỗi đánh giá là một dòng trong `artifacts/feedback/feedback.jsonl` (không đưa lên git; notebook 05 chép lên Drive):
câu hỏi, lịch sử, câu trả lời cuối và câu trả lời gốc, kết luận, câu trả lời sửa lại, ghi chú, người nghiệm thu,
hành động của lớp an toàn, chunk đã dùng, và cấu hình đang chạy (mô hình, adapter, phiên bản guard và policy).
Câu "Chưa đạt" kèm câu trả lời sửa lại dùng được làm cặp chosen/rejected cho vòng DPO tiếp theo, và để đo mức đồng
thuận giữa bác sĩ và Judge v2.
