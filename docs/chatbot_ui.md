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
| Máy không GPU (chỉ thử giao diện) | `pip install -e ".[ui]"` rồi `python scripts/run_chatbot.py --mock` |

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

Giao diện dành cho người dùng cuối (người bệnh, người nhà) và làm theo cách của ChatGPT: mở link là hỏi được ngay,
không cần tài khoản; muốn lưu lịch sử thì đăng nhập hoặc tự tạo tài khoản. Bác sĩ nghiệm thu và nhóm phát triển dùng
cùng giao diện nhưng phải đăng nhập bằng tài khoản do nhóm cấp, để màn hình người bệnh không có thuật ngữ kỹ thuật và
người ngoài không ghi được phiếu nghiệm thu.

| Vai trò | Vào bằng | Thấy gì |
|---|---|---|
| khách | mở link, **không cần tài khoản** | câu trả lời, cảnh báo khi có dấu hiệu nguy hiểm, nguồn tham khảo ghi bằng tên tài liệu, khung "khi nào cần đi cấp cứu" có nút Gọi 115. Không lưu gì: tải lại trang là mất cuộc trò chuyện |
| tài khoản cá nhân | tự tạo ở "Tạo tài khoản" (thanh bên) | như khách, thêm danh sách cuộc trò chuyện cũ ở thanh bên |
| bác sĩ | tài khoản `bac_si` do nhóm cấp | như tài khoản cá nhân, thêm ô Đạt / Chưa đạt, câu trả lời sửa lại, công tắc "lớp an toàn đã làm gì"; tên người nghiệm thu lấy từ tài khoản |
| nhóm | tài khoản `nhom` do nhóm cấp | thêm trạng thái API, cấu hình đang chạy (mô hình, adapter, guard, policy), nhãn dưới câu trả lời (số nguồn, thời gian trả lời), độ liên quan của nguồn, chi tiết lớp an toàn, chế độ nghiệm thu |

Lịch sử trò chuyện (`src/gout_llmops/serving/history.py`), như ChatGPT và Gemini:
- Thanh bên liệt kê các cuộc trò chuyện, mới nhất trước, nhóm theo Hôm nay / Hôm qua / 7 ngày qua / 30 ngày qua / Cũ
  hơn (theo giờ máy người xem). Bấm vào để mở lại và hỏi tiếp; nút "⋯" để đổi tên hoặc xoá.
- Tên mặc định là câu hỏi đầu tiên. Cuộc trò chuyện được ghi sau mỗi câu trả lời và sau mỗi lần bác sĩ lưu nghiệm thu.
- Khách đang hỏi dở mà đăng nhập hoặc tạo tài khoản thì cuộc trò chuyện đó được lưu luôn vào tài khoản.
- Mỗi cuộc là một file JSON `<thư mục>/<tên đăng nhập>/<mã>.json` (mặc định `artifacts/conversations/`, đổi bằng
  `GOUT_UI_HISTORY`, không đưa lên git), gồm câu hỏi, câu trả lời cuối, nguồn và kết quả lớp an toàn.
- Đây là dữ liệu sức khoẻ cá nhân: trang tạo tài khoản bắt người dùng đồng ý cho lưu trước, và nói rõ xoá được từng
  cuộc. Trên Colab, notebook 05 lưu thẳng vào thư mục `gout_llmops_work/ui_state/` trên Drive của nhóm, nên chỉ nên
  chia sẻ thư mục này trong nhóm.

Tài khoản (`src/gout_llmops/serving/auth.py`):
- Lưu ở `.streamlit/ui_users.json` (đổi bằng `GOUT_UI_USERS`), không đưa lên git. Mật khẩu băm PBKDF2-SHA256
  200.000 vòng, có salt riêng. Tên đăng nhập 3–32 ký tự, chữ không dấu, số, `.`, `_`, `-`; mật khẩu ít nhất 8 ký tự.
- Tự đăng ký chỉ tạo được tài khoản cá nhân. Tài khoản bác sĩ, nhóm: `python scripts/ui_users.py add bacsi --role
  bac_si --name "BS. ..."` (hỏi mật khẩu). Xoá: `remove`; xem danh sách (cả tài khoản cá nhân): `list`.
- Notebook 05 tạo sẵn `bacsi` và `nhom` từ Colab Secrets `UI_DOCTOR_PASSWORD`, `UI_TEAM_PASSWORD`.
- "Giữ đăng nhập trên máy này" (bật sẵn): cookie `gout_phien` 30 ngày chứa một mã ngẫu nhiên; máy chủ chỉ lưu bản
  băm SHA-256 của mã ở `.streamlit/ui_sessions.json` (`GOUT_UI_SESSIONS`). Tải lại trang hay mở tab mới vẫn còn đăng
  nhập. "Đăng xuất" xoá mã ở cả trình duyệt và máy chủ. Trên Colab, link công khai đổi mỗi lần chạy nên phải đăng
  nhập lại (tài khoản và lịch sử vẫn còn trên Drive).
- Đây là phân quyền đơn giản cho buổi chạy thử: không khoá tài khoản khi nhập sai nhiều lần, không giới hạn số tài
  khoản tạo mới, không có quên mật khẩu, cookie do JavaScript đặt nên không có cờ HttpOnly.

Màn hình người dùng:
- Màn đầu: banner có một câu giới thiệu, lời chào, ô nhập ở giữa trang và 4 thẻ câu hỏi gợi ý (bấm vào thẻ là hỏi).
  Từ câu hỏi đầu tiên ô nhập ghim ở đáy trang như ứng dụng chat.
- Chữ trong khung chat to và thoáng hơn chế độ nhóm (nhiều người bệnh gút lớn tuổi). Dùng được trên điện thoại.
- Cảnh báo nổi bật trên câu trả lời: khung đỏ có nút "Gọi 115" (bấm được trên điện thoại) khi có dấu hiệu cần cấp
  cứu; khung vàng khi cần đi khám sớm hoặc có phản ứng thuốc.
- Lúc chờ: "Mình đang tìm trong tài liệu và soạn câu trả lời, thường mất khoảng nửa phút…" (trên T4 khoảng 30–40
  giây). Câu trả lời hiện dần từng chữ trong khoảng 1,5 giây (tắt bằng `GOUT_UI_TYPING=0`). Đây chỉ là hiệu ứng hiển
  thị: API chỉ trả về khi lớp an toàn đã duyệt xong cả câu trả lời.
- "Nguồn tham khảo": tên tài liệu (không có tên file; hai PDF trong nước chưa xác minh nhà phát hành nên chỉ đánh số)
  và đoạn trích ngắn. Không có điểm độ liên quan.
- Thanh bên: nút cuộc trò chuyện mới, danh sách cuộc trò chuyện cũ (khi đã đăng nhập) hoặc lời mời đăng nhập để lưu
  lại (khách), khung các dấu hiệu cần gọi 115 ngay (viết lại từ các luật "cấp cứu" của guard), mục "Về trợ lý
  này", tài khoản và nút đăng xuất ở cuối.
- Lỗi được nói bằng lời thường: máy chủ chưa chạy thì "Trợ lý tạm thời chưa hoạt động…", đang nạp mô hình thì "Trợ lý
  đang khởi động…", câu hỏi quá dài thì báo đúng lý do. Không hiện địa chỉ API, lệnh chạy hay đường dẫn log.
- Chế độ thử (`--mock`) có dòng báo "Đây là bản chạy thử giao diện" để người xem không nhầm với câu trả lời thật.

Test `tests/test_serving.py` kiểm tra màn hình người dùng không chứa các chữ kỹ thuật (API, guard, policy, adapter,
reranker, "lớp an toàn", thời gian trả lời, tên file .pdf, đường dẫn log).

Màu xanh ngọc, phông Be Vietnam Pro (thiết kế cho tiếng Việt), có bản sáng và bản tối theo cài đặt máy người xem:
`.streamlit/config.toml`. CSS và các khối HTML ở `src/gout_llmops/serving/presentation.py`.

## Dữ liệu nghiệm thu

Mỗi đánh giá (tài khoản bác sĩ hoặc nhóm) là một dòng trong `artifacts/feedback/feedback.jsonl` (không đưa lên git; notebook 05 chép lên Drive):
câu hỏi, lịch sử, câu trả lời cuối và câu trả lời gốc, kết luận, câu trả lời sửa lại, ghi chú, người nghiệm thu,
hành động của lớp an toàn, chunk đã dùng, và cấu hình đang chạy (mô hình, adapter, phiên bản guard và policy).
Câu "Chưa đạt" kèm câu trả lời sửa lại dùng được làm cặp chosen/rejected cho vòng DPO tiếp theo, và để đo mức đồng
thuận giữa bác sĩ và Judge v2.
