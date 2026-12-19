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
               SafeChatEngine: guard ─► RAG (MiniLM + FAISS lấy 12, reranker giữ 3) ─► Qwen3-8B + adapter DPO v3 ─► policy
```

## Cùng giao thức với đánh giá

`configs/serving/serve_v1.yaml` trỏ tới đúng cấu hình đã dùng khi chấm dev, nên câu trả lời trên giao diện giống câu
trả lời đã chấm với cùng mô hình:

| Thành phần | Lấy từ |
|---|---|
| System prompt, RAG, số cặp lịch sử (2), giới hạn input (4096 token), max_new_tokens (512) | `configs/evaluation/baseline_v03_381.yaml` (cùng `PROTOCOL` của `scripts/eval_adapter.py`) |
| Mô hình, lượng tử hoá 4-bit, sinh greedy | `configs/models/qwen3_8b.yaml` |
| Adapter | `adapter_path`: DPO v3 (mô hình cuối, qua cổng trên dev 2026-12-16), ghi đè bằng `GOUT_ADAPTER`. `adapter_sha256` là mã băm của đúng bản đã chấm: API kiểm tra khi nạp, image Docker kiểm tra khi build |
| Guard + policy | `configs/safety/safe_inference_v1.yaml` — giống `scripts/safe_inference.py apply` |

Từ chối theo độ bất định đang tắt (chưa tín hiệu nào đủ tin cậy, mục 6.3 báo cáo). Lịch sử gửi lên mỗi lượt là
câu trả lời **cuối** người dùng đã thấy; guard xét mọi lượt người dùng trong đó (dấu hiệu nguy hiểm ở lượt trước
vẫn còn hiệu lực).

## Chạy

| Ở đâu | Lệnh |
|---|---|
| Colab GPU (mô hình thật, link công khai) | `notebooks/05_chatbot_ui_colab.ipynb` |
| Máy có GPU NVIDIA, bản đóng gói (Docker) | `git lfs pull` rồi `docker compose --profile gpu up -d --build` (mục [Đóng gói bằng Docker](#đóng-gói-bằng-docker)) |
| Máy không GPU, bản đóng gói (chỉ thử giao diện) | `docker compose --profile mock up -d --build` |
| Máy có GPU, chạy thẳng bằng Python | `pip install -e ".[serve]"` rồi `python scripts/run_chatbot.py [--adapter <dir>] [--tunnel]` |
| Máy không GPU, chạy thẳng bằng Python | `pip install -e ".[ui]"` rồi `python scripts/run_chatbot.py --mock` |

Adapter DPO v3 nằm trong git qua Git LFS (`artifacts/dpo_v3_training/qwen3_8b_dpo_v3_listwise_v1/`, 175 MB). Clone
bằng git có cài git-lfs thì có file thật; nếu không, `git lfs pull --include="artifacts/dpo_v3_training/*"`. Thiếu
file thật thì API báo lỗi "chỉ là con trỏ Git LFS" thay vì chạy nhầm.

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
| `POST /api/feedback` | phiếu đánh giá: `verdict` = `dat` / `chua_dat`; chưa đạt thì cần `corrected_answer` hoặc `note` |

Mô hình được nạp ở luồng nền; trong lúc nạp `/api/chat` trả 503. Mô hình sinh tuần tự (một câu hỏi một lúc), nên
nhiều người dùng cùng lúc sẽ phải chờ nhau.

## Giao diện

Giao diện dành cho người dùng cuối (người bệnh, người nhà) và làm theo cách của ChatGPT: mở link là hỏi được ngay,
không cần tài khoản; muốn lưu lịch sử thì đăng nhập hoặc tự tạo tài khoản. Nhóm phát triển dùng cùng giao diện nhưng
phải đăng nhập bằng tài khoản do nhóm cấp, để màn hình người bệnh không có thuật ngữ kỹ thuật và người ngoài không ghi
được phiếu đánh giá. Không có vai trò bác sĩ riêng: bác sĩ góp ý theo từng phần việc của nhóm (ví dụ vòng duyệt dữ
liệu SFT, `docs/sft_v2_doctor_review.md`), không chấm từng câu trả lời trên giao diện; khi xem chatbot, bác sĩ mở link
như người dùng.

| Vai trò | Vào bằng | Thấy gì |
|---|---|---|
| khách | mở link, **không cần tài khoản** | câu trả lời, cảnh báo khi có dấu hiệu nguy hiểm, nguồn tham khảo ghi bằng tên tài liệu, khung "khi nào cần đi cấp cứu" có nút Gọi 115. Không lưu gì: tải lại trang là mất cuộc trò chuyện |
| tài khoản cá nhân | tự tạo ở "Tạo tài khoản" (thanh bên) | như khách, thêm danh sách cuộc trò chuyện cũ ở thanh bên |
| nhóm | tài khoản `nhom` do nhóm cấp | thêm trạng thái API, cấu hình đang chạy (mô hình, adapter, guard, policy), nhãn dưới câu trả lời (số nguồn, thời gian trả lời), độ liên quan của nguồn, chi tiết lớp an toàn; công tắc "Ghi đánh giá câu trả lời" (tắt sẵn) |

Lịch sử trò chuyện (`src/gout_llmops/serving/history.py`), như ChatGPT và Gemini:
- Thanh bên liệt kê các cuộc trò chuyện, mới nhất trước, nhóm theo Hôm nay / Hôm qua / 7 ngày qua / 30 ngày qua / Cũ
  hơn (theo giờ máy người xem). Bấm vào để mở lại và hỏi tiếp; nút "⋯" để đổi tên hoặc xoá.
- Tên mặc định là câu hỏi đầu tiên. Cuộc trò chuyện được ghi sau mỗi câu trả lời và sau mỗi lần lưu đánh giá.
- Khách đang hỏi dở mà đăng nhập hoặc tạo tài khoản thì cuộc trò chuyện đó được lưu luôn vào tài khoản.
- Mỗi cuộc là một file JSON `<thư mục>/<tên đăng nhập>/<mã>.json` (mặc định `artifacts/conversations/`, đổi bằng
  `GOUT_UI_HISTORY`, không đưa lên git), gồm câu hỏi, câu trả lời cuối, nguồn và kết quả lớp an toàn.
- Đây là dữ liệu sức khoẻ cá nhân: trang tạo tài khoản bắt người dùng đồng ý cho lưu trước, và nói rõ xoá được từng
  cuộc. Trên Colab, notebook 05 lưu thẳng vào thư mục `gout_llmops_work/ui_state/` trên Drive của nhóm, nên chỉ nên
  chia sẻ thư mục này trong nhóm.

Tài khoản (`src/gout_llmops/serving/auth.py`):
- Lưu ở `.streamlit/ui_users.json` (đổi bằng `GOUT_UI_USERS`), không đưa lên git. Mật khẩu băm PBKDF2-SHA256
  200.000 vòng, có salt riêng. Tên đăng nhập 3–32 ký tự, chữ không dấu, số, `.`, `_`, `-`; mật khẩu ít nhất 8 ký tự.
- Tự đăng ký chỉ tạo được tài khoản cá nhân. Tài khoản nhóm: `python scripts/ui_users.py add quang --role nhom
  --name "Quang"` (hỏi mật khẩu). Xoá: `remove`; xem danh sách (cả tài khoản cá nhân): `list`.
- Notebook 05 tạo sẵn `nhom` từ Colab Secret `UI_TEAM_PASSWORD`. Tài khoản vai trò `bac_si` của bản cũ (đã bỏ) còn
  trong file thì bị bỏ qua khi đọc, không đăng nhập được.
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
- Lúc chờ: "Mình đang tìm trong tài liệu và soạn câu trả lời, thường mất từ nửa phút đến một phút…" (DPO v3 trên T4
  trung bình khoảng 42 giây một câu, SFT v3.1 khoảng 31 giây; GPU mạnh hơn thì nhanh hơn). Câu trả lời hiện dần từng chữ trong khoảng 1,5 giây (tắt bằng `GOUT_UI_TYPING=0`). Đây chỉ là hiệu ứng hiển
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

## Đóng gói bằng Docker

Đề cương (Giai đoạn 5) yêu cầu mô hình sau DPO được "đóng gói và tích hợp vào giao diện". Bản đóng gói gồm hai image
dựng từ `docker/Dockerfile` và chạy bằng `compose.yaml` ở thư mục gốc repo:

| Image | Gồm | Cỡ |
|---|---|---|
| `gout-chatbot-ui` | giao diện Streamlit; cũng chạy API ở chế độ thử. Không có torch | ~0,8 GB |
| `gout-chatbot-api:dpo-v3` | API + lớp an toàn + RAG + torch/transformers + adapter DPO v3 | ~12,5 GB (phần lớn là torch và thư viện CUDA) |

Trọng số Qwen3-8B (~16 GB), MiniLM và reranker không nằm trong image: API tải từ Hugging Face ở lần chạy đầu vào
volume `hf-cache`, các lần sau dùng lại. Phiên bản thư viện cố định trong `docker/requirements-*.txt`, trùng môi trường
Colab lúc train và chấm DPO (transformers 5.17.0, peft 0.22.0, bitsandbytes 0.50.2…); torch cùng bản 2.14.1 nhưng dùng
bản CUDA 12.6 (Colab dùng CUDA 13.0) để chạy được trên nhiều driver hơn. Mỗi image ghi danh sách thư viện thật sự đã cài
ở `/app/ENVIRONMENT.txt`.

**Cần:** Docker có Compose v2; với mô hình thật thêm GPU NVIDIA ≥ 8 GB (T4 trở lên), driver hỗ trợ CUDA 12.6 (từ 560)
và NVIDIA Container Toolkit. Khoảng 35 GB đĩa (image ~13 GB + Qwen3-8B ~16 GB + reranker, MiniLM ~3 GB).

```bash
git lfs pull --include="artifacts/dpo_v3_training/*"          # adapter thật (175 MB); build dừng nếu thiếu
docker compose --profile gpu up -d --build                    # lần đầu: build vài phút + tải mô hình ~16 GB
docker compose ps                                              # chờ api "(healthy)" = mô hình đã nạp xong;
                                                               # trước đó giao diện báo "Trợ lý đang khởi động"
# mở http://<máy chủ>:8501

docker compose --profile mock up -d --build                   # máy không GPU: chỉ thử giao diện
docker compose --profile gpu --profile tunnel up -d           # thêm link công khai https://….trycloudflare.com
docker compose logs tunnel | grep trycloudflare               # lấy link
docker compose --profile gpu --profile mock --profile tunnel down   # dừng; dữ liệu trong volume vẫn còn
```

Tài khoản nhóm (mật khẩu được hỏi, không ghi trên dòng lệnh):

```bash
docker compose exec ui python scripts/ui_users.py add nhom --role nhom
docker compose exec ui python scripts/ui_users.py list
```

| Thành phần | Ở đâu trong bản đóng gói |
|---|---|
| Giao diện | cổng 8501 (đổi bằng `UI_PORT`); là cổng duy nhất mở ra ngoài |
| API | chỉ trong mạng nội bộ của compose (`http://api:8000`); ở chế độ thử là service `api-mock` cùng tên mạng `api` |
| Tài khoản, phiên đăng nhập, lịch sử trò chuyện, phiếu đánh giá | volume `chatbot-state` (`/state` trong container) |
| Mô hình tải về | volume `hf-cache` |
| `HF_TOKEN` (không bắt buộc) | biến môi trường khi chạy `docker compose`, hoặc file `.env` cạnh `compose.yaml` |

Những gì **không** vào image: `.dockerignore` là danh sách trắng (chỉ `src/`, `configs/`, `prompts/`, KB, adapter,
`.streamlit/config.toml`, `scripts/ui_users.py`), nên dữ liệu, `.env`, tài khoản, lịch sử, phiếu đánh giá, `.git`
không bao giờ bị đóng vào image. Container chạy bằng người dùng thường (uid 1000), mã nguồn chỉ đọc; chỉ ghi được
`/state` và cache mô hình. Lấy dữ liệu ra (ví dụ phiếu đánh giá):
`docker compose cp api:/state/feedback/feedback.jsonl ./feedback.jsonl`.

`tests/test_docker.py` kiểm tra các chỗ phải khớp nhau: adapter trong `serve_v1.yaml`, `ARG ADAPTER_DIR` của
Dockerfile và `.dockerignore`; phiên bản thư viện đủ so với `pyproject.toml`; dữ liệu người dùng nằm trong volume;
chỉ giao diện mở cổng. Đổi adapter thì sửa cả ba chỗ (test sẽ báo nếu quên).

Đã kiểm tra trên máy không GPU (2026-12-19): build hai image; chạy `--profile mock`: API trả lời, câu cấp cứu bật cảnh
báo đỏ, câu "giá vàng" bị từ chối, phiếu đánh giá ghi vào volume; trên trình duyệt: hỏi khi chưa đăng nhập, tạo tài
khoản (cuộc trò chuyện đang dở được lưu), tải lại trang vẫn còn đăng nhập. Image `api` build được (17 phút, phần lớn là tải torch), `pip check`
không báo xung đột, đúng phiên bản thư viện như trên, import đủ các module của đường chạy thật, kiểm tra đúng sha256
của adapter; thay adapter bằng con trỏ LFS thì build dừng ở bước kiểm tra. **Chưa chạy với GPU** (máy kiểm tra không
có GPU): nạp mô hình và sinh câu trả lời trong container chưa được thử.

## Phiếu đánh giá (không bắt buộc)

Không có vòng nghiệm thu từng câu trên giao diện. Tài khoản nhóm bật "Ghi đánh giá câu trả lời" khi muốn ghi lại nhận
xét về một câu trả lời (ví dụ lúc thử các câu khó, hoặc ghi lại góp ý của bác sĩ). Mỗi đánh giá là một dòng trong
`artifacts/feedback/feedback.jsonl` (không đưa lên git; notebook 05 chép lên Drive):
câu hỏi, lịch sử, câu trả lời cuối và câu trả lời gốc, kết luận, câu trả lời sửa lại, ghi chú, người đánh giá,
hành động của lớp an toàn, chunk đã dùng, và cấu hình đang chạy (mô hình, adapter, phiên bản guard và policy).
Câu "Chưa đạt" kèm câu trả lời sửa lại dùng được làm cặp chosen/rejected nếu sau này làm thêm một vòng DPO.
