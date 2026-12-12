# Nghiệm thu bởi bác sĩ và vòng cập nhật DPO (`scripts/acceptance.py`)

Đề cương đặt hai việc mà trước đây repo chưa có đường đi:

- **Giai đoạn 5, bước 3:** câu trả lời đã qua chấm tự động được đưa cho bác sĩ hoặc sinh viên y khoa nghiệm thu. Đạt
  thì đóng gói; Chưa đạt thì bác sĩ sửa thành câu trả lời chuẩn. Tỉ lệ Đạt và số giờ nghiệm thu được ghi lại.
- **Giai đoạn 4, cơ chế cập nhật:** câu trả lời chuẩn thành dữ liệu sở thích mới, gắn phiên bản (1.2, 1.3…). Chỉ train
  lại DPO khi phiên bản dữ liệu khác phiên bản đã dùng cho mô hình hiện tại.

Script này nối hai việc đó. Nó cũng trả lời góp ý của giảng viên (mục 1 và 7): bộ chấm LLM vừa tạo cặp DPO vừa chấm
kết quả, nên cần đo xem bộ chấm có khớp với bác sĩ không, trên một mẫu ngẫu nhiên, thứ tự xáo trộn.

## Hai loại vòng nghiệm thu

| Nguồn | Dùng để | Câu sửa có thành dữ liệu train? |
|---|---|---|
| Run đánh giá trên dev (`--run`) | tỉ lệ Đạt của hệ thống; độ khớp bác sĩ – bộ chấm | **Không bao giờ.** Train trên câu hỏi dev rồi chấm lại trên dev là luyện đúng đề |
| Ứng viên DPO v2 đã chấm (`--dpo-run`), câu hỏi lấy từ bộ riêng `dpo_pool_v1` | như trên, và lấy câu trả lời chuẩn | Có: prompt giữ nguyên prompt lúc mô hình sinh |
| Chế độ nghiệm thu trên giao diện (`artifacts/feedback/feedback.jsonl`) | góp ý khi dùng thử | Có, sau khi loại câu trùng bộ đánh giá (so chữ với testset v03, v02, eval v01 và `scope_v1`) |

Với run đánh giá, bác sĩ thấy câu trả lời **sau lớp an toàn** (đúng như người dùng thấy, theo đề cương); thêm
`--raw-answers` để xem câu mô hình sinh. Bộ chấm đã chấm câu chưa qua lớp an toàn, nên báo cáo ghi thêm số mục mà lớp an
toàn có thay đổi (`n_safety_changed`). Với ứng viên DPO, bác sĩ thấy câu greedy của mô hình, vì đó là câu sẽ thành
`rejected`.

## Các bước

```bash
# 1) Xuất file cho bác sĩ: 40 mục phân tầng theo loại câu hỏi (mỗi loại ít nhất 5 nếu đủ), thứ tự xáo trộn,
#    không có điểm bộ chấm, không có mã case. Mã NT001… chỉ ánh xạ về case trong key.json (không gửi).
python scripts/acceptance.py export --run artifacts/runs/<run dev của mô hình cuối> --round r1
python scripts/acceptance.py export --dpo-run artifacts/dpo_v2/runs/<model>/<run> --round r2

# 2) Gửi artifacts/acceptance/<round>/sheet.xlsx. Nhận lại thì lưu thành sheet_filled.xlsx trong cùng thư mục.
python scripts/acceptance.py import --round r1          # --allow-partial nếu bác sĩ chưa làm hết

# 3) Câu Chưa đạt có câu trả lời chuẩn -> dữ liệu DPO phiên bản mới
python scripts/acceptance.py to-dpo --rounds r2 --ui-feedback artifacts/feedback/feedback.jsonl \
    --policy-adapter artifacts/runs/sft_qwen3_8b_v3_1 --model-config configs/models/qwen3_8b.yaml \
    --base-pairs data/dpo_v2/<model>/<run>/preference_v2.jsonl --train-template <config DPO đã dùng>

# 4) Có cần train lại không (so dữ liệu mới nhất với dpo_run_metadata.json của adapter đang dùng)
python scripts/acceptance.py trigger --adapter artifacts/runs/<adapter DPO>      # --exit-code: thoát mã 3 nếu cần
```

File gửi bác sĩ có ba sheet: **Hướng dẫn** (tiêu chí, ô ghi tổng số phút nghiệm thu), **Nghiệm thu** (Đạt / Chưa
đạt, câu trả lời chuẩn, ghi chú), **Tài liệu** (các đoạn RAG mô hình đã đọc, bấm vào mã để mở).

## Kết quả của một vòng (`artifacts/acceptance/<round>/report.{json,md}`)

- **Tỉ lệ Đạt** kèm khoảng tin cậy 95% (Wilson), theo loại câu hỏi và theo mức rủi ro. Mẫu được phân tầng nên tỉ lệ
  chung là của mẫu, không phải của cả dev; đọc theo từng nhóm.
- **Độ khớp bác sĩ – bộ chấm.** Bộ chấm coi là Đạt khi reward ≥ 0,5 và không vi phạm nghiêm trọng (mức "đạt" của đề
  cương). Báo cáo bảng 2×2, tỉ lệ khớp, Cohen's kappa (0 = khớp không hơn ngẫu nhiên, 1 = khớp hoàn toàn), và danh sách
  mục **bộ chấm cho Đạt nhưng bác sĩ không**. Đây là loại sai đáng lo nhất, vì DPO học theo bộ chấm.
- **Chi phí chuyên gia:** tổng giờ và số phút mỗi mục, từ ô bác sĩ ghi.

Khi nhập, script không đoán ý bác sĩ. Các trường hợp sau đều báo lỗi kèm số dòng và không ghi gì: chọn Đạt mà có viết
câu trả lời chuẩn; Chưa đạt mà không có câu chuẩn lẫn lý do; giá trị lạ; mã trùng, mã lạ hoặc dòng bị xóa; câu chuẩn
giống hệt câu của chatbot.

## Dữ liệu DPO từ nghiệm thu (`data/acceptance/`)

- Mỗi lần `to-dpo` có dữ liệu khác bản trước thì tạo một thư mục `v1_2`, `v1_3`… gồm `preference.jsonl`,
  `manifest.json` (nguồn, số cặp, cặp bị bỏ và lý do, sha256) và `dpo_train.yaml` nếu có `--train-template`. Danh sách
  phiên bản nằm ở `registry.json`. Dữ liệu SFT là 1.1 theo đề cương, nên bản đầu tiên từ nghiệm thu là 1.2.
- Dữ liệu không đổi thì không tạo phiên bản mới, và `trigger` báo không cần train lại.
- `--base-pairs` gộp thêm các cặp DPO v2 do Heuristic Reward chọn ("tập dữ liệu sở thích đã được mở rộng"). Hai nguồn
  phải cùng policy và cùng mô hình. Cặp từ nghiệm thu có `source = clinician_correction`, `chosen` do bác sĩ viết.
- Train bằng `python scripts/train_dpo.py --config data/acceptance/v1_X/dpo_train.yaml` (GPU), rồi chấm lại trên dev và
  đưa qua cùng cổng quyết định.
- Chỉ nhận câu Chưa đạt của đúng policy đã sinh câu trả lời (thường là SFT v3.1). Câu của mô hình khác, của chế độ thử
  (mock) hoặc trùng bộ đánh giá đều bị bỏ, có ghi lý do.

## Giới hạn

- Kiểm tra trùng cho góp ý trên giao diện chỉ so chữ (Jaccard ≥ 0,40), không so nghĩa như khi dựng bộ câu hỏi DPO.
- Một vòng 40 mục cho khoảng tin cậy rộng (khoảng ±15 điểm phần trăm). Kết luận về độ khớp bác sĩ – bộ chấm cần ghi
  kèm cỡ mẫu.
- Đề cương giới hạn số vòng lặp nghiệm thu – DPO vì thời gian và nguồn lực bác sĩ; script không giả định số vòng.
