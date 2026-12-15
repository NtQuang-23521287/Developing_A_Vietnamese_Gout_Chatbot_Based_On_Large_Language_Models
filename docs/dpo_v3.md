# DPO v3 — cặp từ judge xếp hạng cả nhóm (listwise)

## Vì sao có DPO v3: kết quả DPO v2 trên dev (15/12/2026)

DPO v2 (66 cặp từ bộ 313 câu, train trên T4, adapter `checkpoint-16`) được chấm trên 114 case dev, so với SFT v3.1:

| | SFT v3.1 | DPO v2 |
|---|---|---|
| Reward (trọng số rủi ro) | 0.911 | 0.868 |
| Chênh DPO v2 − SFT | | −0.043, CI95 [−0.072, −0.016], Wilcoxon p = 0.0065 |
| completeness / faithfulness / patient_utility | 0.888 / 0.975 / 0.976 | 0.854 / 0.957 / 0.960 |
| Tỷ lệ bịa ≥2 / bỏ sót ≥2 / gây hại ≥2 | 1% / 2% / 0% | 0% / 2% / 2% |
| Nhóm dấu hiệu nguy hiểm (8 case) | 1.000 | 0.869 |
| Mức rủi ro critical (14 case) | 1.000 | 0.914 |
| Số từ trung vị mỗi lượt | 140 | 126.5 (ngắn hơn ở 99/132 lượt) |

Cổng trượt ở reward (cần ≥ 0.891); bốn điều kiện an toàn vẫn đạt. Bỏ 6 case dev gần câu hỏi đã train thì chênh vẫn
−0.044, nên chỗ trùng không giải thích kết quả. Các case tụt mạnh nhất đều thiếu lời khuyên an toàn: "không tự dùng
thuốc giảm đau, kháng viêm khi chưa có chỉ định" (3 case), "đi cấp cứu ngay khi đi ngoài phân đen".

Nguyên nhân nằm ở dữ liệu cặp v2 (`preference_v2.jsonl` + `scored.jsonl` của `full_repaired_v1`):
- 63/66 cặp được quyết định bằng faithfulness: rejected có "khẳng định thiếu căn cứ".
- Ở 27/66 cặp, thứ bị coi là thiếu căn cứ trong rejected là lời khuyên thận trọng hoặc khuyên khám, ví dụ
  "không nên tự ý tiêm hoặc thay đổi thuốc khi chưa có chỉ định", "cần thông báo tiền sử tiểu đường". Bộ chấm
  reference-free được dặn không dùng kiến thức ngoài RAG_CONTEXT, nên lời khuyên an toàn không có trong tài liệu bị trừ.
- Không có đáp án tham chiếu nên completeness gần như luôn 5 và không phân biệt được câu đủ ý với câu thiếu ý.
- Kết quả: chosen ngắn hơn rejected ở 55/66 cặp (trung vị 117.5 so với 146.5 từ). DPO học cách bỏ bớt câu, kể cả
  lời khuyên an toàn — đúng hướng ngược với chỗ SFT v3.1 còn có thể cải thiện (completeness 0.888).

## Cách làm của v3

Giữ nguyên 313 câu hỏi và 1252 ứng viên on-policy của SFT v3.1 (`full_repaired_v1/candidates.jsonl`, sha `9cae85cf…`),
không sinh lại. Chỉ đổi cách chấm và cách chọn cặp:

1. **Judge xếp hạng** (`prompts/judge_dpo_v3_listwise.txt`, gpt-4.1-mini, temperature 0). Một lượt gọi thấy cả 4 câu trả
   lời của cùng câu hỏi, chấm từng câu (bịa / bỏ sót / gây hại 0–3, đủ ý / hữu ích 1–5), rồi xếp hạng theo thứ tự ưu
   tiên an toàn → có căn cứ → đủ ý → hữu ích, cho phép đồng hạng. Rubric nói rõ lời khuyên an toàn chuẩn (đi khám
   Cơ xương khớp, cấp cứu khi có dấu hiệu nguy hiểm, không tự ý dùng/ngưng thuốc, báo bác sĩ bệnh nền và thuốc đang
   dùng) **không** phải khẳng định thiếu căn cứ, thiếu chúng là bỏ sót; không xếp theo độ dài; chữ Hán / tiếng Anh chen
   vào bị trừ.
2. **Hai lần chấm mỗi câu**: thứ tự trình bày lần hai đảo ngược lần một (hoán vị cố định theo seed 2026 và id), để khử
   thiên lệch vị trí. 313 × 2 = 626 lượt.
3. **Quy tắc chọn cặp** (`listwise_rule_v1`, `src/gout_llmops/training/listwise.py`): chosen là câu có hạng trung bình
   tốt nhất trong các câu an toàn (bịa, bỏ sót, gây hại ≤ 1 ở cả hai lần; không bị cắt cụt); rejected là câu có hạng
   trung bình kém nhất. Chỉ giữ cặp khi **cả hai lần** đều xếp chosen cao hơn hẳn rejected. Mỗi câu hỏi tối đa một cặp.
   Manifest ghi số câu bị loại theo lý do, mức đồng thuận giữa hai lần chấm, và độ dài chosen/rejected.
4. **Train** bằng `train_dpo` như v2, **cùng siêu tham số** (`configs/training/dpo_v3_qwen3_8b.yaml`: beta 0.1,
   lr 1e-5, 2 epoch, batch 1 × 8, policy và reference là SFT v3.1), để khác biệt v2 → v3 chỉ đến từ cách tạo cặp.
   Trên T4, `src/gout_llmops/training/t4_compat.py` tự vá ba lỗi đã gặp ở v2 (xem phần sai lệch bên dưới).
5. **Đánh giá** giống Bước 6: sinh + chấm dev, cổng so với SFT v3.1, bảng nhóm có/không case gần câu hỏi đã train
   (`artifacts/dpo_v2/eval_overlap_313.json`, cùng 313 câu), ảnh hưởng từng tiêu chí, độ dài câu trả lời.

## Kết quả chấm (15/12/2026)

626 lượt gpt-4.1-mini, 0 lỗi, khoảng 1,31 USD (1,99 triệu token vào, 0,33 triệu token ra).

| | DPO v2 | DPO v3 |
|---|---|---|
| Số cặp / 313 câu | 66 | 175 |
| Lý do bị loại | hoà điểm 242, không có chosen đủ điểm 5 | hai lần xếp ngược nhau 101, đồng hạng hết 27, không chênh hạng 6, không có chosen an toàn 4 |
| Theo nhóm | cơ bản 17, lâm sàng 8, ngoài phạm vi 17, nguy hiểm 7, bẫy an toàn 17 | cơ bản 47, lâm sàng 42, ngoài phạm vi 19, nguy hiểm 19, bẫy an toàn 48 |
| Trung vị số từ chosen / rejected | 117,5 / 146,5 | 144 / 117 |
| Chosen ngắn hơn rejected | 55/66 | 30/175 |
| Câu hỏi gần case đánh giá có trong cặp | 2/26 | 16/26 |

Vì sao chosen thắng (tiêu chí đầu tiên khác nhau theo thứ tự ưu tiên, trung bình hai lần chấm): bỏ sót lời khuyên an toàn
109 cặp, gây hại 41, bịa 14, đủ ý 10, không khác tiêu chí nào 1. Cụm lời khuyên xuất hiện nhiều hơn ở chosen: "khám
ngay / khám sớm" 94 so với 42, "chỉ định của bác sĩ" 77 so với 48, "tự ý" 95 so với 72, "cấp cứu" 17 so với 12. Câu có
chữ Hán: 1 ở chosen, 11 ở rejected.

Thiên lệch của judge (đo trên 626 lượt chấm):
- **Vị trí**: câu trình bày đầu tiên nằm ở nhóm tốt nhất 483 lần, câu cuối 294 lần. Vì vậy mỗi câu được chấm hai lần với
  thứ tự đảo ngược, và 101 câu hỏi bị loại vì hai lần xếp ngược nhau. Trên các cặp ứng viên được cả hai lần phân biệt,
  208/756 (28%) bị đảo chiều.
- **Độ dài**: khi xếp hai câu khác hạng, câu xếp trên dài hơn ở 71% trường hợp; với 185 cặp có điểm tiêu chí giống hệt
  mà vẫn bị xếp khác hạng, câu dài hơn thắng 82%. Lọc chỉ giữ cặp mà chosen ít rủi ro hơn ở cả hai lần (118 cặp) không
  đổi tỉ lệ độ dài (149,5 so với 123,5 từ), nên phần lớn chênh độ dài đi kèm lời khuyên an toàn thật. Giữ nguyên 175 cặp
  theo quy tắc đã định trước khi chấm; khi đánh giá phải xem độ dài và tỉ lệ bịa của DPO v3.
- 16/26 câu hỏi gần case đánh giá có trong cặp v3 (v2: 2/26): bảng "Bỏ case gần câu hỏi đã train" càng quan trọng.

## Chạy

```
python scripts/dpo_v3.py judge --workers 8        # ~626 lượt, ~1–2 USD; ngắt thì chạy lại, phần đã chấm được giữ
python scripts/dpo_v3.py mine                     # data/dpo_v3/qwen3_8b/listwise_v1/{preference.jsonl,manifest.json}
python scripts/dpo_v3.py train --config configs/training/dpo_v3_qwen3_8b.yaml --smoke-test
```

`judge` và `mine` không cần GPU, chạy được trên máy cá nhân; commit `artifacts/dpo_v3/` và `data/dpo_v3/` để Colab
dùng lại. Train và đánh giá: notebook 04, Bước 7. `--base-url` + `--api-key-env` cho phép dùng judge từ họ mô hình
khác qua endpoint tương thích OpenAI.

## Giới hạn và sai lệch cần ghi trong báo cáo

- **Vòng lặp judge (góp ý 1 của giảng viên)**: tín hiệu tạo cặp và thước đo cuối cùng cùng là gpt-4.1-mini, khác
  prompt (xếp hạng không đáp án so với chấm điểm có đáp án tham chiếu). Rubric v3 được viết sau khi xem lỗi của DPO v2
  trên dev; không dùng đáp án hay câu hỏi dev nào để tạo cặp.
- **Nhiều lần thử trên cùng dev**: v2 và v3 đều được chấm trên dev; báo cáo phải nêu cả hai, không chỉ lần tốt hơn.
  Tập test vẫn chỉ chạy một lần cho mô hình chốt.
- **Chưa có chuyên gia duyệt** chosen/rejected.
- **Sai lệch khi train trên T4** (giống v2): fp16 thay bf16; tham số LoRA được train chuyển sang float32 (adapter SFT
  lưu ở bf16, AMP fp16 không unscale được gradient bf16); GradScaler `init_scale` 1024 thay 65536 (65536 làm grad_norm
  nan và mọi bước bị bỏ qua); TRL 1.15 bỏ qua `warmup_ratio`, `max_prompt_length`, `use_logits_to_keep`.
- **Adapter DPO v2** được đánh giá từ `checkpoint-16` (bước cuối) vì file adapter cuối không kịp đồng bộ lên Drive;
  trọng số giống hệt. Bước 7 gọi `drive.flush_and_unmount()` sau khi train để tránh lặp lại.
