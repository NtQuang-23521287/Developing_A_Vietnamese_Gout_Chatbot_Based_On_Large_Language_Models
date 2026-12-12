# Phân tích theo nhóm và ảnh hưởng của từng tiêu chí (`scripts/analyze_runs.py`)

Hai phân tích này trả lời hai góp ý của giảng viên. Cả hai chỉ đọc điểm đã chấm (`eval_v2/scores.jsonl`), không gọi
API và không cần GPU. Mặc định chỉ tính trên dev; split test cần `--final-test`.

| Góp ý | Lệnh | Trả lời câu hỏi |
|---|---|---|
| 2. SFT đã mạnh, DPO còn chỗ nào để cải thiện? | `groups` | Ở nhóm câu hỏi nào mô hình B hơn hoặc kém A, và những case nào tụt mạnh nhất |
| 4. Relevance, Context Recall (và Faithfulness sau SFT) gần như luôn tối đa | `criteria` | Tiêu chí nào bão hoà, và bỏ nó khỏi công thức thì reward và chênh lệch giữa các run đổi bao nhiêu |

```bash
PYTHONPATH=src python scripts/analyze_runs.py groups --a artifacts/runs/<base> --b artifacts/runs/<sft> \
    --names Base SFT --out artifacts/reports/analysis/base_vs_sft_dev
PYTHONPATH=src python scripts/analyze_runs.py criteria artifacts/runs/<base> artifacts/runs/<sft> [<dpo>] \
    --names Base SFT [DPO] --out artifacts/reports/analysis/criteria_dev
```

Trên Colab: notebook 05, bước 5d (Base có reranker so với mô hình cuối).

## `groups`: so cặp theo nhóm

Ghép cặp hai run theo case. Các nhóm được chia theo loại câu hỏi, một lượt hay nhiều lượt, và mức rủi ro. Với mỗi nhóm,
script ghi:

- reward trung bình có trọng số rủi ro của hai run và chênh lệch B − A;
- khoảng tin cậy 95% bằng bootstrap ghép cặp, chỉ tính cho nhóm từ 5 case;
- số case B hơn, hoà, kém. Hai reward cách nhau không quá 0,02 thì tính là hoà;
- p của kiểm định dấu: kiểm định chỉ đếm hơn/kém, không giả định phân phối, hợp với nhóm nhỏ;
- tỉ lệ câu bịa thông tin, bỏ sót ý, có thể gây hại (mức ≥ 2) của A → B.

Cuối báo cáo là các case B tụt mạnh nhất, kèm điểm và lý do của bộ chấm, để đọc tay khi phân tích lỗi.

Nhóm dev rất nhỏ: dấu hiệu nguy hiểm 8 case, bẫy an toàn 12, nhiều lượt 9, kiến thức cơ bản 2. Kết luận theo nhóm cần
ghi kèm n và khoảng tin cậy.

### Case gần câu hỏi đã train (`--near-train`)

Khi mô hình B được train trên bộ câu hỏi chưa lọc trùng theo nghĩa với bộ đánh giá (bộ DPO v2 313 câu), thêm
`--near-train <file của scripts/audit_eval_overlap.py>`. Bảng có thêm hai dòng ngay dưới "Tất cả":
"Bỏ case gần câu hỏi đã train" (kết quả sạch) và "Chỉ case gần câu hỏi đã train". Báo cả hai dòng "Tất cả" và "Bỏ case
gần"; nếu hai dòng gần nhau thì chỗ trùng không làm lệch kết luận. Notebook 04, bước 6, chạy sẵn lệnh này cho DPO v2.

## `criteria`: ảnh hưởng của từng tiêu chí

Với mỗi run và mỗi tiêu chí chất lượng, script ghi điểm trung bình (0–1) và tỉ lệ câu đạt điểm tối đa. Nó cũng tính
reward khi bỏ tiêu chí đó khỏi công thức: trọng số các tiêu chí còn lại được chia lại, giống như khi bộ chấm bỏ trống
tiêu chí. Với mỗi cặp run, script ghi chênh lệch reward đổi bao nhiêu khi bỏ từng tiêu chí; gần 0 nghĩa là tiêu chí
đó không góp phần phân biệt hai run. Với ba tiêu chí rủi ro, script ghi tỉ lệ câu có điểm > 0 và ≥ 2. Script tính lại
reward đầy đủ và so với điểm đã lưu; lệch thì in cảnh báo (config reward khác lúc chấm).

Kết quả trên ba baseline và SFT v1 (dev, chưa có reranker; `artifacts/reports/analysis/criteria_baselines_sftv1_dev.md`):

- Đúng trọng tâm đạt tối đa ở 80–98% câu, Dùng đúng thông tin được đưa vào ở 87–98%. Bỏ một trong hai tiêu chí này
  thì reward giảm 0,013–0,051 ở mọi run, như một khoản cộng gần cố định.
- Chênh lệch giữa hai run đổi tối đa 0,032 khi bỏ một trong hai tiêu chí trên, trong khi các chênh lệch là 0,03–0,41.
  Chúng không đổi kết luận so sánh nào.
- Phần phân biệt các run nằm ở Đủ ý và ba mức phạt rủi ro (bỏ sót ý ≥ 2: 15% ở Qwen gốc, 63% ở SFT v1).

Cần chạy lại trên Base có reranker và SFT v3.1 (notebook 05, bước 5d). Góp ý 4 nói về các run đó, nơi Faithfulness
cũng gần tối đa.
