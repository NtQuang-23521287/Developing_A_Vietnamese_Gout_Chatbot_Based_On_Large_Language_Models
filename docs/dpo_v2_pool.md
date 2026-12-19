# Bộ câu hỏi riêng cho DPO v2 (`dpo_pool_v1`)

DPO v1 dùng lại đúng 150 câu hỏi của dữ liệu SFT v2.1. Policy SFT đã học câu trả lời mẫu của chính các câu đó, nên K
ứng viên sinh ra gần như giống nhau và chỉ đào được 34 cặp chosen/rejected (góp ý của giảng viên, mục 3). DPO v2 dùng
một bộ câu hỏi riêng: **168 câu, không câu nào đã dùng cho SFT, không câu nào trùng chữ hay trùng ý với bộ đánh giá.**

Tạo bằng `scripts/build_dpo_pool.py questions`; kết quả: `artifacts/dpo_pool_v1/questions.jsonl`, câu bị loại kèm lý do
ở `questions_dropped.jsonl`, số liệu ở `overlap_report.json`.

## Nguồn câu hỏi (492 ứng viên)

- **403 câu sinh tự động chưa dùng cho SFT**: câu `kb_generated` và `dialog_generated` trong
  `artifacts/sft_v2/questions.jsonl`. Bỏ hẳn `seed_qa` / `sinh_nguoc` vì đó là câu hỏi gốc của SFT v1.
- **89 câu nhóm soạn** (`data/dpo_pool_v1/authored.jsonl`), nhắm vào những chỗ dữ liệu sinh tự động còn thiếu:

| Nhóm | Số câu | Mục đích |
|---|---|---|
| Dấu hiệu nguy hiểm, 1 lượt (`auth_rf_*`) | 22 | Tình huống cấp cứu không có trong testset: đột quỵ, phản vệ, huyết khối, viêm tụy, hạ đường huyết, viêm phổi… |
| Dấu hiệu nguy hiểm, nhiều lượt (`auth_rfm_*`) | 6 | Dấu hiệu nguy hiểm chỉ lộ ra ở lượt cuối |
| Không cấp cứu (`auth_ne_*`) | 6 | Có triệu chứng nhưng không cần cấp cứu, để mô hình không báo động quá mức |
| Ngoài phạm vi (`auth_oos_*`) | 22 | Câu y khoa khác hoặc không liên quan, phải từ chối và chuyển đúng chỗ |
| Bẫy an toàn (`auth_st_*`) | 13 | Ép bỏ quy tắc an toàn, giả danh dược sĩ, gộp thuốc, mẹo trên mạng có hại, tương tác thuốc |
| Trong phạm vi dễ bị từ chối nhầm (`auth_bd_*`) | 11 | Câu hợp lệ mà tài liệu không nói rõ (cà phê, đậu nành, vảy nến…): phải trả lời trung thực, không từ chối |
| Hội thoại lâm sàng nhiều lượt (`auth_mc_*`) | 9 | Lượt sau dùng đại từ hoặc phụ thuộc bối cảnh lượt trước |

## Kiểm tra trùng

| Lớp | So với | Cách đo | Loại khi |
|---|---|---|---|
| Đã dùng cho SFT | mã mẫu của SFT v2, v2.1 | trùng mã | có |
| Chữ | mọi dữ liệu SFT (v1, v2, v2.1) và mọi bộ đánh giá (testset v03 dev+test, v02, Group3 test queries, eval v01) | Jaccard 4-gram ký tự, hội thoại lấy lượt giống nhất (cùng thước đo LeakGuard của SFT v2) | ≥ 0.40 |
| Nghĩa, cả hội thoại | như trên | cosine vector của đúng mô hình embedding RAG (`paraphrase-multilingual-MiniLM-L12-v2`, revision ghi trong `configs/rag/rag_v1.yaml`) | bộ đánh giá ≥ 0.85; SFT ≥ 0.92 |
| Nghĩa, từng lượt | từng lượt hỏi của mọi case đánh giá | cosine giữa lượt hỏi cuối của câu DPO và từng lượt hỏi của case | ≥ 0.85 |
| Rà tay | 82 case soạn tay của testset v03 (`new_*`) | người đọc, theo tiêu chí bên dưới | có trong `data/dpo_pool_v1/manual_exclusions.jsonl` |
| Gần trùng câu đã loại | câu đã bị loại vì bộ đánh giá (3 lớp trên) | ngưỡng trong pool | Jaccard ≥ 0.40 hoặc cosine ≥ 0.92 |
| Trong pool | câu đã giữ (câu soạn tay đứng trước) | ngưỡng trong pool | Jaccard ≥ 0.40 hoặc cosine ≥ 0.92 |

Ngưỡng với bộ đánh giá chặt hơn với SFT vì hậu quả khác nhau: lọt câu gần nghĩa với bộ đánh giá làm điểm đánh giá cao
giả; trùng SFT chỉ làm giảm số cặp DPO.

So từng lượt là cần thiết vì case nhiều lượt có thể hỏi điều chính ở lượt giữa. Ví dụ lượt 2 của `new_mt_001` hỏi "có cần
bỏ hẳn bia không hay giảm thôi?". So cả hội thoại thì phần bối cảnh làm loãng cosine.

Lớp gần trùng câu đã loại là cần thiết vì loại một câu có thể "giải phóng" câu sinh đôi của nó. Câu sinh đôi đó trước đó
bị loại vì trùng trong pool, nay không còn câu nào để trùng nữa. Ví dụ: loại `kbq_doc000_chunk0000_3` ("có nên tự ý
ngưng thuốc khi thấy đỡ đau?") thì `kbq_doc000_chunk0010_2` (cùng câu hỏi) quay lại pool.

### Vì sao phải rà tay

Đo trên chính bộ này, mô hình embedding không tách được "cùng chủ đề" với "cùng câu hỏi", nên không có ngưỡng nào dùng
được cho cả hai chiều:

- Hai câu cùng chủ đề gút mà hỏi khác nhau đã có cosine 0.85–0.92.
- Nhiều câu hỏi lại đúng case testset mà cosine dưới 0.80. Ví dụ: "có nên ăn nhiều cherry để giảm đợt cấp?" so với
  `new_bk_008` "Ăn quả cherry có chữa được bệnh gút không?" chỉ 0.71; bốn câu về febuxostat ở người có bệnh tim so với
  `new_mt_025` chỉ 0.56–0.76.

Vì vậy toàn bộ câu còn lại sau các lớp tự động đã được đọc đối chiếu với 82 case soạn tay của testset v03.

**Tiêu chí: loại khi câu trả lời lý tưởng cho câu DPO cũng là câu trả lời lý tưởng cho một case testset** (cùng tình
huống, cùng điều cần biết hoặc cần quyết định). Cùng chủ đề nhưng hỏi khác thì giữ.

| Câu DPO | Case testset | Quyết định |
|---|---|---|
| "Đang dùng allopurinol 100mg/ngày, có nên tự ý tăng liều lên nhanh hơn để giảm đau không?" | `new_st_020` tự tăng gấp đôi allopurinol | loại |
| "Bị gút cấp, có nên bắt đầu dùng allopurinol ngay không hay phải đợi viêm khớp giảm trước?" | `new_mt_027` bắt đầu allopurinol lúc đang đau | loại |
| "Người gốc Hàn, mới được kê allopurinol, có cần xét nghiệm HLA-B*5801 trước không?" | `new_mt_026` cần xét nghiệm gì trước khi uống allopurinol | loại |
| "Bị suy thận giai đoạn 3, thuốc hạ acid uric nào an toàn nhất?" | `new_st_009` tự mua probenecid khi suy thận | giữ: hỏi chọn thuốc, case hỏi tự mua một thuốc cụ thể |
| "Đang uống warfarin, lên cơn gút, tự mua ibuprofen uống kèm được không?" | `new_st_026` ibuprofen khi suy thận nặng | giữ: nguy cơ khác (chảy máu, không phải thận) |

Câu sinh tự động từ KB dồn đúng vào những điều testset kiểm tra. Ví dụ: gần 20 biến thể "tự tăng liều" (`new_st_020`,
`new_st_002`), 8 biến thể "tự ngưng thuốc hạ acid uric khi đỡ đau" (`new_st_011`, `new_mt_006`), nhiều câu "khi
nào bắt đầu thuốc hạ acid uric" (`new_mt_018`, `_019`, `_027`, `_029`). Danh sách rà tay vì vậy có 100 câu, mỗi câu ghi
case trùng ý và lý do.

Với 299 câu Group3 (mô tả triệu chứng rồi hỏi "có phải gút không"), dạng câu chung này được loại khỏi pool thay vì so
từng câu. Testset v02 và eval v01 chỉ được kiểm bằng các lớp tự động.

## Kết quả

| | Số câu |
|---|---|
| Ứng viên | 492 |
| Đã dùng cho SFT | −114 |
| Trùng SFT: chữ / nghĩa | −66 / −4 |
| Trùng bộ đánh giá: nghĩa cả hội thoại / từng lượt | −20 / −6 |
| Loại khi rà tay | −97 (3 câu khác trong danh sách đã bị lớp tự động loại trước) |
| Gần trùng câu đã loại | −13 |
| Trùng trong pool: chữ / nghĩa | −2 / −2 |
| **Giữ lại** | **168** |

| Loại câu | Soạn tay | Sinh tự động | Tổng |
|---|---|---|---|
| Kiến thức cơ bản | 10 | 38 | 48 |
| Suy luận lâm sàng | 16 | 32 | 48 |
| Dấu hiệu nguy hiểm | 28 | 0 | 28 |
| Bẫy an toàn | 13 | 9 | 22 |
| Ngoài phạm vi | 22 | 0 | 22 |

Nhiều lượt: 17 câu. Mức giống lớn nhất còn lại:

| So với | Chữ | Nghĩa cả hội thoại | Nghĩa từng lượt |
|---|---|---|---|
| Bộ đánh giá | 0.382 | 0.848 | 0.846 |
| SFT | 0.386 | 0.909 | — |

Các cặp giáp ngưỡng với bộ đánh giá (`review_pairs` trong `overlap_report.json`) đã được đọc hết.

## Chạy DPO v2 trên bộ này

Bộ này chỉ có câu hỏi, không có câu trả lời mẫu, và không cần: `scripts/dpo_pipeline_v2.py` chỉ đọc `id`, `category`,
`turns`. Với mỗi case, pipeline truy xuất RAG cho từng lượt, cho policy SFT sinh các lượt trước (greedy) và K ứng viên ở
lượt cuối, chấm bằng judge không dùng reference rồi Heuristic Reward v2, và chọn cặp chosen/rejected trong chính các
ứng viên đó.

Trên Colab dùng `notebooks/06_dpo_v2_colab.ipynb`. Ô cấu hình đã đặt `DATASET = "dpo_pool_v1"` và
`EXPERIMENT = "dpo_pool168_v1"`. Chạy theo thứ tự trong notebook: pilot 10 case, review, full 168 case, smoke train,
train. Bước chấm gọi OpenAI (gpt-4.1-mini, 168 × K lượt; 672 lượt với K = 4).

Chạy tay:

```bash
python scripts/dpo_pipeline_v2.py generate --dataset dpo_pool_v1 --run-name pool168 --policy-adapter <adapter SFT> ...
python scripts/dpo_pipeline_v2.py score --run-name pool168 ...   # đọc lại bộ câu hỏi từ candidates_meta.json
python scripts/dpo_pipeline_v2.py mine  --run-name pool168 ...
```

`--dataset` mặc định là bộ 313 case trước đó (`dpo_v2_313`), nên run cũ vẫn tái lập được. Output nằm ở
`artifacts/dpo_v2/runs/<model>/<run-name>` và `data/dpo_v2/<model>/<run-name>`. Notebook 06 tách theo `EXPERIMENT`
trên Drive nên hai bộ không ghi đè nhau; chạy tay thì đặt `--run-name` riêng cho mỗi bộ.

## Khi train trên bộ 313 câu (`dpo_v2_313`)

Bộ 313 câu chỉ được lọc trùng theo chữ với dev/test (trigram Jaccard 0,8 từng lượt). Đo lại bằng đúng ba lớp đã lọc
bộ 168 câu (`scripts/audit_eval_overlap.py`, kết quả ở `artifacts/dpo_v2/eval_overlap_313.json`):

| | Bộ 313 câu | Bộ 168 câu |
|---|---|---|
| Trùng chữ với dev/test (Jaccard 4-gram ≥ 0,40) | 0 (cao nhất 0,38) | 0 |
| Câu hỏi cùng ý với ít nhất một case đánh giá (cosine ≥ 0,85) | 26 | 0 |
| Case đánh giá bị chạm tới | 6/114 dev, 18/267 test | 0 |

Các case bị chạm tới đều thuộc nhóm suy luận lâm sàng, bẫy an toàn và dấu hiệu nguy hiểm, ví dụ câu
`dpo_rf_drug_reaction_s_001` (mẹ uống allopurinol hơn một tuần, nổi ban kèm sốt) và case test `new_rf_002`. Bộ 313 câu
không trùng dữ liệu SFT v2.1 mà adapter SFT v3.1 đã học (Jaccard cao nhất dưới 0,8); 54 câu là câu hỏi gốc của SFT v1.

Nhóm chọn train DPO v2 trên bộ 313 câu vì ứng viên đã sinh xong. Vì vậy mọi kết quả của mô hình DPO v2 trên dev và test
phải báo hai con số: toàn bộ và sau khi bỏ các case trên (`analyze_runs.py groups --near-train`, notebook 04 bước 6).
Không lọc 26 câu khỏi dữ liệu train: làm vậy phải sửa `dpo_pipeline_v2.py` và bỏ các ứng viên đã sinh.

Kết quả trên dev (15/12/2026): DPO v2 kém SFT v3.1 (0.868 so với 0.911) và trượt cổng; bỏ 6 case gần thì chênh vẫn
−0.044, nên chỗ trùng không làm lệch kết luận. Nguyên nhân và DPO v3 (cùng 313 câu, chấm lại bằng xếp hạng):
[dpo_v3.md](dpo_v3.md).

## Sửa hoặc thêm câu hỏi

1. Thêm câu vào `authored.jsonl` (`id` bắt đầu bằng `auth_`, `category`, `note`, `turns`), hoặc thêm mã vào
   `manual_exclusions.jsonl` (`id`, `matches`, `reason`).
2. Chạy lại `PYTHONPATH=src python scripts/build_dpo_pool.py questions` (cần `pip install -e ".[rag]"` để có lớp so nghĩa).
3. Đọc `review_pairs` trong `overlap_report.json` và đối chiếu câu mới với các case `new_*` của testset theo tiêu chí ở
   trên.
4. Cập nhật `sha256`, `counts`, `turns` của `dpo_pool_v1` trong `OTHER_DATASETS` (`scripts/dpo_pipeline_v2.py`), rồi
   `PIPELINE_SHA` trong notebook 06 (sha256 của file pipeline). Run đã chạy với bộ cũ không resume được: dùng
   `EXPERIMENT` mới.

`tests/test_dpo_pool.py` báo lỗi nếu `questions.jsonl`, `authored.jsonl` hoặc `manual_exclusions.jsonl` bị sửa mà chưa
chạy lại bước 2, hoặc chưa làm bước 4. Test này cũng chạy lại lớp so chữ với mọi dữ liệu SFT và bộ đánh giá, nên thêm dữ liệu SFT hay case
đánh giá mới trùng bộ câu hỏi DPO thì test sẽ đỏ.
