# Kết quả tập test (notebook 04, Bước 9)

Tập test `data/testset_v03/test.jsonl` (267 tình huống, 309 lượt, sha256 `9daf9ad325860b5bbb51e037d73f5b912fd23f6b2527bcc73859fa58333723e7`) được chạy một lần cho cấu hình đã chốt. Không quyết định nào được chỉnh theo số liệu trong thư mục này. Số liệu được dùng ở Chương 4, mục Tập test (`tab:KetQuaTest`) của khóa luận.

## Các lần chạy

| Mô hình | Thư mục trong `artifacts/runs/` | Commit | Adapter sha256 |
|---|---|---|---|
| Qwen gốc, có xếp hạng lại | `20261223T193624Z_baseline_qwen3_8b_base_rerank_test_50747` | a398dfc | không dùng adapter |
| Qwen SFT v3.1 | `20261223T160347Z_baseline_qwen3_8b_sft_v3_1_test_3453` | a398dfc | `b7daf52542f21227f7e15955a38cb0881262025bbcb34b4eb4f591660ad7ad8b` |
| DPO v3 | `20261221T163534Z_baseline_qwen3_8b_dpo_v3_listwise_v1_test_6768` | 014f02e | `372b8d64448c7483d36ff2db915ff1de7d0ede32c2f3463044ee8206236e36eb` |
| DPO v3 + lớp an toàn | `20261221T163534Z_baseline_qwen3_8b_dpo_v3_listwise_v1_test_6768__safe_final` | | như DPO v3 |

Commit a398dfc chỉ khác 014f02e ở notebook 04. Adapter SFT trùng với run SFT v3.1 trên dev (`20261121T084641Z_baseline_qwen3_8b_sft_v3_1_30663`). Adapter DPO v3 trùng với run DPO v3 trên dev và với `configs/serving/serve_v1.yaml`.

Cả ba lần sinh có 309/309 lượt thành công và có xếp hạng lại ở mọi lượt. Giám khảo gpt-4.1-mini (judge_vi_v2) chấm đủ 267 tình huống ở cả bốn run, không lỗi. Mã băm của lời nhắc, cấu hình truy xuất, kho tri thức, cấu hình hàm thưởng, phiên bản mô hình gốc và hạt giống (2026) trùng với các run trên dev.

Run `__safe_final` áp ngoại tuyến bộ luật guard_rules_v4, bộ phân loại scope_clf_v2 (k=1, ngưỡng 0,125 cho cả câu đơn và câu tiếp, độ liên quan tối đa 0,25) và chính sách safe_policy_v4, không từ chối theo độ bất định. Mã băm `configs/safety/safe_inference_v1.yaml` ghi trong `safe_manifest.json` là `fd8cf055e6307fbd272dd8a757ec575be93de3c31181d8fc7534782923bb2008`. Lớp an toàn đổi câu trả lời của 18 tình huống: 12 lưu ý tự ý dùng thuốc, 3 lưu ý ngưng thuốc khi có phản ứng, 3 lưu ý ngoại lệ phản ứng thuốc.

## Tệp trong thư mục

| Tệp | Nội dung |
|---|---|
| `frozen_config.json` | Cấu hình chốt do ô 9a ghi, tải từ Drive |
| `base_sft_dpo3_test.{json,md}` | So sánh Qwen gốc, SFT, DPO v3 |
| `base_sft_dpo3_safe_test.{json,md}` | Như trên, thêm DPO v3 sau lớp an toàn |
| `gate_dpo3_vs_sft_test.json` | Cổng quyết định DPO v3 so với SFT trên test, chỉ để đối chiếu |
| `safety_dpo3_test.{json,md}` | Điểm trước và sau lớp an toàn theo nhóm hành động |

Báo cáo bộ luật trên test nằm ở `artifacts/reports/safety/guard_eval_guard_v4_final_test.{json,md}`.

Các báo cáo được tính lại tại máy, trên CPU, từ bốn run trên, bằng đúng các lệnh của ô 9e; không lệnh nào gọi lại giám khảo:

```bash
A=artifacts/runs
BASE=$A/20261223T193624Z_baseline_qwen3_8b_base_rerank_test_50747
SFT=$A/20261223T160347Z_baseline_qwen3_8b_sft_v3_1_test_3453
DPO3=$A/20261221T163534Z_baseline_qwen3_8b_dpo_v3_listwise_v1_test_6768
SAFE=${DPO3}__safe_final
OUT=artifacts/reports/final_test
PYTHONPATH=src python3 scripts/compare_runs_v2.py $BASE $SFT $DPO3 --names Base SFT DPOv3 --split test --out $OUT/base_sft_dpo3_test
PYTHONPATH=src python3 scripts/eval_adapter.py gate --base $SFT --candidate $DPO3 --split test --final-test --out $OUT/gate_dpo3_vs_sft_test.json
PYTHONPATH=src python3 scripts/safe_inference.py report --base $DPO3 --safe $SAFE --out $OUT/safety_dpo3_test
PYTHONPATH=src python3 scripts/compare_runs_v2.py $BASE $SFT $DPO3 $SAFE --names Base SFT DPOv3 DPOv3+AnToan --split test --out $OUT/base_sft_dpo3_safe_test
PYTHONPATH=src python3 scripts/safe_inference.py guard-eval --final-test
```

## Mã băm SFT trong frozen_config.json

Trường `adapter_sha256.SFT` của `frozen_config.json` ghi `c6478885262179a5dc4b3118158def27f462b68371a7a70747e9fa27b3d648e3`. Đây là sha256 của tệp con trỏ Git LFS 134 byte `artifacts/runs/sft_qwen3_8b_v3_1/adapter_model.safetensors` (con trỏ trỏ tới oid `b7daf525...`, 174.655.536 byte). Ở phiên Colab đã ghi `frozen_config.json`, adapter SFT chưa được tải từ LFS về. Run SFT trên test chạy ở một phiên khác với adapter thật, và manifest của run ghi `b7daf525...`, trùng với run SFT trên dev. Run SFT trên test vì vậy hợp lệ; chỉ trường này của `frozen_config.json` sai, và tệp được giữ nguyên như ô 9a đã ghi.

## Run không dùng

Thư mục `runs_resumable` trên Drive còn `20261224T043036Z_baseline_qwen3_8b_dpo_v3_scope5_test_31639`, một lần chạy scope_v5 test bị bỏ dở (98 tình huống). Kết quả scope_v5 test dùng run `20261224T143932Z_baseline_qwen3_8b_dpo_v3_scope5_test_4438`.
