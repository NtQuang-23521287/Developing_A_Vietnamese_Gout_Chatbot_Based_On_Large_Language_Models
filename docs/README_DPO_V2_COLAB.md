# DPO v2 — Colab resume pack

Giải nén vào thư mục gốc repository (có thư mục `scripts/`, `notebooks/`). Hai script v2 ghi đè bản cũ; không sửa DPO v1 hay dataset.

1. Local PowerShell:
   ```powershell
   python -m unittest discover -s scripts -p "test_dpo_pipeline_v2.py" -v
   python -m pytest -q tests/test_dpo_pool.py
   python scripts/build_dpo_v2.py build --check
   git status --short
   git diff --check
   ```
2. Commit/push các thay đổi đã kiểm tra (bao gồm `scripts/build_dpo_v2.py`, `scripts/assemble_dpo_v2.py`, `artifacts/sft_v2/questions.jsonl`, `artifacts/dpo_v2/data_dpo_v2_313.jsonl`, `artifacts/dpo_v2/dataset_manifest.json`, hai script pipeline v2 và notebook; nếu repo đã cập nhật một số file thì git bỏ qua phần không đổi). Kiểm tra staged diff, không thêm cache, weights, secret hoặc mock output. Notebook clone commit từ GitHub, không đọc máy Windows.
3. Mở `notebooks/06_dpo_v2_colab.ipynb` bằng Colab. Sửa cell 0: `DRIVE_WORK_DIR`, `MODEL_CHOICE`, `SFT_ADAPTER_DIR` (đúng checkpoint SFT đã chọn), `REPO_REF` nếu dùng nhánh khác, `DATASET` (`dpo_pool_v1`: 168 câu không trùng SFT/bộ đánh giá, xem `docs/dpo_v2_pool.md`; `dpo_v2_313`: bộ cũ) và một `EXPERIMENT` riêng cho mỗi bộ. Tạo Secrets `OPENAI_API_KEY`, `HF_TOKEN` (nếu cần). Chạy Setup 0–5, pilot, review, full, smoke train, train. Bật các cờ RUN_FULL/RUN_TRAIN có chủ đích.
4. Khi ngắt: mở lại notebook, giữ nguyên EXPERIMENT/cấu hình, chạy Setup 0–5 và ô đang dở. Nếu đang chạy full/mine/train, chạy lại ô review pilot để định nghĩa hàm audit; nếu train, chạy lại ô tạo config, bật RUN_FULL/RUN_TRAIN. Không chạy hai writer cùng một run.

## Cơ chế lưu

- Candidate: mỗi case hoàn tất ghi file JSON atomic vào `candidate_parts/` trên Drive.
- Judge: `judge_cache_parts/` lưu raw API response theo hash, `score_parts/` lưu kết quả từng candidate. Khi resume chỉ gọi lại candidate chưa xong hoặc lỗi. `scored.jsonl` tổng hợp khi chấm xong.
- Mining: ghi preference rồi manifest bằng atomic write; nếu mất kết nối giữa hai file, rerun tạo manifest còn thiếu khi nội dung khớp.
- Training: local scratch + mirror Drive mỗi optimizer step (mặc định 1), hai checkpoint gần nhất, fail nếu mirror lỗi; `--resume` khôi phục checkpoint Drive. Marker cuối chỉ ghi sau khi kiểm tra SHA các artifact cuối.
- Source, environment và policy được khóa. Nếu đổi code/config/adapter dùng experiment mới. Pilot và full là hai run riêng; full có thể sinh lại case pilot theo chủ đích.

## Phạm vi kiểm thử

8 unit tests offline PASS, gồm 39/40 score resume, raw Judge cache atomic, mine manifest recovery. Notebook schema và 16 code cells/embedded train wrapper compile PASS; kiểm thử symlink và strict mirror trên thư mục local giả lập PASS. Chưa chạy Colab thật, Drive FUSE thật, GPU SFT/RAG, OpenAI API hay TRL train thật. Chỉ phần đã ghi và đồng bộ thành công lên Drive mới đảm bảo có thể dùng lại; phần đang ghi/API đang chạy/optimizer step chưa checkpoint có thể phải chạy lại. Nếu Colab đổi runtime Python/Torch, cần chọn môi trường tương thích lock. Evaluation sau DPO là bước riêng (runner hiện có chưa có per-case resume); không chạy tự động trong notebook này. Dữ liệu chưa được bác sĩ xác nhận.
