# syntax=docker/dockerfile:1
# Đóng gói chatbot gút (Giai đoạn 5). Hai image dựng từ cùng mã nguồn, chạy qua compose.yaml ở thư mục gốc repo:
#   ui  : giao diện Streamlit; cũng chạy được API ở chế độ thử (GOUT_MOCK=1). Không có torch, không cần GPU.
#   api : API FastAPI = lớp an toàn + RAG (MiniLM + FAISS + reranker) + Qwen3-8B 4-bit + adapter DPO v3. Cần GPU NVIDIA.
# Trọng số Qwen3-8B (~16 GB), MiniLM và reranker tải từ Hugging Face ở lần chạy đầu vào volume hf-cache, không nằm
# trong image. Adapter DPO v3 (175 MB) nằm trong image: trước khi build cần `git lfs pull` để có file thật.
# Hướng dẫn: docs/chatbot_ui.md, mục "Đóng gói bằng Docker".

FROM python:3.12-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/models/hf
# Chạy bằng người dùng thường. Mã nguồn chỉ đọc; chỉ ghi được /state (tài khoản, lịch sử trò chuyện, phiếu nghiệm
# thu: compose gắn volume vào đây) và /models (cache mô hình Hugging Face).
RUN useradd --create-home --uid 1000 app \
 && mkdir -p /state /models/hf \
 && chown app:app /state /models/hf
WORKDIR /app

# ------------------------------------------------------------------ giao diện (+ API ở chế độ thử)
FROM base AS ui
COPY docker/requirements-ui.txt /tmp/
RUN pip install -r /tmp/requirements-ui.txt && pip freeze > /app/ENVIRONMENT.txt
COPY .streamlit/config.toml .streamlit/config.toml
COPY configs configs
COPY prompts prompts
COPY artifacts/kb/gout_kb_v1 artifacts/kb/gout_kb_v1
COPY scripts/ui_users.py scripts/ui_users.py
COPY src src
USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/gout_llmops/serving/streamlit_app.py", \
     "--server.port", "8501", "--server.address", "0.0.0.0", "--server.headless", "true", \
     "--browser.gatherUsageStats", "false", "--client.toolbarMode", "viewer"]

# ------------------------------------------------------------------ API với mô hình thật (GPU)
FROM base AS api
# torch 2.14.1 bản CUDA 12.6: cần driver NVIDIA hỗ trợ CUDA 12.6 (từ 560 trở lên). Cài trước, riêng chỉ mục PyTorch.
RUN pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.14.1
COPY docker/requirements-ui.txt docker/requirements-api.txt /tmp/
RUN pip install -r /tmp/requirements-api.txt && pip freeze > /app/ENVIRONMENT.txt
COPY .streamlit/config.toml .streamlit/config.toml
COPY configs configs
COPY prompts prompts
COPY artifacts/kb/gout_kb_v1 artifacts/kb/gout_kb_v1
# Ngân hàng câu mẫu của bộ phân loại phạm vi (configs/safety/safe_inference_v1.yaml, mục scope_classifier).
COPY artifacts/scope_classifier/bank_v2.jsonl artifacts/scope_classifier/bank_v2.jsonl
COPY scripts/ui_users.py scripts/ui_users.py
COPY src src
# Adapter của mô hình cuối, trùng adapter_path trong configs/serving/serve_v1.yaml.
ARG ADAPTER_DIR=artifacts/dpo_v3_training/qwen3_8b_dpo_v3_listwise_v1
COPY ${ADAPTER_DIR}/adapter_config.json ${ADAPTER_DIR}/adapter_model.safetensors ${ADAPTER_DIR}/
# Dừng build nếu adapter chỉ là con trỏ Git LFS (quên `git lfs pull`) hoặc không đúng bản đã chấm trên dev.
RUN python -c "from gout_llmops.serving.service import ServeSettings, check_serving_adapter as c; \
print('Adapter:', c(ServeSettings.load()))"
USER app
EXPOSE 8000
CMD ["uvicorn", "gout_llmops.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
