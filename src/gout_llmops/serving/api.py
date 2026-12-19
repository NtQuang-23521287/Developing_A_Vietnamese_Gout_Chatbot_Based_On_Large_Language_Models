"""Giai đoạn 5 — API chatbot (FastAPI). Giao diện Streamlit gọi API này; cũng dùng được độc lập để demo/tích hợp.

  PYTHONPATH=src uvicorn gout_llmops.serving.api:app --host 127.0.0.1 --port 8000
  GOUT_MOCK=1 PYTHONPATH=src uvicorn gout_llmops.serving.api:app   # chế độ thử, không cần GPU

Mô hình được nạp ở luồng nền khi khởi động: /health trả "loading" cho tới khi xong (Qwen3-8B 4-bit mất vài phút).
Endpoint:
  GET  /health        trạng thái + cấu hình đang chạy (mô hình, adapter, truy xuất, phiên bản lớp an toàn)
  POST /api/chat      {question, history} -> câu trả lời cuối, hành động của lớp an toàn, nguồn tài liệu
  POST /api/feedback  phiếu đánh giá Đạt / Chưa đạt kèm câu trả lời sửa lại -> ghi JSONL
"""
from __future__ import annotations

import logging
import threading
import traceback
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from gout_llmops.serving.service import ChatService

log = logging.getLogger("gout_llmops.serving")


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=12000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    history: list[Message] = Field(default_factory=list, max_length=60)


class FeedbackRequest(BaseModel):
    message_id: str = Field(min_length=1, max_length=64)
    question: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=12000)
    answer_raw: str | None = Field(default=None, max_length=12000)
    verdict: Literal["dat", "chua_dat"]
    corrected_answer: str | None = Field(default=None, max_length=12000)
    note: str | None = Field(default=None, max_length=4000)
    reviewer: str | None = Field(default=None, max_length=200)
    history: list[Message] = Field(default_factory=list, max_length=60)
    safety: dict[str, Any] | None = None
    source_ids: list[str] = Field(default_factory=list, max_length=20)


class _State:
    def __init__(self) -> None:
        self.service: ChatService | None = None
        self.error: str | None = None


def create_app(factory: Callable[[], ChatService] | None = None, *, background: bool = True) -> FastAPI:
    """`factory` dựng ChatService (mặc định đọc configs/serving/serve_v1.yaml + biến môi trường GOUT_*).
    background=False nạp xong rồi mới nhận request (dùng trong test)."""
    factory = factory or ChatService.from_settings
    state = _State()

    def load() -> None:
        try:
            state.service = factory()
            log.info("Chatbot sẵn sàng: %s", state.service.info())
        except Exception as e:  # noqa: BLE001
            state.error = f"{type(e).__name__}: {e}"
            log.error("Không nạp được chatbot:\n%s", traceback.format_exc())

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if background:
            threading.Thread(target=load, name="load-chatbot", daemon=True).start()
        else:
            load()
        yield

    app = FastAPI(title="Gout Chatbot API", version="1.0.0", lifespan=lifespan)

    def ready_service() -> ChatService:
        if state.service is not None:
            return state.service
        if state.error:
            raise HTTPException(503, f"Chatbot không nạp được: {state.error}")
        raise HTTPException(503, "Mô hình đang được nạp, thử lại sau ít phút")

    @app.get("/health")
    def health() -> dict[str, Any]:
        if state.service is not None:
            return {"status": "ready", **state.service.info()}
        if state.error:
            return {"status": "error", "error": state.error}
        return {"status": "loading"}

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        svc = ready_service()
        try:
            return svc.chat(req.question, [m.model_dump() for m in req.history])
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # noqa: BLE001
            log.exception("Lỗi khi trả lời")
            raise HTTPException(500, f"Lỗi khi sinh câu trả lời: {type(e).__name__}: {e}") from e

    @app.post("/api/feedback")
    def feedback(req: FeedbackRequest) -> dict[str, Any]:
        svc = ready_service()
        try:
            return svc.save_feedback(req.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    return app


app = create_app()
