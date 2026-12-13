"""Chế độ truy xuất cho ablation; tách khỏi runner để dùng/test không cần torch, openai."""
from __future__ import annotations

from typing import Any

# Ablation truy xuất (đề cương, Giai đoạn 1.1): full = FAISS + rerank theo rag config; no_rerank = chỉ FAISS, cùng
# top_k; none = không truy xuất, prompt giữ nguyên nhưng phần NGỮ CẢNH RAG để trống.
RAG_MODES = ("full", "no_rerank", "none")


def apply_rag_mode(rag_cfg: dict[str, Any], mode: str) -> dict[str, Any]:
    if mode not in RAG_MODES:
        raise ValueError(f"rag.mode={mode!r}, phải là một trong {RAG_MODES}")
    if mode == "no_rerank":
        return {**rag_cfg, "reranker": {**(rag_cfg.get("reranker") or {}), "enabled": False}}
    if mode == "none":
        return {**rag_cfg, "retrieval_disabled": True}
    return rag_cfg
