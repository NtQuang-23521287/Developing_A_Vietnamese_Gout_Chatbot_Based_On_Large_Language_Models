import pytest

from gout_llmops.rag.modes import apply_rag_mode


def test_apply_rag_mode():
    cfg = {"retrieval": {"top_k": 3}, "reranker": {"enabled": True, "model_id": "bge"}}
    assert apply_rag_mode(cfg, "full") is cfg
    nr = apply_rag_mode(cfg, "no_rerank")
    assert nr["reranker"] == {"enabled": False, "model_id": "bge"} and nr["retrieval"] == {"top_k": 3}
    assert cfg["reranker"]["enabled"] is True          # không sửa config gốc
    assert apply_rag_mode(cfg, "none")["retrieval_disabled"] is True
    with pytest.raises(ValueError):
        apply_rag_mode(cfg, "bm25")
