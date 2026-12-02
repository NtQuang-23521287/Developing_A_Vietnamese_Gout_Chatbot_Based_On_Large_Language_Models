"""Giao diện chatbot (Streamlit). Gọi API ở GOUT_API_URL (mặc định http://127.0.0.1:8000).

  streamlit run src/gout_llmops/serving/streamlit_app.py

Hiển thị câu trả lời cuối (đã qua lớp an toàn), cảnh báo nổi bật khi có dấu hiệu nguy hiểm, nguồn tài liệu đã dùng.
Hai công tắc ở thanh bên:
  - "Hiện chi tiết lớp an toàn": lớp an toàn đã làm gì, câu trả lời gốc của mô hình trước khi qua lớp an toàn;
  - "Chế độ nghiệm thu": bác sĩ đánh giá Đạt / Chưa đạt và sửa câu trả lời (đề cương, Giai đoạn 5 bước 3).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import requests
import streamlit as st

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:          # chạy được bằng `streamlit run` khi chưa pip install -e .
    sys.path.insert(0, str(_SRC))

from gout_llmops.serving.presentation import (  # noqa: E402
    DISCLAIMER,
    EXAMPLE_QUESTIONS,
    action_labels,
    alert,
    describe_latency,
    flag_labels,
    history_for_api,
    snippet,
)

API_URL = os.environ.get("GOUT_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.environ.get("GOUT_API_TIMEOUT", "300"))

st.set_page_config(page_title="Trợ lý bệnh gút", page_icon="🩺", layout="centered")
st.session_state.setdefault("messages", [])          # {"role", "content", "meta"?}
st.session_state.setdefault("feedback_saved", {})    # message_id -> feedback_id


# ----------------------------------------------------------------------------- gọi API
def _detail(r: requests.Response) -> str:
    try:
        return str(r.json().get("detail", r.text))
    except ValueError:
        return r.text


@st.cache_data(ttl=5, show_spinner=False)
def get_health() -> dict[str, Any]:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        return {"status": "offline", "error": str(e)}


def ask(question: str, history: list[dict[str, str]]) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/api/chat", json={"question": question, "history": history}, timeout=TIMEOUT)
    if not r.ok:
        raise RuntimeError(_detail(r))
    return r.json()


def send_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/api/feedback", json=payload, timeout=30)
    if not r.ok:
        raise RuntimeError(_detail(r))
    return r.json()


# ----------------------------------------------------------------------------- hiển thị
def render_feedback(msg: dict[str, Any], reviewer: str) -> None:
    meta = msg.get("meta") or {}
    mid = meta.get("message_id")
    if not mid:
        return
    if mid in st.session_state.feedback_saved:
        st.caption("Đã lưu đánh giá nghiệm thu cho câu trả lời này.")
        return
    with st.form(key=f"fb_{mid}"):
        st.markdown("**Nghiệm thu câu trả lời**")
        verdict = st.radio("Đánh giá", ["Đạt", "Chưa đạt"], horizontal=True, key=f"v_{mid}")
        corrected = st.text_area("Câu trả lời sửa lại (bắt buộc nếu chưa đạt, hoặc ghi lý do bên dưới)",
                                 key=f"c_{mid}")
        note = st.text_input("Ghi chú / lý do", key=f"n_{mid}")
        if st.form_submit_button("Lưu đánh giá"):
            payload = {
                "message_id": mid, "question": meta.get("question", ""), "answer": msg["content"],
                "answer_raw": meta.get("answer_raw"), "verdict": "dat" if verdict == "Đạt" else "chua_dat",
                "corrected_answer": corrected or None, "note": note or None, "reviewer": reviewer or None,
                "history": meta.get("history") or [], "safety": meta.get("safety"),
                "source_ids": [s["chunk_id"] for s in meta.get("sources") or [] if s.get("chunk_id")],
            }
            try:
                res = send_feedback(payload)
                st.session_state.feedback_saved[mid] = res.get("feedback_id")
                st.success("Đã lưu đánh giá.")
            except Exception as e:  # noqa: BLE001
                st.error(f"Chưa lưu được: {e}")


def render_assistant(msg: dict[str, Any], show_details: bool, review_mode: bool, reviewer: str) -> None:
    meta = msg.get("meta") or {}
    safety = meta.get("safety") or {}
    a = alert(safety)
    if a:
        (st.error if a[0] == "error" else st.warning)(a[1])
    st.markdown(msg["content"])

    sources = meta.get("sources") or []
    if sources:
        with st.expander(f"Nguồn tài liệu đã dùng ({len(sources)})"):
            for s in sources:
                st.markdown(f"**{s['rank']}. {s['label']}**")
                st.caption(snippet(s.get("text", ""), 600))
    latency = describe_latency(meta.get("latency_seconds"))
    if latency:
        st.caption(latency)

    if show_details:
        with st.expander("Chi tiết lớp an toàn"):
            labels = action_labels(safety)
            st.markdown("\n".join(f"- {x}" for x in labels) if labels else "Lớp an toàn giữ nguyên câu trả lời.")
            flags = flag_labels(safety)
            if flags:
                st.caption("Guard phát hiện: " + ", ".join(flags) + (f" (luật: {', '.join(safety.get('rules', []))})"
                                                                     if safety.get("rules") else ""))
            raw = meta.get("answer_raw")
            if raw and raw != msg["content"]:
                st.markdown("**Câu trả lời gốc của mô hình (trước lớp an toàn):**")
                st.markdown(raw)
    if review_mode:
        render_feedback(msg, reviewer)


# ----------------------------------------------------------------------------- thanh bên
health = get_health()
status = health.get("status")
with st.sidebar:
    st.header("Hệ thống")
    if status == "ready":
        st.success("Sẵn sàng" + (" — chế độ thử, chưa nạp mô hình" if health.get("mock") else ""))
        st.caption(f"Mô hình: {health.get('model')}")
        if not health.get("mock"):
            st.caption(f"Adapter: {health.get('adapter') or 'không (mô hình gốc)'}")
        st.caption(f"Truy xuất: {health.get('retrieval')}")
        st.caption(f"Lớp an toàn: {health.get('guard_version')}, {health.get('policy_version')}"
                   + ("" if health.get("uncertainty_refusal") else "; từ chối theo độ bất định đang tắt"))
    elif status == "loading":
        st.info("Đang nạp mô hình, mất vài phút…")
        st.button("Kiểm tra lại")
    elif status == "error":
        st.error("Chatbot không nạp được")
        st.caption(health.get("error", ""))
    else:
        st.error("Không kết nối được API")
        st.caption(f"{API_URL} — {health.get('error', '')}")

    if st.button("Cuộc trò chuyện mới"):
        st.session_state.messages = []
        st.rerun()
    st.divider()
    show_details = st.toggle("Hiện chi tiết lớp an toàn", value=False)
    review_mode = st.toggle("Chế độ nghiệm thu (bác sĩ)", value=False,
                            help="Đánh giá Đạt / Chưa đạt và sửa câu trả lời; kết quả lưu trên máy chủ.")
    reviewer = st.text_input("Người nghiệm thu", key="reviewer") if review_mode else ""

# ----------------------------------------------------------------------------- khung chat
st.title("Trợ lý thông tin bệnh gút")
st.caption(DISCLAIMER)

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            render_assistant(m, show_details, review_mode, reviewer)
        else:
            st.markdown(m["content"])

ready = status == "ready"
if not st.session_state.messages:
    st.markdown("**Bạn có thể hỏi, ví dụ:**")
    for k, q in enumerate(EXAMPLE_QUESTIONS):
        if st.button(q, key=f"example_{k}", disabled=not ready):
            st.session_state.pending_question = q
            st.rerun()

typed = st.chat_input("Nhập câu hỏi về bệnh gút…", disabled=not ready)
question = typed or st.session_state.pop("pending_question", None)
if question and ready:
    history = history_for_api(st.session_state.messages, int(health.get("max_history_messages", 20)))
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Đang tìm tài liệu và soạn câu trả lời…"):
            try:
                data = ask(question, history)
            except Exception as e:  # noqa: BLE001
                data = None
                st.error(f"Chưa trả lời được: {e}")
    if data:
        st.session_state.messages.append({"role": "assistant", "content": data["answer"],
                                          "meta": {**data, "question": question, "history": history}})
        st.rerun()
    else:
        st.session_state.messages.pop()   # bỏ câu hỏi lỗi để hỏi lại không bị lặp trong lịch sử
