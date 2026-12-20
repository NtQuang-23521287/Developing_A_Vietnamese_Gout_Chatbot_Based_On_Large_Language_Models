"""Giao diện chatbot (Streamlit). Gọi API ở GOUT_API_URL (mặc định http://127.0.0.1:8000).

  streamlit run src/gout_llmops/serving/streamlit_app.py

Giống ChatGPT: mở trang là hỏi được ngay, không cần tài khoản (khách: không lưu gì, tải lại trang là mất). Đăng nhập
hoặc tự tạo tài khoản thì cuộc trò chuyện được lưu (serving/history.py), thanh bên có danh sách các cuộc trò chuyện cũ
để mở lại, đổi tên, xoá; "giữ đăng nhập" bằng cookie 30 ngày. Màn hình theo vai trò (serving/auth.py):
  - người dùng (khách hoặc tài khoản cá nhân): người bệnh và người nhà. Chỉ có câu trả lời (đã qua lớp an toàn), cảnh
    báo khi có dấu hiệu nguy hiểm, khung "khi nào cần đi cấp cứu". Không hiện nguồn tài liệu (người bệnh không cần),
    không có thuật ngữ kỹ thuật, trạng thái máy chủ hay cấu hình mô hình;
  - nhóm (tài khoản do nhóm cấp): trạng thái API, cấu hình, nhãn kỹ thuật (thời gian trả lời, độ liên quan của
    nguồn), chi tiết lớp an toàn; bật khi cần ô ghi đánh giá Đạt / Chưa đạt, câu trả lời sửa lại (tên người đánh giá
    lấy từ tài khoản). Không có vai trò bác sĩ: bác sĩ góp ý theo từng phần việc, không chấm từng câu trên giao diện.

Màu và phông chữ ở .streamlit/config.toml (sáng/tối theo máy người xem); CSS và các khối HTML ở presentation.py.
Câu trả lời mới hiện dần từng chữ (tắt bằng GOUT_UI_TYPING=0). Đó chỉ là hiệu ứng hiển thị: API trả về khi mô hình đã
sinh xong và lớp an toàn đã duyệt cả câu trả lời, nên không có chữ nào chưa qua lớp an toàn hiện ra màn hình.
"""
from __future__ import annotations

import os
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
import streamlit as st

_SRC = Path(__file__).resolve().parents[2]
if str(_SRC) not in sys.path:          # chạy được bằng `streamlit run` khi chưa pip install -e .
    sys.path.insert(0, str(_SRC))

from gout_llmops.serving import auth, history  # noqa: E402
from gout_llmops.serving.presentation import (  # noqa: E402
    ABOUT,
    AUTH_CSS,
    BRAND_HTML,
    CONSENT,
    CSS,
    EXAMPLES,
    GREETING,
    GUEST_NOTE,
    LOGIN_FAILED,
    MOCK_NOTE,
    NO_HISTORY,
    STAFF_NOTE,
    USER_BRAND_HTML,
    USER_CSS,
    USER_ERROR,
    USER_LOADING,
    USER_OFFLINE,
    USER_PLACEHOLDER,
    USER_WAITING,
    account_html,
    action_labels,
    alert,
    alert_html,
    answer_badges,
    emergency_box_html,
    flag_labels,
    hero_html,
    history_for_api,
    mode_html,
    note_html,
    relevance,
    save_prompt_html,
    snippet,
    stats_html,
    status_html,
    waiting_html,
)

API_URL = os.environ.get("GOUT_API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = float(os.environ.get("GOUT_API_TIMEOUT", "300"))
TYPING = os.environ.get("GOUT_UI_TYPING", "1") != "0"
AVATAR = {"user": ":material/person:", "assistant": "🩺"}

# "wide" để khung chat dùng hết bề ngang màn hình; CSS giới hạn độ rộng tối đa để dòng chữ không quá dài.
st.set_page_config(page_title="Trợ lý bệnh gút", page_icon="🩺", layout="wide")
st.html(CSS)
st.session_state.setdefault("messages", [])          # {"role", "content", "meta"?}
st.session_state.setdefault("feedback_saved", {})    # message_id -> feedback_id


# ----------------------------------------------------------------------------- tài khoản
def restore_login() -> dict[str, Any] | None:
    """Giữ đăng nhập: mở lại trang (F5, tab mới) thì đọc mã trong cookie."""
    token = st.context.cookies.get(auth.COOKIE)
    try:
        session = auth.user_from_token(token, auth.load_users())
    except ValueError:
        return None
    if session:
        st.session_state.login_token = token
    return session


if "auth" not in st.session_state:
    st.session_state.auth = restore_login() or auth.guest()
SESSION = st.session_state.auth
HISTORY = auth.can(SESSION, "history")


def open_auth_page(page: str) -> None:
    st.session_state.auth_page = page


def close_auth_page() -> None:
    st.session_state.pop("auth_page", None)


def sign_in(session: dict[str, Any], remember: bool) -> None:
    st.session_state.auth = session
    st.session_state.pop("auth_page", None)
    if remember:
        token = auth.create_login_token(session["username"])
        st.session_state.login_token = token
        st.session_state.cookie_js = auth.cookie_script(token)
    # Cuộc trò chuyện đang hỏi dở lúc chưa đăng nhập được lưu luôn vào tài khoản.
    if auth.can(session, "history") and st.session_state.messages and not st.session_state.get("conv_id"):
        conv = history.create(session["username"], st.session_state.messages, st.session_state.feedback_saved)
        st.session_state.conv_id = conv["id"]


def log_out() -> None:
    auth.revoke_token(st.session_state.pop("login_token", None))
    st.session_state.cookie_js = auth.cookie_script(None)
    st.session_state.auth = auth.guest()
    for k in ("messages", "feedback_saved", "conv_id", "pending_question"):
        st.session_state.pop(k, None)


def auth_page() -> None:
    st.html(USER_CSS + AUTH_CSS)
    st.markdown(hero_html(compact=True, user=True), unsafe_allow_html=True)
    st.button("Quay lại hỏi đáp", key="auth_back", icon=":material/arrow_back:", type="tertiary",
              on_click=close_auth_page)
    signup_first = st.session_state.get("auth_page") == "dang_ky"
    tab_in, tab_up = st.tabs(["Đăng nhập", "Tạo tài khoản"], default="Tạo tài khoản" if signup_first else "Đăng nhập")
    with tab_in:
        with st.form("login", border=False):
            username = st.text_input("Tên đăng nhập", key="login_user")
            password = st.text_input("Mật khẩu", type="password", key="login_password")
            remember = st.checkbox("Giữ đăng nhập trên máy này", value=True, key="login_remember")
            submitted = st.form_submit_button("Đăng nhập", key="login_submit", icon=":material/login:", type="primary",
                                              width="stretch")
        if submitted:
            try:
                users = auth.load_users()
            except ValueError:
                users = {}
            session = auth.authenticate(users, username, password)
            if session:
                sign_in(session, remember)
                st.rerun()
            st.error(LOGIN_FAILED, icon=":material/lock:")
        st.caption(STAFF_NOTE)
    with tab_up:
        with st.form("signup", border=False):
            name = st.text_input("Tên gọi (không bắt buộc)", key="signup_name", placeholder="Ví dụ: Cô Lan")
            new_user = st.text_input("Tên đăng nhập", key="signup_user", help=auth.USERNAME_RULE)
            new_pw = st.text_input(f"Mật khẩu (ít nhất {auth.MIN_PASSWORD} ký tự)", type="password", key="signup_pw")
            new_pw2 = st.text_input("Nhập lại mật khẩu", type="password", key="signup_pw2")
            consent = st.checkbox(CONSENT, key="signup_consent")
            created = st.form_submit_button("Tạo tài khoản", key="signup_submit", icon=":material/person_add:",
                                            type="primary", width="stretch")
        if created:
            if new_pw != new_pw2:
                st.error("Hai lần nhập mật khẩu chưa khớp.")
            elif not consent:
                st.error("Cần đồng ý lưu cuộc trò chuyện thì mới tạo được tài khoản. Không muốn lưu thì bạn cứ quay "
                         "lại hỏi đáp, không cần tài khoản.")
            else:
                try:
                    session = auth.register(new_user, new_pw, name)
                except ValueError as e:
                    st.error(str(e))
                else:
                    sign_in(session, remember=True)
                    st.rerun()
    st.caption(GUEST_NOTE)


if st.session_state.get("auth_page") and not HISTORY:
    auth_page()
    st.stop()
MODE = "dev" if auth.can(SESSION, "system") else "user"
USER = MODE == "user"
if USER:
    st.html(USER_CSS)
if js := st.session_state.pop("cookie_js", None):    # đặt hoặc xoá cookie giữ đăng nhập, chạy một lần
    st.html(js, unsafe_allow_javascript=True)


# ----------------------------------------------------------------------------- gọi API
class InputError(RuntimeError):
    """API từ chối câu hỏi (vd. dài quá giới hạn): lời báo nói được với người dùng."""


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
    if r.status_code in (400, 422):
        raise InputError(_detail(r))
    if not r.ok:
        raise RuntimeError(_detail(r))
    return r.json()


def send_feedback(payload: dict[str, Any]) -> dict[str, Any]:
    r = requests.post(f"{API_URL}/api/feedback", json=payload, timeout=30)
    if not r.ok:
        raise RuntimeError(_detail(r))
    return r.json()


# ----------------------------------------------------------------------------- hiển thị
def typewriter(text: str) -> Iterator[str]:
    """Hiện dần từng chữ; cả câu trả lời mất khoảng 1,5 giây dù dài hay ngắn."""
    parts = re.split(r"(\s+)", text)
    delay = min(0.04, 1.5 / max(1, sum(1 for p in parts if p.strip())))
    for p in parts:
        yield p
        if p.strip():
            time.sleep(delay)


def render_sources(sources: list[dict[str, Any]]) -> None:
    """Chỉ nhóm phát triển thấy nguồn đã dùng; người bệnh không cần (chỉ đọc câu trả lời)."""
    with st.expander(f"Nguồn tài liệu đã dùng ({len(sources)})", icon=":material/menu_book:"):
        for s in sources:
            with st.container(border=True):
                st.markdown(f"**{s['rank']}.** {s['label']}")
                r = relevance(s.get("score"))
                if r is not None:
                    st.progress(r, text=f"Độ liên quan {r:.0%}")
                st.caption(snippet(s.get("text", ""), 420))


def render_safety_details(msg: dict[str, Any]) -> None:
    meta = msg.get("meta") or {}
    safety = meta.get("safety") or {}
    with st.expander("Lớp an toàn đã làm gì", icon=":material/shield:"):
        st.markdown("**1. Kiểm tra câu hỏi (guard)**")
        flags = flag_labels(safety)
        st.markdown(" ".join(f":orange-badge[{f}]" for f in flags) if flags
                    else ":green-badge[Không thấy dấu hiệu cần lưu ý]")
        if safety.get("rules"):
            st.caption("Luật khớp: " + ", ".join(f"`{r}`" for r in safety["rules"]))
        n = len(meta.get("sources") or [])
        st.markdown("**2. Tra cứu tài liệu**")
        st.caption(f"{n} đoạn tài liệu được đưa vào câu hỏi gửi mô hình." if n
                   else "Không tra cứu: câu hỏi ngoài phạm vi hoặc không có đoạn tài liệu nào khớp.")
        st.markdown("**3. Rà soát câu trả lời (policy)**")
        labels = action_labels(safety)
        st.markdown("\n".join(f"- {x}" for x in labels) if labels else "Giữ nguyên câu trả lời của mô hình.")
        raw = meta.get("answer_raw")
        if raw and raw != msg["content"]:
            st.markdown("**Câu trả lời gốc của mô hình (trước lớp an toàn):**")
            with st.container(border=True):
                st.markdown(raw)


VERDICT_LABELS = {"dat": "✅ Đạt", "chua_dat": "✏️ Chưa đạt"}


def render_feedback(msg: dict[str, Any], reviewer: str) -> None:
    meta = msg.get("meta") or {}
    mid = meta.get("message_id")
    if not mid:
        return
    if mid in st.session_state.feedback_saved:
        st.markdown(":green-badge[:material/task_alt: Đã lưu đánh giá]")
        return
    with st.form(key=f"fb_{mid}"):
        st.markdown("**📝 Đánh giá câu trả lời**")
        verdict = st.radio("Đánh giá", list(VERDICT_LABELS), format_func=VERDICT_LABELS.get, horizontal=True,
                           key=f"v_{mid}")
        corrected = st.text_area("Câu trả lời sửa lại (bắt buộc nếu chưa đạt, hoặc ghi lý do bên dưới)",
                                 key=f"c_{mid}")
        note = st.text_input("Ghi chú / lý do", key=f"n_{mid}")
        if st.form_submit_button("Lưu đánh giá", icon=":material/save:", type="primary"):
            payload = {
                "message_id": mid, "question": meta.get("question", ""), "answer": msg["content"],
                "answer_raw": meta.get("answer_raw"), "verdict": verdict,
                "corrected_answer": corrected or None, "note": note or None, "reviewer": reviewer or None,
                "history": meta.get("history") or [], "safety": meta.get("safety"),
                "source_ids": [s["chunk_id"] for s in meta.get("sources") or [] if s.get("chunk_id")],
            }
            try:
                res = send_feedback(payload)
                st.session_state.feedback_saved[mid] = res.get("feedback_id")
                save_conversation()
                st.success("Đã lưu đánh giá.")
                st.toast("Đã lưu đánh giá", icon="✅")
            except Exception as e:  # noqa: BLE001
                st.error(f"Chưa lưu được: {e}")


def render_assistant(msg: dict[str, Any], show_details: bool, review_mode: bool, reviewer: str,
                     *, stream: bool = False) -> None:
    meta = msg.get("meta") or {}
    a = alert(meta.get("safety"))
    if a:
        st.markdown(alert_html(a), unsafe_allow_html=True)
    if stream and TYPING:
        st.write_stream(typewriter(msg["content"]))
    else:
        st.markdown(msg["content"])
    if MODE == "dev":
        st.markdown(answer_badges(meta))
    if meta.get("sources") and not USER:
        render_sources(meta["sources"])
    if show_details:
        render_safety_details(msg)
    if review_mode:
        render_feedback(msg, reviewer)


def ask_example(question: str) -> None:
    st.session_state.pending_question = question


def new_chat() -> None:
    st.session_state.messages = []
    st.session_state.feedback_saved = {}
    st.session_state.pop("conv_id", None)


# ----------------------------------------------------------------------------- lịch sử trò chuyện
def save_conversation() -> None:
    """Người đã đăng nhập: ghi cuộc trò chuyện sau mỗi câu trả lời và mỗi lần lưu đánh giá. Khách: không ghi gì."""
    if not HISTORY or not st.session_state.messages:
        return
    user, cid = SESSION["username"], st.session_state.get("conv_id")
    msgs, fb = st.session_state.messages, st.session_state.feedback_saved
    if not (cid and history.update(user, cid, msgs, fb)):          # chưa có, hoặc đã bị xoá ở tab khác
        st.session_state.conv_id = history.create(user, msgs, fb)["id"]


# Các hàm dưới chạy dưới dạng callback (trước khi trang vẽ lại), nên đọc tài khoản từ session_state.
def open_conversation(cid: str) -> None:
    conv = history.load(st.session_state.auth["username"], cid)
    if conv is None:
        st.toast("Không mở được cuộc trò chuyện này, có thể nó đã bị xoá.", icon=":material/error:")
        return
    st.session_state.messages = conv["messages"]
    st.session_state.feedback_saved = conv.get("feedback") or {}
    st.session_state.conv_id = cid
    st.session_state.pop("pending_question", None)


def rename_conversation(cid: str) -> None:
    if history.rename(st.session_state.auth["username"], cid, st.session_state.get(f"conv_title_{cid}", "")):
        st.toast("Đã đổi tên cuộc trò chuyện", icon=":material/edit:")


def delete_conversation(cid: str) -> None:
    history.delete(st.session_state.auth["username"], cid)
    if st.session_state.get("conv_id") == cid:
        new_chat()
    st.toast("Đã xoá cuộc trò chuyện", icon=":material/delete:")


def viewer_tz() -> ZoneInfo:
    try:
        return ZoneInfo(st.context.timezone or "Asia/Ho_Chi_Minh")
    except Exception:  # noqa: BLE001
        return ZoneInfo("Asia/Ho_Chi_Minh")


def render_conversations(box: Any) -> None:
    """Danh sách ở thanh bên, nhóm theo ngày như ChatGPT. Vẽ cuối cùng để có luôn cuộc vừa lưu ở lượt này."""
    rows = history.list_conversations(SESSION["username"])
    with box:
        if not rows:
            st.caption(NO_HISTORY)
            return
        tz, current, last = viewer_tz(), st.session_state.get("conv_id"), None
        for c in rows:
            group = history.group_label(c["updated_at"], tz)
            if group != last:
                st.markdown(f'<div class="gout-group">{group}</div>', unsafe_allow_html=True)
                last = group
            cid = c["id"]
            left, right = st.columns([0.84, 0.16], gap=None, vertical_alignment="center")
            left.button(c["title"], key=f"conv_{'cur' if cid == current else 'open'}_{cid}", type="tertiary",
                        width="stretch", on_click=open_conversation, args=(cid,))
            with right.popover("", icon=":material/more_horiz:", type="tertiary", key=f"conv_menu_{cid}"):
                st.text_input("Đổi tên", value=c["title"], key=f"conv_title_{cid}")
                st.button("Lưu tên", key=f"conv_rename_{cid}", icon=":material/edit:", on_click=rename_conversation,
                          args=(cid,))
                st.button("Xoá cuộc trò chuyện", key=f"conv_delete_{cid}", icon=":material/delete:",
                          on_click=delete_conversation, args=(cid,))


# ----------------------------------------------------------------------------- thanh bên
health = get_health()
status = health.get("status")
ready = status == "ready"
show_details = review_mode = False
# Thanh bên chia thành từng nhóm (container key sb-*): CSS cho các nhóm cách xa nhau, trong nhóm gần nhau, và dàn đều
# các nhóm theo chiều dọc thay vì dồn lên đầu.
with st.sidebar:
    with st.container(key="sb-top"):
        st.markdown(BRAND_HTML if MODE == "dev" else USER_BRAND_HTML, unsafe_allow_html=True)
        if not USER:
            st.markdown(mode_html(MODE), unsafe_allow_html=True)
            st.markdown(status_html(health), unsafe_allow_html=True)
        if MODE == "dev" and status in ("error", "offline"):
            st.caption(f"{API_URL} — {health.get('error', '')}")
        stats = st.empty()
        st.button("Cuộc trò chuyện mới", icon=":material/add_comment:", type="primary", width="stretch",
                  on_click=new_chat)
        conv_box = st.container(key="conv-list")     # danh sách cuộc trò chuyện cũ, vẽ ở cuối trang
    if not HISTORY:
        with st.container(key="sb-save"):
            st.markdown(save_prompt_html(), unsafe_allow_html=True)
            st.button("Đăng nhập", key="to_login", icon=":material/login:", width="stretch",
                      on_click=open_auth_page, args=("dang_nhap",))
            st.button("Tạo tài khoản", key="to_signup", icon=":material/person_add:", width="stretch",
                      on_click=open_auth_page, args=("dang_ky",))
    if USER:
        with st.container(key="sb-help"):
            st.markdown(emergency_box_html(), unsafe_allow_html=True)
            with st.expander("Về trợ lý này", icon=":material/info:"):
                st.markdown(ABOUT)
    else:
        with st.container(key="sb-tools"):
            show_details = st.toggle("Hiện chi tiết lớp an toàn", value=False)
            review_mode = st.toggle("Ghi đánh giá câu trả lời", value=False,
                                    help="Không bắt buộc. Đánh dấu Đạt / Chưa đạt, sửa câu trả lời, ghi chú; kết quả "
                                         "lưu trên máy chủ (feedback.jsonl).")
            if ready:
                with st.expander("Cấu hình đang chạy", icon=":material/tune:"):
                    rows = [("🧠", "Mô hình", f"`{health.get('model')}`")]
                    if not health.get("mock"):
                        adapter = health.get("adapter")
                        rows.append(("🧩", "Adapter", f"`{adapter}`" if adapter else "không (mô hình gốc)"))
                    rows += [("🔎", "Truy xuất", str(health.get("retrieval"))),
                             ("🛡️", "Lớp an toàn",
                              f"`{health.get('guard_version')}`, `{health.get('policy_version')}`"
                              + ("" if health.get("uncertainty_refusal") else "; từ chối theo độ bất định đang tắt"))]
                    st.caption("  \n".join(f"{icon} **{name}:** {value}" for icon, name, value in rows))
    reviewer = SESSION.get("name") or ""          # người đánh giá = tài khoản đang đăng nhập
    if SESSION.get("username"):
        with st.container(key="sb-account"):
            st.markdown(account_html(SESSION["name"], auth.ROLES[SESSION["role"]]), unsafe_allow_html=True)
            st.button("Đăng xuất", key="logout", icon=":material/logout:", type="tertiary", on_click=log_out)

if status == "loading":
    @st.fragment(run_every=4)
    def wait_until_ready() -> None:      # tự tải lại trang khi API nạp xong mô hình
        get_health.clear()
        if get_health().get("status") != "loading":
            st.rerun()

    wait_until_ready()

# ----------------------------------------------------------------------------- khung chat
# Màn đầu: ô nhập nằm ngay dưới lời chào (trang mở ở đầu, không bị cuộn xuống đáy). Từ câu hỏi đầu tiên: ô nhập ghim ở
# đáy trang như ứng dụng chat. Câu vừa gửi đọc từ session_state trước khi vẽ để biết đang ở màn nào.
question = st.session_state.get("chat_input") or st.session_state.pop("pending_question", None)
question = question if ready else None
started = bool(st.session_state.messages or question)
PLACEHOLDER = USER_PLACEHOLDER if USER else "Nhập câu hỏi về bệnh gút…"

st.markdown(hero_html(compact=started, user=USER), unsafe_allow_html=True)
st.markdown(note_html(), unsafe_allow_html=True)
if ready and health.get("mock") and MODE != "dev":
    st.markdown(f'<div class="gout-demo">🧪 {MOCK_NOTE}</div>', unsafe_allow_html=True)
if status == "loading":
    st.info(USER_LOADING if USER else "Đang nạp mô hình, lần đầu mất vài phút. Trang sẽ tự chuyển sang sẵn sàng "
            "khi nạp xong.", icon=":material/hourglass_top:")
elif not ready and USER:
    st.warning(USER_OFFLINE, icon=":material/schedule:")
elif status == "error":
    st.error("Chatbot không nạp được mô hình. Chi tiết ở thanh bên và trong logs/chatbot_api.log.",
             icon=":material/error:")
elif not ready:
    st.error(f"Không kết nối được API ở {API_URL}. Hãy chạy `python scripts/run_chatbot.py`.",
             icon=":material/cloud_off:")

with st.chat_message("assistant", avatar=AVATAR["assistant"]):
    st.markdown(GREETING)

if not started:
    with st.container(key="start-input"):
        st.chat_input(PLACEHOLDER, key="chat_input", disabled=not ready)
    # Lưới thẻ gợi ý (CSS): màn rộng 4 thẻ một hàng, vừa thì 2 x 2, điện thoại 1 cột; thứ tự luôn giữ nguyên.
    with st.container(key="examples"), st.container(key="example-grid"):
        for k, ex in enumerate(EXAMPLES):
            st.button(ex.question, key=f"example_{ex.tone}_{k}", icon=ex.icon, wrap=True, width="stretch",
                      disabled=not ready, on_click=ask_example, args=(ex.question,))
else:
    st.chat_input(PLACEHOLDER, key="chat_input", disabled=not ready)

for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        if m["role"] == "assistant":
            render_assistant(m, show_details, review_mode, reviewer)
        else:
            st.markdown(m["content"])

if question:
    turns = history_for_api(st.session_state.messages, int(health.get("max_history_messages", 20)))
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATAR["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATAR["assistant"]):
        slot = st.empty()
        slot.markdown(waiting_html(USER_WAITING) if USER else waiting_html(), unsafe_allow_html=True)
        try:
            data = ask(question, turns)
        except InputError as e:
            data = None
            slot.warning(str(e), icon=":material/edit:")
        except Exception as e:  # noqa: BLE001
            data = None
            slot.error(USER_ERROR if USER else f"Chưa trả lời được: {e}", icon=":material/error:")
        if data:
            msg = {"role": "assistant", "content": data["answer"],
                   "meta": {**data, "question": question, "history": turns}}
            st.session_state.messages.append(msg)
            # Vẽ câu trả lời vào chính ô "đang chờ" (phần tử đầu tiên của khung). Vẽ thành phần tử thứ hai thì ở câu hỏi
            # tiếp theo, khi khung này được vẽ lại từ lịch sử, Streamlit giữ bản cũ mờ bên dưới suốt lúc chờ mô hình
            # (người dùng thấy câu trả lời bị lặp hai lần).
            with slot.container():
                render_assistant(msg, show_details, review_mode, reviewer, stream=True)
            save_conversation()
    if not data:
        st.session_state.messages.pop()   # bỏ câu hỏi lỗi để hỏi lại không bị lặp trong lịch sử

if MODE == "dev" and ready and st.session_state.messages:
    msgs = st.session_state.messages
    stats.markdown(stats_html(sum(m["role"] == "user" for m in msgs),
                              sum(bool(alert((m.get("meta") or {}).get("safety"))) for m in msgs)),
                   unsafe_allow_html=True)

if HISTORY:
    render_conversations(conv_box)
