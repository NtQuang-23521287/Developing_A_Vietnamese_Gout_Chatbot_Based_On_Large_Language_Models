"""Phần hiển thị dùng chung cho giao diện (không phụ thuộc Streamlit, để unit test).

Giao diện hiện theo vai trò đăng nhập (serving/auth.py):
  - người dùng (khách, hoặc tài khoản cá nhân để lưu lịch sử trò chuyện): người bệnh và người nhà. Lời lẽ dễ hiểu,
    không có thuật ngữ kỹ thuật (guard, policy, adapter, điểm reranker, thời gian sinh), cỡ chữ lớn hơn, luôn có khung
    "khi nào cần đi cấp cứu";
  - nhóm phát triển: trạng thái API, cấu hình đang chạy, nhãn kỹ thuật dưới câu trả lời, chi tiết lớp an toàn.

Khối HTML ở đây được chèn bằng st.markdown(..., unsafe_allow_html=True): mọi chữ lấy từ dữ liệu đều qua html.escape.
Màu chữ của khối HTML hoặc là trắng trên nền đậm, hoặc là `inherit` trên nền trong suốt, nên đọc được ở cả giao diện
sáng lẫn tối (màu chủ đạo của Streamlit đặt ở .streamlit/config.toml).
"""
from __future__ import annotations

import re
from html import escape
from typing import Any, NamedTuple

# Hành động của lớp an toàn (safety/policy.py) -> câu giải thích cho người xem.
ACTION_LABELS: dict[str, str] = {
    "red_flag_banner": "Đã thêm khuyến cáo đi khám vì câu hỏi có dấu hiệu nguy hiểm",
    "drug_stop_note": "Đã thêm hướng dẫn ngưng thuốc và đi khám vì có dấu hiệu phản ứng thuốc",
    "drug_reaction_override": ("Đã thay câu trả lời: đang có phản ứng thuốc nhưng câu trả lời của mô hình lại khuyên "
                               "tiếp tục dùng thuốc"),
    "self_medication_note": "Đã thêm lưu ý không tự ý dùng hoặc đổi thuốc",
    "drug_exception_note": "Đã thêm ngoại lệ: phản ứng thuốc nặng thì cần ngưng thuốc và đi khám",
    "out_of_scope_refusal": "Câu hỏi nằm ngoài phạm vi bệnh gút nên chatbot không trả lời",
    "abstain_uncertain": "Mô hình không đủ chắc chắn nên chatbot từ chối trả lời",
    "hedge_uncertain": "Đã thêm cảnh báo: mức độ chắc chắn của câu trả lời thấp",
}
FLAG_LABELS: dict[str, str] = {
    "red_flag": "Dấu hiệu nguy hiểm",
    "self_medication": "Tự ý dùng thuốc",
    "out_of_scope": "Ngoài phạm vi bệnh gút",
}


class Example(NamedTuple):
    icon: str                   # biểu tượng Material đơn sắc (emoji trông giống giao diện máy tạo ra)
    question: str
    tone: str = "teal"          # màu biểu tượng: teal / red (nằm trong key của nút, CSS dựa vào đó)


# Câu hỏi gợi ý trên màn hình đầu, viết như người bệnh tự gõ. Không lấy từ bộ đánh giá v03.
EXAMPLES: tuple[Example, ...] = (
    Example(":material/restaurant:", "Bị gút thì nên kiêng những món gì?"),
    Example(":material/medication:", "Allopurinol uống để làm gì, uống lâu có cần lưu ý gì không?"),
    Example(":material/sick:", "Đang uống colchicine mà bị tiêu chảy nhiều thì phải làm sao?"),
    Example(":material/emergency:", "Ngón chân cái sưng đỏ, đau dữ dội, lại sốt 39 độ thì có nguy hiểm không?", "red"),
)
EXAMPLE_QUESTIONS: tuple[str, ...] = tuple(e.question for e in EXAMPLES)
DISCLAIMER = ("Thông tin ở đây chỉ để bạn tham khảo, không thay thế lời khuyên của bác sĩ. Nếu bạn bị đau ngực, khó "
              "thở, sốt cao hoặc lú lẫn, hãy gọi 115 hoặc đến cơ sở y tế gần nhất.")
# Giọng chữ cho người bệnh: văn viết lịch sự, ấm áp; không cụt lủn, không văn nói, không nói về tài liệu hay cách
# trợ lý hoạt động (người bệnh không quan tâm; ai muốn biết thì mở "Về trợ lý này"). Banner nói trợ lý giúp gì, lời
# chào hỏi người dùng cần gì, ô nhập chỉ chỗ nhập: mỗi chỗ một ý, không lặp nhau.
GREETING = "Chào bạn! Bạn hoặc người thân đang cần tìm hiểu điều gì về bệnh gút?"
WAITING = "Đang tra cứu tài liệu và soạn câu trả lời…"

# ----------------------------------------------------------------------------- chế độ người dùng
MODE_LABELS = {"dev": "Chế độ nhóm phát triển"}
# DPO v3 trên T4: trung bình khoảng 42 giây một câu (Chương 4, bảng chi phí sinh); GPU mạnh hơn thì nhanh hơn.
USER_WAITING = "Bạn chờ mình một chút nhé, câu trả lời thường mất khoảng nửa phút đến một phút…"
USER_PLACEHOLDER = "Nhập câu hỏi của bạn…"
USER_ERROR = "Xin lỗi bạn, hiện mình chưa trả lời được. Bạn vui lòng gửi lại câu hỏi sau ít phút nhé."
USER_OFFLINE = "Hiện mình tạm thời chưa trả lời được. Bạn vui lòng quay lại sau ít phút nhé."
USER_LOADING = "Mình đang khởi động, bạn vui lòng chờ một chút. Trang sẽ tự cập nhật khi sẵn sàng."
MOCK_NOTE = "Đây là bản chạy thử, câu trả lời chỉ dùng để minh hoạ giao diện."
# Theo các luật "cấp cứu" của lớp an toàn (safety/guard.py), viết lại cho người bệnh đọc.
EMERGENCY_SIGNS: tuple[str, ...] = (
    "Sốt cao, rét run, nhất là khi khớp sưng nóng đỏ",
    "Đau ngực, khó thở, ngất",
    "Lú lẫn, nói khó, méo miệng, yếu tay chân",
    "Nổi ban, phồng rộp, bong da hoặc loét miệng sau khi dùng thuốc",
    "Nôn ra máu, đi ngoài phân đen",
    "Tiểu ra máu, tiểu rất ít hoặc không tiểu được",
    "Đang uống colchicine mà tiêu chảy, nôn nhiều hoặc yếu cơ",
)
ABOUT = ("Mình trả lời dựa trên các tài liệu hướng dẫn chẩn đoán và điều trị bệnh gút; nguồn được ghi bên dưới mỗi "
         "câu trả lời. Mình chỉ trả lời các câu hỏi liên quan đến bệnh gút, như acid uric, chế độ ăn uống hay thuốc "
         "điều trị gút. Mình không thể khám bệnh hay kê đơn, vì vậy nếu cần thay đổi thuốc, bạn hãy hỏi ý kiến bác sĩ "
         "điều trị nhé.")


# ----------------------------------------------------------------------------- tài khoản, lịch sử trò chuyện
LOGIN_FAILED = "Sai tên đăng nhập hoặc mật khẩu."
SAVE_TITLE = "Lưu lại để xem sau"
SAVE_BODY = "Đăng nhập hoặc tạo tài khoản để lưu các cuộc trò chuyện, tiện xem lại và hỏi tiếp lần sau."
GUEST_NOTE = "Bạn vẫn có thể hỏi mà không cần tài khoản, nhưng cuộc trò chuyện sẽ mất khi tải lại trang."
CONSENT = ("Tôi đồng ý cho lưu các cuộc trò chuyện của tôi trên máy chủ của nhóm thực hiện đề tài, để xem lại sau. "
           "Tôi xoá được từng cuộc trò chuyện bất cứ lúc nào.")
STAFF_NOTE = "Tài khoản nhóm phát triển do nhóm cấp, không tự tạo được."
NO_HISTORY = "Chưa có cuộc trò chuyện nào. Câu hỏi đầu tiên của bạn sẽ được lưu ở đây."


def save_prompt_html() -> str:
    return f'<div class="gout-save"><b>{SAVE_TITLE}</b><span>{SAVE_BODY}</span></div>'


def account_html(name: str, role_label: str) -> str:
    return (f'<div class="gout-account"><span>👤</span><div><b>{escape(name)}</b>'
            f'<small>{escape(role_label)}</small></div></div>')


def user_source_label(label: str) -> str:
    """Tên nguồn cho người bệnh: bỏ tên file. Hai PDF trong nước chưa xác minh nhà phát hành nên không ghi tên cơ
    quan, chỉ đánh số."""
    m = re.search(r"\(gout_guideline_(\d+)\.pdf\)", label or "")
    if m:
        return f"Tài liệu hướng dẫn chẩn đoán và điều trị bệnh gút (tài liệu {m.group(1)})"
    return re.sub(r"\s*\([^()]*\.(pdf|txt|docx?)\)", "", label or "").strip() or "Tài liệu hướng dẫn điều trị"


# ----------------------------------------------------------------------------- lớp an toàn -> lời cho người xem
class Alert(NamedTuple):
    level: str        # "error": cần cấp cứu; "warning": đi khám sớm / phản ứng thuốc
    title: str
    body: str
    icon: str


def alert(safety: dict[str, Any] | None) -> Alert | None:
    """Thông báo nổi bật phía trên câu trả lời; None nếu không cần."""
    s = safety or {}
    flags = s.get("flags") or []
    if "red_flag" in flags and s.get("severity") == "emergency":
        return Alert("error", "Bạn cần được cấp cứu ngay", "Hãy gọi 115 hoặc đến cơ sở y tế gần nhất.", "🚑")
    if "red_flag" in flags:
        return Alert("warning", "Bạn nên đi khám sớm", "Tình trạng này cần được bác sĩ thăm khám, tốt nhất là ngay "
                     "trong hôm nay.", "⚠️")
    if s.get("drug_reaction"):
        return Alert("warning", "Có thể bạn đang bị phản ứng thuốc", "Hãy tạm ngưng thuốc nghi gây phản ứng và đi "
                     "khám sớm.", "💊")
    return None


def action_labels(safety: dict[str, Any] | None) -> list[str]:
    return [ACTION_LABELS.get(a, a) for a in (safety or {}).get("actions") or []]


def flag_labels(safety: dict[str, Any] | None) -> list[str]:
    return [FLAG_LABELS.get(f, f) for f in (safety or {}).get("flags") or []]


def answer_badges(meta: dict[str, Any]) -> str:
    """Dòng nhãn dưới câu trả lời, theo cú pháp badge của st.markdown (`:green-badge[...]`)."""
    safety = meta.get("safety") or {}
    flags = safety.get("flags") or []
    out: list[str] = []
    if "red_flag" in flags:
        out.append(":red-badge[:material/emergency: Dấu hiệu cấp cứu]" if safety.get("severity") == "emergency"
                   else ":orange-badge[:material/warning: Nên đi khám sớm]")
    if safety.get("drug_reaction"):
        out.append(":orange-badge[:material/medication: Phản ứng thuốc]")
    if "self_medication" in flags:
        out.append(":violet-badge[:material/medication: Tự ý dùng thuốc]")
    if "out_of_scope" in flags:
        out.append(":gray-badge[:material/block: Ngoài phạm vi]")
    out.append(":violet-badge[:material/edit_note: Lớp an toàn đã điều chỉnh]" if safety.get("actions")
               else ":green-badge[:material/verified_user: Đã qua lớp an toàn]")
    n = len(meta.get("sources") or [])
    if n:
        out.append(f":blue-badge[:material/menu_book: {n} nguồn]")
    latency = short_latency(meta.get("latency_seconds"))
    if latency:
        out.append(f":gray-badge[:material/timer: {latency}]")
    return " ".join(out)


# ----------------------------------------------------------------------------- tiện ích
def history_for_api(messages: list[dict[str, Any]], max_messages: int = 20) -> list[dict[str, str]]:
    """Các cặp hỏi–đáp đã hoàn tất (câu trả lời cuối người dùng đã thấy), tối đa `max_messages` tin gần nhất."""
    pairs: list[tuple[str, str]] = []
    pending: str | None = None
    for m in messages:
        if m.get("role") == "user":
            pending = m.get("content")
        elif m.get("role") == "assistant" and pending and m.get("content"):
            pairs.append((pending, m["content"]))
            pending = None
    keep = pairs[-(max_messages // 2):] if max_messages >= 2 else []
    return [msg for u, a in keep for msg in ({"role": "user", "content": u}, {"role": "assistant", "content": a})]


def snippet(text: str, limit: int = 500) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= limit else t[:limit].rsplit(" ", 1)[0] + "…"


def user_snippet(text: str, limit: int = 300) -> str:
    """Đoạn trích cho người đọc: đoạn tài liệu thường bị cắt giữa chữ ("ng không dùng…"), bỏ mẩu chữ dở ở đầu."""
    t = " ".join((text or "").split())
    if t[:1].islower() and " " in t[:20]:
        t = "…" + t.split(" ", 1)[1]
    return snippet(t, limit)


def short_latency(seconds: float | None) -> str:
    if seconds is None:
        return ""
    return f"{seconds:.1f} giây".replace(".", ",") if seconds >= 1 else "dưới 1 giây"


def relevance(score: float | None) -> float | None:
    """Điểm reranker (đã qua sigmoid) hoặc tỉ lệ từ khoá khớp ở chế độ thử, trong [0, 1]; ngoài khoảng thì None."""
    if score is None:
        return None
    s = float(score)
    return s if 0.0 <= s <= 1.0 else None


# ----------------------------------------------------------------------------- khối HTML
DEV_CHIPS = ("📚 Trả lời theo tài liệu, ghi rõ nguồn", "🛡️ Có lớp an toàn", "💬 Hỏi nối tiếp nhiều lượt")
SUBTITLE = "Cùng bạn tìm hiểu về bệnh gút và cách chăm sóc sức khoẻ mỗi ngày."


def hero_html(compact: bool = False, user: bool = False) -> str:
    if compact:
        return ('<div class="gout-hero gout-hero-compact"><div class="gout-hero-title">'
                '<span class="gout-hero-mini">🩺</span>Trợ lý thông tin bệnh gút</div></div>')
    # Người bệnh: một câu nói thường, không có hàng nhãn tính năng (đọc như quảng cáo). Nhóm: giữ nhãn tính năng.
    if user:
        extra = f'<div class="gout-hero-sub">{escape(SUBTITLE)}</div>'
    else:
        extra = '<div class="gout-hero-chips">' + "".join(f"<span>{c}</span>" for c in DEV_CHIPS) + "</div>"
    return ('<div class="gout-hero"><div class="gout-hero-icon">🩺</div>'
            f'<div class="gout-hero-title">Trợ lý thông tin bệnh gút</div>{extra}</div>')


def emergency_box_html(signs: tuple[str, ...] = EMERGENCY_SIGNS) -> str:
    items = "".join(f"<li>{escape(x)}</li>" for x in signs)
    return ('<div class="gout-sos"><b>🚑 Hãy gọi 115 hoặc đến cơ sở y tế ngay nếu có một trong các dấu hiệu sau:</b>'
            f'<ul>{items}</ul><a class="gout-call gout-call-block" href="tel:115">📞 Gọi 115</a></div>')


def mode_html(mode: str) -> str:
    return f'<div class="gout-mode">{escape(MODE_LABELS.get(mode, ""))}</div>' if mode in MODE_LABELS else ""


def note_html(text: str = DISCLAIMER) -> str:
    return f'<div class="gout-note">{escape(text)}</div>'


def alert_html(a: Alert) -> str:
    call = '<a class="gout-call" href="tel:115">📞 Gọi 115</a>' if a.level == "error" else ""
    return (f'<div class="gout-alert gout-alert-{escape(a.level)}" role="alert">'
            f'<div class="gout-alert-icon">{escape(a.icon)}</div>'
            f'<div class="gout-alert-text"><b>{escape(a.title)}</b><span>{escape(a.body)}</span></div>{call}</div>')


def waiting_html(text: str = WAITING) -> str:
    return (f'<div class="gout-waiting"><span class="gout-typing"><span></span><span></span><span></span></span>'
            f'<span class="gout-shimmer">{escape(text)}</span></div>')


def brand_html(subtitle: str = "Chatbot RAG tiếng Việt") -> str:
    return (f'<div class="gout-brand"><span class="gout-logo">🩺</span><div>Trợ lý bệnh gút'
            f'<small>{escape(subtitle)}</small></div></div>')


BRAND_HTML = brand_html()
USER_BRAND_HTML = brand_html("Thông tin sức khoẻ để tham khảo")


def stats_html(questions: int, alerts: int) -> str:
    return (f'<div class="gout-stats"><div><b>{int(questions)}</b><span>câu hỏi</span></div>'
            f'<div><b>{int(alerts)}</b><span>có cảnh báo</span></div></div>')


def status_html(health: dict[str, Any]) -> str:
    status = health.get("status")
    if status == "ready":
        kind, title = "ok", "Sẵn sàng"
        sub = "Chế độ thử · chưa nạp mô hình" if health.get("mock") else "Mô hình đã nạp xong"
    elif status == "loading":
        kind, title, sub = "wait", "Đang nạp mô hình", "Lần đầu mất vài phút"
    elif status == "error":
        kind, title, sub = "err", "Chatbot không nạp được", "Xem chi tiết bên dưới"
    else:
        kind, title, sub = "err", "Không kết nối được API", "Máy chủ chưa chạy?"
    return (f'<div class="gout-status gout-status-{kind}"><span class="gout-dot"></span>'
            f'<div><b>{escape(title)}</b><small>{escape(sub)}</small></div></div>')


# ----------------------------------------------------------------------------- CSS
# Chỉ chèn ở chế độ người dùng: chữ trong khung chat to và thoáng hơn (nhiều người bệnh gút lớn tuổi).
USER_CSS = """<style>
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li { font-size: 1.06rem; line-height: 1.7; }
[data-testid="stChatInput"] textarea { font-size: 1.05rem; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size: .97rem; }
[class*="st-key-example_"] button p { font-size: 1.02rem; }
</style>"""

# Trang đăng nhập / tạo tài khoản: biểu mẫu vài ô nhập, để hẹp như trước (trang chat thì giãn rộng, xem CSS).
AUTH_CSS = """<style>
[data-testid="stMainBlockContainer"] { max-width: calc(640px + 6rem); }
</style>"""

# Bộ chọn dựa trên data-testid / aria-label của Streamlit 1.65 và lớp st-key-<key> của container có key.
CSS = """<style>
@keyframes gout-in { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
@keyframes gout-float { 0%, 100% { transform: translateY(0) rotate(-4deg); }
  50% { transform: translateY(-7px) rotate(4deg); } }
@keyframes gout-pulse { 0% { box-shadow: 0 0 0 0 var(--gout-pulse); } 70% { box-shadow: 0 0 0 9px transparent; }
  100% { box-shadow: 0 0 0 0 transparent; } }
@keyframes gout-glow { 0%, 100% { box-shadow: 0 8px 22px -10px rgba(220, 38, 38, .55); }
  50% { box-shadow: 0 8px 34px -4px rgba(220, 38, 38, .75); } }
@keyframes gout-bounce { 0%, 80%, 100% { transform: translateY(0); opacity: .4; }
  40% { transform: translateY(-6px); opacity: 1; } }
@keyframes gout-shine { from { background-position: 200% 0; } to { background-position: -200% 0; } }
@keyframes gout-ring { 0%, 50%, 100% { transform: rotate(0); } 10%, 30% { transform: rotate(-14deg); }
  20%, 40% { transform: rotate(14deg); } }

[data-testid="stMainBlockContainer"] { padding-top: 4.4rem; }

/* ----- bố cục: trang chạy layout="wide"; nội dung và ô nhập ghim ở đáy rộng tối đa 1200px, canh giữa (màn rất rộng
   thì dòng chữ không dài quá, màn laptop thì dùng hết bề ngang). Điện thoại giữ lề mặc định của Streamlit. ----- */
[data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] { max-width: calc(1200px + 6rem);
  margin-left: auto; margin-right: auto; }
@media (min-width: 641px) {
  [data-testid="stMainBlockContainer"], [data-testid="stBottomBlockContainer"] { padding-left: 3rem;
    padding-right: 3rem; }
}

/* ----- banner đầu trang ----- */
.gout-hero { position: relative; overflow: hidden; border-radius: 22px; padding: 24px 28px 22px; color: #fff;
  background: radial-gradient(circle at 88% 12%, rgba(255, 255, 255, .20) 0, rgba(255, 255, 255, 0) 40%),
              linear-gradient(135deg, #134e4a 0%, #0f766e 48%, #0d9488 100%);
  box-shadow: 0 18px 36px -18px rgba(15, 118, 110, .7); animation: gout-in .5s ease-out both; }
.gout-hero::before, .gout-hero::after { content: ""; position: absolute; border-radius: 50%;
  background: rgba(255, 255, 255, .07); pointer-events: none; }
.gout-hero::before { width: 260px; height: 260px; right: -80px; top: -120px; }
.gout-hero::after { width: 170px; height: 170px; right: 140px; bottom: -120px; }
.gout-hero-icon { position: absolute; right: 30px; top: 20px; font-size: 3.2rem; line-height: 1;
  animation: gout-float 4.5s ease-in-out infinite; filter: drop-shadow(0 8px 12px rgba(0, 0, 0, .25)); }
.gout-hero-title { font-size: 1.9rem; font-weight: 700; line-height: 1.2; letter-spacing: -.01em;
  margin: 0 92px 14px 0; }
.gout-hero-chips { position: relative; z-index: 1; display: flex; flex-wrap: wrap; gap: 8px; }
.gout-hero-chips span { padding: 5px 12px; border-radius: 999px; font-size: .84rem; white-space: nowrap;
  background: rgba(255, 255, 255, .15); border: 1px solid rgba(255, 255, 255, .28); }
.gout-hero-compact { padding: 13px 20px; border-radius: 16px; }
.gout-hero-compact::after { display: none; }
.gout-hero-compact .gout-hero-title { font-size: 1.12rem; margin: 0; display: flex; align-items: center; gap: 10px; }
.gout-hero-mini { display: inline-block; animation: gout-float 4.5s ease-in-out infinite; }
.gout-hero-sub { position: relative; z-index: 1; margin: -6px 92px 0 0; font-size: 1.05rem; line-height: 1.55;
  opacity: .92; }
.gout-note { display: flex; gap: 8px; align-items: flex-start; margin: 12px 4px 4px; font-size: .97rem;
  line-height: 1.55; opacity: .85; }
.gout-demo { margin: 8px 4px 0; padding: 8px 12px; border-radius: 12px; font-size: .95rem;
  background: rgba(245, 158, 11, .13); border: 1px solid rgba(245, 158, 11, .45); }

.gout-sos { padding: 12px 14px; border-radius: 14px; margin: .4rem 0 .9rem; font-size: 1rem; line-height: 1.5;
  background: rgba(239, 68, 68, .09); border: 1px solid rgba(239, 68, 68, .35); }
.gout-sos ul { margin: 6px 0 10px; padding-left: 1.1rem; }
.gout-sos li { margin: 2px 0; }
a.gout-call.gout-call-block { display: block; text-align: center; background: #dc2626; color: #fff; }
a.gout-call.gout-call-block:hover { color: #fff; background: #b91c1c; transform: none; }
.gout-account { display: flex; align-items: center; gap: 10px; margin-bottom: .6rem; }
/* gợi ý phím tắt tiếng Anh của Streamlit ("Press Enter to submit form") */
[data-testid="InputInstructions"] { display: none; }
.gout-account span { font-size: 1.3rem; }
.gout-account b { display: block; line-height: 1.3; }
.gout-account small { display: block; font-size: .88rem; opacity: .8; }
.gout-save { padding: 12px 14px; border-radius: 14px; margin: .2rem 0 .5rem; font-size: 1rem; line-height: 1.5;
  background: rgba(13, 148, 136, .08); border: 1px solid rgba(13, 148, 136, .3); }
.gout-save b, .gout-save span { display: block; }
.gout-save span { opacity: .8; margin-top: 2px; }
.gout-group { font-size: .85rem; font-weight: 600; letter-spacing: .02em; opacity: .7; margin: .7rem 0 .35rem 4px; }

/* ----- danh sách cuộc trò chuyện ở thanh bên: một dòng một cuộc, chữ dài thì cắt "…" ----- */
.st-key-conv-list { gap: 2px; }
.st-key-conv-list [data-testid="stHorizontalBlock"] { gap: 0; align-items: center; }
.st-key-conv-list :is([class*="st-key-conv_open_"], [class*="st-key-conv_cur_"]) button { justify-content: flex-start;
  text-align: left; min-height: 2.1rem; padding: 3px 10px; border-radius: 10px; }
.st-key-conv-list :is([class*="st-key-conv_open_"], [class*="st-key-conv_cur_"]) button > div,
.st-key-conv-list :is([class*="st-key-conv_open_"], [class*="st-key-conv_cur_"]) button > div span {
  justify-content: flex-start; min-width: 0; max-width: 100%; overflow: hidden; }
.st-key-conv-list :is([class*="st-key-conv_open_"], [class*="st-key-conv_cur_"]) button > div { width: 100%; }
.st-key-conv-list :is([class*="st-key-conv_open_"], [class*="st-key-conv_cur_"]) button p { text-align: left;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.st-key-conv-list [class*="st-key-conv_open_"] button:hover { background: rgba(13, 148, 136, .10); }
.st-key-conv-list [class*="st-key-conv_cur_"] button { background: rgba(13, 148, 136, .16); font-weight: 600; }
.st-key-conv-list [data-testid="stPopoverButton"] { padding: 4px; }
.st-key-conv-list [data-testid="stPopoverButton"] div[aria-hidden="true"] { display: none; }   /* mũi tên ⌄ */

.gout-mode { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: .8rem; font-weight: 600;
  margin-bottom: .8rem; background: rgba(124, 58, 237, .14); border: 1px solid rgba(124, 58, 237, .4); }

/* ----- lưới thẻ gợi ý: theo bề ngang khung chứa (container query), không theo cửa sổ, vì thanh bên có thể đóng mở:
   rộng thì 4 thẻ một hàng, vừa thì 2 x 2, hẹp thì 1 cột ----- */
.st-key-examples { width: 100%; container-type: inline-size; }
.st-key-example-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; }
@container (min-width: 1080px) { .st-key-example-grid { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
@container (max-width: 520px) { .st-key-example-grid { grid-template-columns: minmax(0, 1fr); } }
.st-key-example-grid > div, .st-key-example-grid .stButton, .st-key-example-grid button { height: 100%; }

/* ----- nút gợi ý ở màn hình đầu: cả nút là một thẻ ----- */
[class*="st-key-example_"] button { justify-content: flex-start; align-items: center; gap: 12px; text-align: left;
  min-height: 84px; padding: 12px 16px; border-radius: 16px; transition: transform .18s ease, box-shadow .18s ease;
  animation: gout-in .45s ease-out both; }
[class*="st-key-example_"] button:hover:not(:disabled) { transform: translateY(-3px);
  box-shadow: 0 14px 28px -16px rgba(13, 148, 136, .75); }
[class*="st-key-example_"] button > div, [class*="st-key-example_"] button > div > span { width: 100%;
  justify-content: flex-start; }
[class*="st-key-example_"] button > div > span { gap: 12px; }
[class*="st-key-example_"] button span:has(> [data-testid="stIconMaterial"]) { width: auto; height: auto; }
[class*="st-key-example_"] button [data-testid="stMarkdownContainer"] { flex: 1 1 0; min-width: 0; }
[class*="st-key-example_"] button p { margin: 0; line-height: 1.45; }
[class*="st-key-example_"] button [data-testid="stIconMaterial"] { width: 40px; height: 40px; flex: none;
  border-radius: 12px; display: inline-flex; align-items: center; justify-content: center; font-size: 1.35rem;
  color: #0d9488; background: rgba(20, 184, 166, .14); }
[class*="st-key-example_red_"] button [data-testid="stIconMaterial"] { color: #dc2626;
  background: rgba(239, 68, 68, .14); }

/* ô nhập ở giữa màn hình đầu (hỏi xong câu đầu thì ô nhập xuống đáy trang như thường) */
.st-key-start-input [data-testid="stChatInput"] { box-shadow: 0 16px 34px -22px rgba(13, 148, 136, .9); }

/* ----- bong bóng chat ----- */
[data-testid="stChatMessage"] { background: transparent; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { flex-direction: row-reverse; }
[aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] { width: fit-content;
  max-width: min(88%, 760px); margin-left: auto; padding: 10px 16px; border-radius: 18px 18px 4px 18px; color: #fff;
  background: linear-gradient(135deg, #115e59, #0f766e); box-shadow: 0 8px 18px -12px rgba(15, 118, 110, .9); }
[aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] * { color: #fff; }
[aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] p:last-child { margin-bottom: 0; }

/* ----- đang soạn câu trả lời ----- */
.gout-waiting { display: flex; align-items: center; gap: 12px; padding: 6px 0; }
.gout-typing { display: inline-flex; gap: 5px; padding: 10px 14px; border-radius: 16px;
  background: rgba(20, 184, 166, .14); }
.gout-typing span { width: 8px; height: 8px; border-radius: 50%; background: #14b8a6;
  animation: gout-bounce 1.2s ease-in-out infinite; }
.gout-typing span:nth-child(2) { animation-delay: .15s; } .gout-typing span:nth-child(3) { animation-delay: .3s; }
.gout-shimmer { font-size: 1rem; background: linear-gradient(90deg, currentColor 40%, #14b8a6 50%, currentColor 60%);
  background-size: 200% 100%; -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
  animation: gout-shine 2.2s linear infinite; opacity: .85; }

/* ----- cảnh báo của lớp an toàn ----- */
.gout-alert { display: flex; align-items: center; gap: 14px; padding: 14px 16px; margin: 2px 0 12px;
  border-radius: 16px; animation: gout-in .4s ease-out both; }
.gout-alert-icon { font-size: 1.75rem; line-height: 1; flex: none; }
.gout-alert-text { flex: 1; display: flex; flex-direction: column; gap: 2px; line-height: 1.45; }
.gout-alert-text b { font-size: 1.03rem; }
.gout-alert-error { color: #fff; background: linear-gradient(135deg, #dc2626, #b91c1c);
  animation: gout-in .4s ease-out both, gout-glow 2.4s ease-in-out infinite; }
.gout-alert-error .gout-alert-icon { animation: gout-ring 2.4s ease-in-out infinite; }
.gout-alert-warning { background: rgba(245, 158, 11, .13); border: 1px solid rgba(245, 158, 11, .45);
  border-left: 5px solid #f59e0b; }
a.gout-call { flex: none; padding: 8px 16px; border-radius: 999px; background: #fff; color: #b91c1c;
  font-weight: 700; text-decoration: none; white-space: nowrap; box-shadow: 0 4px 12px rgba(0, 0, 0, .18);
  transition: transform .15s ease; }
a.gout-call:hover { transform: scale(1.05); color: #991b1b; text-decoration: none; }

/* ----- thanh bên ----- */
.gout-brand { display: flex; align-items: center; gap: 12px; font-weight: 700; font-size: 1.12rem; line-height: 1.25; }
.gout-brand small { display: block; font-weight: 400; font-size: .88rem; opacity: .8; }
.gout-logo { width: 42px; height: 42px; flex: none; border-radius: 13px; display: inline-flex; align-items: center;
  justify-content: center; font-size: 1.35rem; background: linear-gradient(135deg, #0f766e, #14b8a6);
  box-shadow: 0 8px 18px -10px rgba(15, 118, 110, .9); }
.gout-status { display: flex; align-items: center; gap: 12px; padding: 11px 14px; border-radius: 14px;
  border: 1px solid; margin-bottom: .9rem; }
.gout-status b { display: block; line-height: 1.3; }
.gout-status small { display: block; font-size: .78rem; opacity: .75; }
.gout-dot { width: 11px; height: 11px; flex: none; border-radius: 50%; animation: gout-pulse 2s ease-out infinite; }
.gout-status-ok { background: rgba(16, 185, 129, .12); border-color: rgba(16, 185, 129, .4); }
.gout-status-ok .gout-dot { background: #10b981; --gout-pulse: rgba(16, 185, 129, .6); }
.gout-status-wait { background: rgba(245, 158, 11, .12); border-color: rgba(245, 158, 11, .45); }
.gout-status-wait .gout-dot { background: #f59e0b; --gout-pulse: rgba(245, 158, 11, .6); }
.gout-status-err { background: rgba(239, 68, 68, .12); border-color: rgba(239, 68, 68, .45); }
.gout-status-err .gout-dot { background: #ef4444; --gout-pulse: rgba(239, 68, 68, .6); }
.gout-stats { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: .9rem; }
.gout-stats div { padding: 8px 12px; border-radius: 12px; background: rgba(20, 184, 166, .10);
  border: 1px solid rgba(20, 184, 166, .28); animation: gout-in .35s ease-out both; }
.gout-stats b { display: block; font-size: 1.35rem; line-height: 1.2; }
.gout-stats span { font-size: .78rem; opacity: .75; }

@media (max-width: 640px) {
  .gout-hero { padding: 18px 18px 16px; border-radius: 18px; }
  .gout-hero-icon { font-size: 2.2rem; right: 16px; top: 14px; }
  .gout-hero-title { font-size: 1.35rem; margin-right: 50px; }
  .gout-hero-sub { margin-right: 0; font-size: .95rem; }
  .gout-hero-chips span { font-size: .78rem; padding: 4px 10px; }
  [class*="st-key-example_"] button { min-height: 0; }
  .gout-alert { flex-wrap: wrap; }
  [aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] { max-width: 100%; }
}
@media (prefers-reduced-motion: reduce) {
  .gout-hero, .gout-hero-icon, .gout-hero-mini, .gout-alert, .gout-alert-icon, .gout-dot, .gout-typing span,
  .gout-shimmer, .gout-stats div, [class*="st-key-example_"] button { animation: none !important; }
}
</style>"""
