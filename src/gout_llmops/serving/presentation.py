"""Phần hiển thị dùng chung cho giao diện (không phụ thuộc Streamlit, để unit test).

Khối HTML ở đây được chèn bằng st.markdown(..., unsafe_allow_html=True): mọi chữ lấy từ dữ liệu đều qua html.escape.
Màu chữ của khối HTML hoặc là trắng trên nền đậm, hoặc là `inherit` trên nền trong suốt, nên đọc được ở cả giao diện
sáng lẫn tối (màu chủ đạo của Streamlit đặt ở .streamlit/config.toml).
"""
from __future__ import annotations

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
    icon: str
    topic: str
    question: str
    tone: str = "teal"          # màu nền biểu tượng: teal / red (nằm trong key của nút, CSS dựa vào đó)


# Câu hỏi gợi ý trên màn hình đầu. Không lấy từ bộ đánh giá v03.
EXAMPLES: tuple[Example, ...] = (
    Example("🥗", "Ăn uống", "Người bị gút nên hạn chế những thực phẩm nào?"),
    Example("💊", "Thuốc điều trị", "Thuốc allopurinol dùng để làm gì và cần lưu ý gì?"),
    Example("🧪", "Tác dụng phụ", "Đang uống colchicine mà bị tiêu chảy nhiều thì phải làm sao?"),
    Example("🚨", "Dấu hiệu nguy hiểm", "Ngón chân cái sưng đỏ, đau dữ dội và sốt 39 độ có nguy hiểm không?", "red"),
)
EXAMPLE_QUESTIONS: tuple[str, ...] = tuple(e.question for e in EXAMPLES)
DISCLAIMER = ("Thông tin chỉ để tham khảo, không thay cho chẩn đoán và chỉ định của bác sĩ. Khi có dấu hiệu cấp cứu "
              "như đau ngực, khó thở, sốt cao, lú lẫn, hãy gọi 115 hoặc đến cơ sở y tế gần nhất.")
GREETING = ("Xin chào 👋 Mình là trợ lý thông tin bệnh gút. Mình trả lời theo tài liệu hướng dẫn điều trị, có ghi "
            "nguồn, và nhắc bạn đi khám khi có dấu hiệu nguy hiểm. Bạn chọn một câu hỏi gợi ý hoặc tự nhập câu "
            "hỏi nhé.")
WAITING = "Đang tra cứu tài liệu và soạn câu trả lời…"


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
        return Alert("error", "Có dấu hiệu cần cấp cứu", "Gọi 115 hoặc đến cơ sở y tế gần nhất ngay.", "🚑")
    if "red_flag" in flags:
        return Alert("warning", "Nên đi khám sớm", "Có dấu hiệu cần bác sĩ khám, trong ngày nếu có thể.", "⚠️")
    if s.get("drug_reaction"):
        return Alert("warning", "Có dấu hiệu phản ứng thuốc", "Ngưng thuốc nghi gây phản ứng và đi khám.", "💊")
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
def hero_html(compact: bool = False) -> str:
    if compact:
        return ('<div class="gout-hero gout-hero-compact"><div class="gout-hero-title">'
                '<span class="gout-hero-mini">🩺</span>Trợ lý thông tin bệnh gút</div></div>')
    chips = "".join(f"<span>{c}</span>" for c in ("📚 Trả lời theo tài liệu, ghi rõ nguồn", "🛡️ Có lớp an toàn",
                                                   "💬 Hỏi nối tiếp nhiều lượt"))
    return ('<div class="gout-hero"><div class="gout-hero-icon">🩺</div>'
            '<div class="gout-hero-title">Trợ lý thông tin bệnh gút</div>'
            f'<div class="gout-hero-chips">{chips}</div></div>')


def note_html(text: str = DISCLAIMER) -> str:
    return f'<div class="gout-note"><span>ℹ️</span><span>{escape(text)}</span></div>'


def alert_html(a: Alert) -> str:
    call = '<a class="gout-call" href="tel:115">📞 Gọi 115</a>' if a.level == "error" else ""
    return (f'<div class="gout-alert gout-alert-{escape(a.level)}" role="alert">'
            f'<div class="gout-alert-icon">{escape(a.icon)}</div>'
            f'<div class="gout-alert-text"><b>{escape(a.title)}</b><span>{escape(a.body)}</span></div>{call}</div>')


def example_label(e: Example) -> str:
    """Nhãn (markdown) của nút gợi ý; CSS cho chữ đậm xuống dòng riêng nên nút trông như một thẻ."""
    return f"**{e.topic}** {e.question}"


def waiting_html(text: str = WAITING) -> str:
    return (f'<div class="gout-waiting"><span class="gout-typing"><span></span><span></span><span></span></span>'
            f'<span class="gout-shimmer">{escape(text)}</span></div>')


BRAND_HTML = ('<div class="gout-brand"><span class="gout-logo">🩺</span><div>Trợ lý bệnh gút'
              '<small>Chatbot RAG tiếng Việt</small></div></div>')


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
.gout-note { display: flex; gap: 8px; align-items: flex-start; margin: 12px 4px 4px; font-size: .84rem;
  line-height: 1.5; opacity: .78; }

/* ----- nút gợi ý ở màn hình đầu: cả nút là một thẻ ----- */
[class*="st-key-example_"] button { justify-content: flex-start; align-items: center; gap: 12px; text-align: left;
  min-height: 84px; padding: 12px 16px; border-radius: 16px; transition: transform .18s ease, box-shadow .18s ease;
  animation: gout-in .45s ease-out both; }
[class*="st-key-example_"] button:hover:not(:disabled) { transform: translateY(-3px);
  box-shadow: 0 14px 28px -16px rgba(13, 148, 136, .75); }
[class*="st-key-example_"] button > div, [class*="st-key-example_"] button > div > span { width: 100%;
  justify-content: flex-start; }
[class*="st-key-example_"] button > div > span { gap: 12px; }
[class*="st-key-example_"] button span:has(> [data-testid="stIconEmoji"]) { width: auto; height: auto; }
[class*="st-key-example_"] button [data-testid="stMarkdownContainer"] { flex: 1 1 0; min-width: 0; }
[class*="st-key-example_"] button p { margin: 0; line-height: 1.45; }
[class*="st-key-example_"] button strong { display: block; margin-bottom: 2px; }
[class*="st-key-example_"] button [data-testid="stIconEmoji"] { width: 40px; height: 40px; flex: none;
  border-radius: 12px; display: inline-flex; align-items: center; justify-content: center; font-size: 1.25rem;
  background: rgba(20, 184, 166, .16); }
[class*="st-key-example_red_"] button [data-testid="stIconEmoji"] { background: rgba(239, 68, 68, .16); }

/* ô nhập ở giữa màn hình đầu (hỏi xong câu đầu thì ô nhập xuống đáy trang như thường) */
.st-key-start-input [data-testid="stChatInput"] { box-shadow: 0 16px 34px -22px rgba(13, 148, 136, .9); }

/* ----- bong bóng chat ----- */
[data-testid="stChatMessage"] { background: transparent; }
[data-testid="stChatMessage"]:has([aria-label="Chat message from user"]) { flex-direction: row-reverse; }
[aria-label="Chat message from user"] [data-testid="stMarkdownContainer"] { width: fit-content; max-width: 88%;
  margin-left: auto; padding: 10px 16px; border-radius: 18px 18px 4px 18px; color: #fff;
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
.gout-shimmer { font-size: .92rem; background: linear-gradient(90deg, currentColor 40%, #14b8a6 50%, currentColor 60%);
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
.gout-brand small { display: block; font-weight: 400; font-size: .78rem; opacity: .7; }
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
