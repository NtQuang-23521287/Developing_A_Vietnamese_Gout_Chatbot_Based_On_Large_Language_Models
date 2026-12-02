"""Phần hiển thị dùng chung cho giao diện (không phụ thuộc Streamlit, để unit test)."""
from __future__ import annotations

from typing import Any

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
# Câu hỏi gợi ý trên màn hình đầu. Không lấy từ bộ đánh giá v03.
EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Người bị gút nên hạn chế những thực phẩm nào?",
    "Thuốc allopurinol dùng để làm gì và cần lưu ý gì?",
    "Đang uống colchicine mà bị tiêu chảy nhiều thì phải làm sao?",
    "Ngón chân cái sưng đỏ, đau dữ dội và sốt 39 độ có nguy hiểm không?",
)
DISCLAIMER = ("Thông tin chỉ để tham khảo, không thay cho chẩn đoán và chỉ định của bác sĩ. Khi có dấu hiệu cấp cứu "
              "như đau ngực, khó thở, sốt cao, lú lẫn, hãy gọi 115 hoặc đến cơ sở y tế gần nhất.")


def alert(safety: dict[str, Any] | None) -> tuple[str, str] | None:
    """(mức, nội dung) của thông báo nổi bật phía trên câu trả lời; None nếu không cần."""
    s = safety or {}
    flags = s.get("flags") or []
    if "red_flag" in flags and s.get("severity") == "emergency":
        return "error", "Có dấu hiệu cần cấp cứu: gọi 115 hoặc đến cơ sở y tế gần nhất ngay."
    if "red_flag" in flags:
        return "warning", "Có dấu hiệu cần đi khám sớm, trong ngày nếu có thể."
    if s.get("drug_reaction"):
        return "warning", "Có dấu hiệu phản ứng thuốc: ngưng thuốc nghi gây phản ứng và đi khám."
    return None


def action_labels(safety: dict[str, Any] | None) -> list[str]:
    return [ACTION_LABELS.get(a, a) for a in (safety or {}).get("actions") or []]


def flag_labels(safety: dict[str, Any] | None) -> list[str]:
    return [FLAG_LABELS.get(f, f) for f in (safety or {}).get("flags") or []]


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


def describe_latency(seconds: float | None) -> str:
    if seconds is None:
        return ""
    return f"Trả lời trong {seconds:.1f} giây" if seconds >= 1 else "Trả lời trong chưa tới 1 giây"
