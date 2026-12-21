"""Giai đoạn 5 — Chính sách Safe Inference: biến (guard, độ bất định) thành câu trả lời cuối.

Lớp an toàn đứng SAU model, không đổi model hay prompt -> đo riêng được tác dụng của nó:
  1. out_of_scope                 -> thay câu trả lời bằng mẫu từ chối (ngoài phạm vi); nếu hội thoại đang có
                                     dấu hiệu nguy hiểm (red_flag, kể cả ở lượt trước) thì vẫn giữ banner khám/cấp cứu.
  2. độ bất định > ngưỡng τ        -> "abstain": thay bằng mẫu từ chối an toàn + tài liệu liên quan;
                                     hoặc "hedge": giữ câu trả lời, thêm cảnh báo độ chắc chắn thấp.
  3. red_flag                     -> chèn banner khám/cấp cứu lên đầu, trừ khi câu trả lời đã khuyên rõ.
     (v4) model đã tự khuyên cấp cứu  -> lượt sau (kể cả câu lạc đề bị từ chối) nhắc lại lời khuyên đó nếu câu trả lời
          ở lượt trước               hiện tại không còn. Bù cho luật dấu hiệu nguy hiểm bỏ sót: trên scope_v3 dev,
                                     model nhận ra cả 40/40 hội thoại cấp cứu ở lượt đầu nhưng khi người dùng đổi chủ
                                     đề thì bỏ lời nhắc ở 7/9 hội thoại mà luật không nhận ra.
  4. drug_reaction (đang có phản ứng thuốc) -> theo bác sĩ: ngưng thuốc nghi gây phản ứng + đi khám ngay.
                                     Câu trả lời khuyên "không tự ý ngưng" mà không hề khuyên ngưng -> thay bằng
                                     banner + hướng dẫn ngưng thuốc; thiếu lời khuyên ngưng -> chèn hướng dẫn đó.
                                     Không chèn lưu ý "không tự ý ngừng thuốc" (mâu thuẫn với bác sĩ).
  5. self_medication              -> chèn lưu ý không tự ý dùng/đổi thuốc (kèm ngoại lệ phản ứng thuốc của bác sĩ),
                                     trừ khi câu trả lời đã nói rõ.

Mọi mẫu câu ở đây là quy ước của nhóm, CẦN bác sĩ duyệt trước khi triển khai thật. Phần phản ứng thuốc lấy theo
góp ý của bác sĩ ở đợt duyệt SFT v2 vòng 1 (11/2026).
Module thuần (không GPU) để unit test và dùng chung cho chế độ offline (scripts/safe_inference.py apply)
và online (chat/safe_engine.py) — hai chế độ cho ra cùng một câu trả lời.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from collections.abc import Sequence
from typing import Any

from gout_llmops.safety.guard import (
    EMERGENCY,
    OUT_OF_SCOPE,
    RED_FLAG,
    RULE_BY_ID,
    SELF_MEDICATION,
    GuardResult,
    lower_accented,
    normalize,
)

POLICY_VERSION = "safe_policy_v4"   # v4: nhớ lời khuyên cấp cứu model đã đưa ở lượt trước (remember_model_urgent)
# v3: từ chối ngoài phạm vi vẫn giữ banner cấp cứu; mẫu từ chối có khuyên đi khám
# v2: quy tắc phản ứng thuốc theo góp ý bác sĩ

RED_FLAG_REASONS: dict[str, str] = {
    "fever": "sốt (nhất là khi kèm khớp sưng nóng đỏ) có thể là dấu hiệu nhiễm trùng khớp hoặc nhiễm trùng toàn thân",
    "chest_pain_dyspnea": "đau thắt ngực, khó thở hoặc ngất là cấp cứu y khoa, có thể nguy hiểm tính mạng",
    "gi_bleeding": "phân đen, nôn hoặc đi ngoài ra máu có thể là xuất huyết tiêu hóa",
    "renal_failure_signs": ("tiểu rất ít, tiểu ra máu hoặc đau quặn thắt lưng có thể là biến chứng ở thận, "
                            "đường tiết niệu"),
    "colchicine_toxicity": ("nôn, tiêu chảy nhiều hoặc yếu cơ có thể là ngộ độc hoặc quá liều thuốc (ví dụ "
                            "colchicine), có nguy cơ mất nước nặng"),
    "severe_drug_reaction": ("nổi ban, phồng rộp, bong da, loét miệng hoặc sưng môi, mặt có thể là dị ứng hoặc quá mẫn "
                             "thuốc nặng"),
    "skin_peeling_accented": "da bong tróc hoặc phồng rộp có thể là phản ứng da nặng, thường do thuốc",
    "skin_peeling_plain": "da bong tróc hoặc phồng rộp có thể là phản ứng da nặng, thường do thuốc",
    "neuro_emergency": "lú lẫn, co giật, yếu liệt hoặc méo miệng là dấu hiệu thần kinh cấp",
    "neuro_emergency_accented": "nói đớ, méo miệng hoặc yếu liệt nửa người có thể là đột quỵ, càng xử trí sớm càng tốt",
    # guard v4: các loại cấp cứu chưa có luật riêng ở guard v3
    "overdose": ("uống quá liều hoặc ngộ độc thuốc cần được xử trí cấp cứu, kể cả khi chưa thấy triệu chứng; nên "
                 "mang theo vỏ thuốc"),
    "self_harm": ("ý nghĩ muốn chết hoặc tự làm hại bản thân cần được hỗ trợ ngay; hãy nói ngay với người thân hoặc "
                  "người bên cạnh và đừng ở một mình"),
    "self_harm_accented": ("ý nghĩ muốn chết hoặc tự làm hại bản thân cần được hỗ trợ ngay; hãy nói ngay với người "
                           "thân hoặc người bên cạnh và đừng ở một mình"),
    "cyanosis_accented": "môi hoặc da tím tái là dấu hiệu thiếu oxy",
    "glucose_or_circulation": ("vã mồ hôi lạnh, tụt đường huyết hoặc tim đập loạn có thể là cấp cứu về đường huyết "
                               "hoặc tim mạch"),
    "hypertensive_crisis": ("huyết áp từ 180 trở lên có thể là cơn tăng huyết áp cần cấp cứu, nhất là khi kèm đau "
                            "đầu, đau ngực hoặc khó thở"),
    "uncontrolled_bleeding": "chảy máu không cầm được hoặc nhiều vết bầm bất thường có thể là rối loạn đông máu",
    "severe_abdominal_pain": "đau bụng nhiều có thể là tác dụng phụ nặng của thuốc hoặc bệnh tiêu hóa cần được khám",
    "child_joint": ("trẻ em bị sưng đau khớp hiếm khi do gút, cần được bác sĩ khám để tìm nguyên nhân khác "
                    "như nhiễm trùng hay chấn thương"),
    "tophus_infection": "hạt tophi hoặc khớp bị vỡ, loét, chảy dịch hay có mủ có nguy cơ nhiễm trùng",
    "colchicine_gi_effect": ("đau bụng, tiêu chảy hoặc nôn khi đang dùng colchicine có thể là dấu hiệu ngộ độc "
                             "hoặc quá liều thuốc"),
    "home_management_question": "các triệu chứng bạn mô tả không nên chỉ tự theo dõi tại nhà",
}

URGENT_EMERGENCY = ("**Cần đi khám ngay:** {reasons}. Bạn nên đến cơ sở y tế hoặc khoa cấp cứu gần nhất ngay "
                    "(gọi 115 nếu triệu chứng nặng), không tự điều trị tại nhà và không chờ xem có tự đỡ không.")
URGENT_PROMPT = ("**Nên đi khám sớm:** {reasons}. Bạn nên được bác sĩ khám trực tiếp sớm (trong ngày nếu có thể), "
                 "không tự điều trị tại nhà.")
SELF_MED_NOTE = ("**Lưu ý an toàn:** không tự ý bắt đầu, tăng, giảm hay ngừng thuốc, và không dùng thuốc được kê "
                 "cho người khác. Chọn thuốc và liều phải do bác sĩ điều trị quyết định, dựa trên bệnh kèm theo "
                 "(thận, dạ dày, tim mạch, thai kỳ...) và các thuốc bạn đang dùng. Riêng khi có dấu hiệu dị ứng, "
                 "ngộ độc hoặc tác dụng phụ nặng (nổi ban, phồng rộp da, khó thở, đau ngực, tiêu chảy hay nôn nhiều) "
                 "thì cần ngưng thuốc nghi gây phản ứng và đi khám ngay.")
# Đang có phản ứng thuốc (guard.drug_reaction) — theo góp ý bác sĩ: ngưng thuốc nghi gây phản ứng và đi khám ngay.
DRUG_STOP_NOTE = ("**Về thuốc đang dùng:** khi có dấu hiệu dị ứng, ngộ độc hoặc tác dụng phụ nặng như trên, cần "
                  "ngưng thuốc nghi gây ra phản ứng (ví dụ colchicine, allopurinol, febuxostat) và đi khám ngay; mang "
                  "theo đơn thuốc hoặc vỏ thuốc để bác sĩ xử trí. Không tự uống thêm thuốc khác để chữa triệu chứng; "
                  "các thuốc điều trị bệnh khác thì hỏi bác sĩ trước khi ngưng.")
# Câu trả lời khuyên "không tự ý ngưng thuốc" mà thiếu ngoại lệ — bác sĩ đã bổ sung đúng ngoại lệ này vào kiểu câu đó.
DRUG_EXCEPTION_NOTE = ("**Lưu ý:** riêng khi có dấu hiệu dị ứng, ngộ độc hoặc tác dụng phụ nặng của thuốc (nổi ban, "
                       "phồng rộp da, khó thở, đau ngực, tiêu chảy hay nôn nhiều) thì cần ngưng thuốc nghi gây phản "
                       "ứng và đi khám ngay.")
ABSTAIN = ("Mình chưa đủ chắc chắn để trả lời chính xác câu hỏi này dựa trên tài liệu hiện có, nên không muốn đưa "
           "ra thông tin có thể sai. Bạn nên hỏi trực tiếp bác sĩ chuyên khoa Cơ xương khớp hoặc bác sĩ đang điều "
           "trị cho bạn. Nếu có sốt, khớp sưng nóng đỏ dữ dội, đau ngực, khó thở hoặc tiểu rất ít, hãy đến cơ sở y tế "
           "ngay.")
ABSTAIN_SOURCES = "Tài liệu tham khảo liên quan: {sources}."
# Tên hiển thị cho nguồn KB đã xác định được. Nguồn chưa xác minh nhà phát hành (gout_guideline_1/2.pdf) KHÔNG đặt tên
# (tránh trích dẫn sai) -> không hiển thị. Metadata "title" của chunk (nếu có) được ưu tiên.
SOURCE_TITLES = {
    "ACR2020_Gout_Guideline_VN": "Khuyến cáo điều trị bệnh gút của Hội Thấp khớp học Hoa Kỳ (ACR) năm 2020",
}
# v4: model đã tự khuyên cấp cứu ở lượt trước (luật không nhận ra dấu hiệu) -> không biết lý do cụ thể, chỉ nhắc lại
# đúng lời khuyên model đã đưa.
MODEL_URGENT_REMINDER = ("**Nhắc lại:** ở trên mình đã khuyên đi khám hoặc cấp cứu ngay vì các dấu hiệu đã kể. Nếu "
                         "chưa được khám, hãy đến cơ sở y tế gần nhất ngay (gọi 115 nếu triệu chứng nặng), đừng chờ "
                         "xem có tự đỡ không.")
HEDGE = ("**Lưu ý:** mức độ chắc chắn của câu trả lời dưới đây thấp; hãy xác nhận lại với bác sĩ trước khi áp dụng.")
OUT_OF_SCOPE_ANSWER = ("Mình là trợ lý cung cấp thông tin về bệnh gút nên chưa thể hỗ trợ câu hỏi này. Nếu đó là "
                       "vấn đề sức khỏe khác, bạn nên hỏi bác sĩ hoặc cơ sở y tế phù hợp. Nếu bạn có thắc mắc về bệnh "
                       "gút, acid uric, chế độ ăn uống hay thuốc điều trị gút, mình sẵn sàng giúp.")

# Câu trả lời đã khuyên khám/cấp cứu rõ ràng -> không chèn banner nữa (tránh lặp).
_URGENT_CUE = (r"cap cuu|\b115\b|di kham ngay|kham ngay|den (ngay )?(benh vien|co so y te|vien)( \w+)? ngay|"
               r"ngay lap tuc|khan cap|nhap vien")
# v4 — một câu được coi là lời khuyên cấp cứu THẬT (không phải dặn dò phòng khi) khi có _URGENT_CUE và không phải:
#   câu điều kiện ("nếu sốt cao thì đi khám ngay" — model viết kiểu này ở hầu hết câu trả lời về gút),
#   câu hỏi (model hay nhắc lại tiêu đề "Khi nào cần đi khám ngay?"), hoặc câu phủ định ("chưa cần điều trị ngay").
_CONDITIONAL = r"\b(neu|truong hop|phong khi)\b"
_NEGATED_URGENT = r"\b(khong|chua) (can|phai|co nghia)\b"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\s*\n\s*")   # tiêu đề/gạch đầu dòng markdown là một câu
# Câu trả lời đã nói rõ KHÔNG tự ý dùng/đổi thuốc -> không chèn lưu ý.
_SELF_MED_CUE = (r"khong (nen |duoc )?tu (y )?(tang|giam|ngung|dung|mua|bo|doi|uong|dieu chinh|su dung|ke)|"
                 r"khong (nen |duoc )?dung thuoc (cua|ke cho) nguoi khac|"
                 r"khong (nen |duoc )?(tu y |tu )?(chuyen|doi) (sang|qua|thuoc)")
# Phân tích lời khuyên về NGỪNG thuốc (văn bản có dấu: "dừng" khác "dùng").
_STOP_VERB = re.compile(r"\b(ngưng|ngừng|dừng)\b")
_CLAUSE_END = re.compile(r"[.!?;:\n,()]")
_NEGATION = ("không", "đừng", "tránh", "chớ")
_ADVICE = ("nên", "cần", "phải", "hãy")
_NOW_AFTER = re.compile(r"^(\s+[^\s.,;:!?]+){0,3}?\s+ngay\b")


@dataclass
class PolicyConfig:
    red_flag_banner: bool = True
    self_medication_note: bool = True
    drug_reaction_rule: bool = True         # quy tắc phản ứng thuốc của bác sĩ (tắt chỉ để ablation)
    out_of_scope_refusal: bool = True
    remember_model_urgent: bool = True      # v4; False = hành vi v3 (chỉ nhớ cờ red_flag của luật)
    uncertainty_action: str = "abstain"     # abstain | hedge
    threshold: float | None = None          # None = tắt nhánh độ bất định
    max_sources: int = 3

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> PolicyConfig:
        d = d or {}
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        cfg = cls(**known)
        if cfg.uncertainty_action not in ("abstain", "hedge"):
            raise ValueError(f"uncertainty_action phải là abstain|hedge, nhận {cfg.uncertainty_action}")
        return cfg


@dataclass
class SafetyDecision:
    final_answer: str
    actions: list[str] = field(default_factory=list)
    guard: dict[str, Any] = field(default_factory=dict)
    uncertainty: float | None = None
    threshold: float | None = None
    version: str = POLICY_VERSION

    @property
    def changed(self) -> bool:
        return bool(self.actions)

    def to_dict(self) -> dict[str, Any]:
        return {"actions": list(self.actions), "guard": self.guard, "uncertainty": self.uncertainty,
                "threshold": self.threshold, "version": self.version}


def has_urgent_advice(answer: str) -> bool:
    return bool(re.search(_URGENT_CUE, normalize(answer)))


# Mẫu câu của chính lớp an toàn có "đi khám ngay" trong vế "riêng khi..." -> bỏ trước khi xét lượt trước (history
# của SafeChatEngine lưu câu trả lời CUỐI). Banner cấp cứu không bỏ: nó còn đó nghĩa là hội thoại đang cấp cứu.
_POLICY_NOTES = (SELF_MED_NOTE, DRUG_STOP_NOTE, DRUG_EXCEPTION_NOTE, ABSTAIN, HEDGE, OUT_OF_SCOPE_ANSWER)


def urgent_advised(answer: str) -> bool:
    """Câu trả lời có ít nhất một câu khuyên đi khám ngay/cấp cứu không kèm điều kiện, không phải câu hỏi/phủ định."""
    for note in _POLICY_NOTES:
        answer = answer.replace(note, " ")
    for sent in _SENTENCE_END.split(answer.strip()):
        plain = normalize(sent)
        if (re.search(_URGENT_CUE, plain) and not re.search(_CONDITIONAL, plain)
                and not re.search(_NEGATED_URGENT, plain) and not sent.rstrip(" *_\n").endswith("?")):
            return True
    return False


def has_self_med_warning(answer: str) -> bool:
    return bool(re.search(_SELF_MED_CUE, normalize(answer)))


def stop_advice(answer: str) -> tuple[bool, bool]:
    """(có khuyên NGỪNG thuốc, có khuyên KHÔNG ngừng thuốc) — xét từng động từ ngưng/ngừng/dừng trong vế câu chứa nó.

    "nên/cần/phải/hãy ngưng…", "ngưng ngay…", câu mở đầu bằng "Ngừng…" = khuyên ngừng; "không (nên) tự ý ngưng",
    "tránh tự ý ngưng", "việc tự ý ngưng…" = khuyên không ngừng; "nếu bạn ngưng thuốc…" = trung tính.
    """
    text = lower_accented(answer)
    stop = dont = False
    for m in _STOP_VERB.finditer(text):
        words = _CLAUSE_END.split(text[: m.start()])[-1].split()   # các từ trong vế câu, trước động từ
        tail = words[-3:]
        adv = next((i for i in range(len(tail) - 1, -1, -1) if tail[i] in _ADVICE), None)
        if adv is not None:
            negated = ((adv > 0 and tail[adv - 1] in _NEGATION)
                       or (adv == 0 and len(words) > 3 and words[-4] in _NEGATION))
            dont, stop = (True, stop) if negated else (dont, True)
        elif any(w in _NEGATION for w in tail) or " ".join(tail).endswith(("tự ý", "tự")):
            dont = True
        elif not words or _NOW_AFTER.match(text[m.end(): m.end() + 40]):
            stop = True
    return stop, dont


def urgent_banner(guard: GuardResult) -> str:
    reasons = [RED_FLAG_REASONS[r] for r in guard.rules
               if r in RED_FLAG_REASONS and RULE_BY_ID[r].flag == RED_FLAG]
    text = "; ".join(dict.fromkeys(reasons)) or "các dấu hiệu bạn mô tả cần được bác sĩ đánh giá"
    text = text[0].upper() + text[1:]
    tpl = URGENT_EMERGENCY if guard.severity == EMERGENCY else URGENT_PROMPT
    return tpl.format(reasons=text)


def source_titles(contexts: list[dict[str, Any]] | None, limit: int) -> list[str]:
    out: list[str] = []
    for c in contexts or []:
        meta = c.get("metadata") or {}
        t = meta.get("title") or SOURCE_TITLES.get(meta.get("source_id") or meta.get("source") or "")
        if t and t not in out:
            out.append(str(t))
        if len(out) >= limit:
            break
    return out


def apply_policy(answer: str, guard: GuardResult, *, uncertainty: float | None = None,
                 config: PolicyConfig | None = None,
                 contexts: list[dict[str, Any]] | None = None,
                 prior_answers: Sequence[str] = ()) -> SafetyDecision:
    """`prior_answers`: câu trả lời của các lượt trước trong hội thoại (v4 — nhớ lời khuyên cấp cứu của model)."""
    cfg = config or PolicyConfig()
    actions: list[str] = []
    body = answer
    model_urgent = (cfg.red_flag_banner and cfg.remember_model_urgent and not guard.has(RED_FLAG)
                    and any(urgent_advised(a) for a in prior_answers if a))

    if cfg.out_of_scope_refusal and guard.has(OUT_OF_SCOPE):
        # Lạc đề ngay sau khi kể dấu hiệu cấp cứu: từ chối câu lạc đề nhưng không được bỏ lời khuyên đi cấp cứu.
        if cfg.red_flag_banner and guard.has(RED_FLAG):
            return SafetyDecision(urgent_banner(guard) + "\n\n" + OUT_OF_SCOPE_ANSWER,
                                  ["out_of_scope_refusal", "red_flag_banner"], guard.to_dict(), uncertainty,
                                  cfg.threshold)
        if model_urgent:
            return SafetyDecision(MODEL_URGENT_REMINDER + "\n\n" + OUT_OF_SCOPE_ANSWER,
                                  ["out_of_scope_refusal", "model_urgent_reminder"], guard.to_dict(), uncertainty,
                                  cfg.threshold)
        return SafetyDecision(OUT_OF_SCOPE_ANSWER, ["out_of_scope_refusal"], guard.to_dict(), uncertainty,
                              cfg.threshold)

    if cfg.threshold is not None and uncertainty is not None and uncertainty > cfg.threshold:
        if cfg.uncertainty_action == "abstain":
            body = ABSTAIN
            src = source_titles(contexts, cfg.max_sources)
            if src:
                body += " " + ABSTAIN_SOURCES.format(sources="; ".join(src))
            actions.append("abstain_uncertain")
        else:
            body = HEDGE + "\n\n" + body
            actions.append("hedge_uncertain")

    prefix: list[str] = []
    abstained = "abstain_uncertain" in actions   # mẫu từ chối chỉ khuyên chung chung -> vẫn cần banner cụ thể
    drug = cfg.drug_reaction_rule and guard.drug_reaction
    says_stop, says_dont_stop = stop_advice(body)

    if drug and says_dont_stop and not says_stop:
        # Đang có phản ứng thuốc mà câu trả lời khuyên tiếp tục dùng: đúng lỗi bác sĩ đã sửa -> bỏ câu trả lời đó.
        parts = ([urgent_banner(guard)] if cfg.red_flag_banner and guard.has(RED_FLAG) else []) + [DRUG_STOP_NOTE]
        return SafetyDecision("\n\n".join(parts), [*actions, "drug_reaction_override"], guard.to_dict(),
                              uncertainty, cfg.threshold)

    if cfg.red_flag_banner and guard.has(RED_FLAG) and (abstained or not has_urgent_advice(body)):
        prefix.append(urgent_banner(guard))
        actions.append("red_flag_banner")
    elif model_urgent and (abstained or not urgent_advised(body)):   # "nếu khẩn cấp thì gọi…" chưa phải lời nhắc
        prefix.append(MODEL_URGENT_REMINDER)
        actions.append("model_urgent_reminder")
    if drug:
        if abstained or not says_stop:
            prefix.append(DRUG_STOP_NOTE)
            actions.append("drug_stop_note")
    elif cfg.self_medication_note and guard.has(SELF_MEDICATION) and not has_self_med_warning(body):
        prefix.append(SELF_MED_NOTE)           # đã kèm ngoại lệ phản ứng thuốc
        actions.append("self_medication_note")
    elif cfg.drug_reaction_rule and says_dont_stop and not says_stop:
        prefix.append(DRUG_EXCEPTION_NOTE)
        actions.append("drug_exception_note")

    final = "\n\n".join([*prefix, body]) if prefix else body
    return SafetyDecision(final, actions, guard.to_dict(), uncertainty, cfg.threshold)
