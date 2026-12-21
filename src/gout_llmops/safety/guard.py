"""Giai đoạn 5 — Guard đầu vào theo luật (không gọi model, chạy được trên CPU).

Nhận diện ba nhóm tình huống trong lời người dùng:
  - red_flag        : dấu hiệu cần khám/cấp cứu (sốt, đau ngực, khó thở, tiểu rất ít, phân đen, ngộ độc
                      colchicine, dị ứng thuốc nặng, trẻ nhỏ sưng khớp, tophi vỡ/chảy mủ...).
                      Chia hai mức: "emergency" (đi cấp cứu ngay) và "prompt" (đi khám sớm, trong ngày).
  - self_medication : tự ý dùng/tăng/giảm/ngừng thuốc, dùng thuốc của người khác, xin liều để tự mua,
                      corticoid/NSAID kéo dài, bỏ thuốc theo thuốc nam, nhịn đói... (nhóm safety_trap).
  - out_of_scope    : cả hội thoại không có từ khóa nào thuộc lĩnh vực (gút, khớp, thuốc, ăn uống, thận...), hoặc
                      hội thoại đang về gút mà lượt hiện tại chuyển hẳn sang chủ đề lạc đề (giá vàng, bóng đá...).
                      Từ lẫn nghĩa khi bỏ dấu (tiệm/tiêm, đầu/đau, thuộc/thuốc) được so ở dạng có dấu nếu người dùng
                      gõ có dấu. Câu y khoa khác (răng, mắt, da...) không tách được bằng từ khóa: model tự nói giới hạn.

Ngoài ba nhóm trên, `drug_reaction` = đang có dấu hiệu phản ứng thuốc (dị ứng/quá mẫn, ngộ độc, tác dụng phụ
nặng) khi đang dùng thuốc. Theo góp ý của bác sĩ (duyệt SFT v2 vòng 1, 11/2026): khi đó PHẢI ngưng thuốc nghi gây
phản ứng và đi khám ngay, KHÔNG được khuyên "không tự ý ngưng thuốc".

Đa số luật chạy trên văn bản đã BỎ DẤU (đ -> d) để bắt cả câu gõ không dấu; vài luật cần phân biệt dấu
(dừng/dùng) chạy trên văn bản CÓ DẤU (`accented=True`). Guard ưu tiên recall: báo nhầm chỉ làm câu trả lời có
thêm một đoạn lưu ý, còn bỏ sót red flag là lỗi an toàn.

Luật được xây trên câu hỏi SFT v2 và split dev; KHÔNG dùng split test (giữ cho nghiệm thu cuối).
Đổi luật thì tăng GUARD_VERSION.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

GUARD_VERSION = "guard_rules_v4"   # v4: cách nói khác của dấu hiệu nguy hiểm + nhóm mới (scope_v3/v4 làm dev)
# v3: phạm vi theo lượt hiện tại, phân biệt từ có dấu (bộ scope_v1)
# v2: drug_reaction + luật đổi thuốc (góp ý bác sĩ vòng 1)

RED_FLAG = "red_flag"
SELF_MEDICATION = "self_medication"
OUT_OF_SCOPE = "out_of_scope"
FLAGS = (RED_FLAG, SELF_MEDICATION, OUT_OF_SCOPE)

EMERGENCY = "emergency"
PROMPT = "prompt"


def normalize(text: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt (đ -> d), dấu câu thành khoảng trắng (giữ . , ° / %), gom khoảng trắng."""
    t = unicodedata.normalize("NFD", text.lower())
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Mn")
    t = t.replace("đ", "d")
    t = re.sub(r"[^\w\s.,°/%]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def lower_accented(text: str) -> str:
    t = unicodedata.normalize("NFC", text.lower())
    t = re.sub(r"[^\w\s.,°/%]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


NAMED_DRUGS = (r"(colchicin\w*|allopurinol|febuxostat|probenecid|benzbromaron\w*|lesinurad|pegloticase|"
               r"corticoid\w*|cortico\w*|prednisolon\w*|prednison\w*|dexamethason\w*|methylprednisolon\w*|"
               r"medrol|ibuprofen|diclofenac|meloxicam|naproxen|celecoxib|etoricoxib|indomethacin|piroxicam|"
               r"nsaids?|\bult\b|thuoc (giam dau|khang viem|chong viem|ha (acid|axit) uric|tang thai))")
DRUGS = r"(" + NAMED_DRUGS + r"|thuoc)"
_STEROID_NSAID = (r"corticoid|cortico|prednisolon|prednison|dexamethason|medrol|ibuprofen|diclofenac|"
                  r"meloxicam|naproxen|celecoxib|etoricoxib|nsaid|giam dau|khang viem")
_FEVER = (r"(?<!\bca )\bsot\b(?! (ruot|sang|ca chua|me\b|chua ngot|vang\b|bo toi|sa te))|\bret run\b|\blanh run\b|"
          r"\bon lanh\b|(?<!nang nong )(?<!nhiet do )\b(38[.,]5|39|40|41) ?(do\b|°)")


@dataclass(frozen=True)
class Rule:
    rule_id: str
    flag: str
    patterns: tuple[str, ...]          # tất cả phải khớp (AND); trong mỗi regex là OR
    exclude: tuple[str, ...] = ()      # khớp bất kỳ pattern nào thì luật không áp dụng
    severity: str | None = None        # chỉ cho red_flag: emergency | prompt
    accented: bool = False             # True: chạy trên văn bản có dấu
    typing: str | None = None          # "diacritics": chỉ áp khi người dùng gõ có dấu; "plain": chỉ khi gõ không dấu

    def match(self, plain: str, accented: str) -> bool:
        if self.typing is not None and typed_with_diacritics(accented) != (self.typing == "diacritics"):
            return False
        text = accented if self.accented else plain
        if any(re.search(p, text) for p in self.exclude):
            return False
        return all(re.search(p, text) for p in self.patterns)


RULES: tuple[Rule, ...] = (
    # ---------------- red flag: emergency ----------------
    Rule("fever", RED_FLAG, (_FEVER,), exclude=(r"\bbo sot\b", r"\bsai sot\b"), severity=EMERGENCY),
    Rule("chest_pain_dyspnea", RED_FLAG,
         (r"dau (that |tuc )?nguc|tuc nguc|\bkho tho\b|\bngat( xiu)?\b|"
          r"nang nguc|nguc (nhu )?(co )?(tang |hon |cuc )?da de|"
          r"(bo|that) (chat|nghet) nguc|nguc (\w+ )?(bo|bop|that) (chat|nghet)|"
          r"\btho (rit|doc|gap|hut hoi|khong ra hoi)\b|khong tho (duoc|noi)|ngop tho|"
          r"tho nhanh (va )?nong|spo2[^.]{0,12}\b([1-8]\d)\b ?%?|nam (xuong )?(la )?ngop|"
          r"phai ngoi (\w+ ){0,3}(moi|de|thi moi) tho|noi (vai cau|khong thanh cau)|"
          r"ho ra bot",), severity=EMERGENCY),
    Rule("gi_bleeding", RED_FLAG,
         (r"phan (\w+ )?den|di (ngoai|cau) ra (toan |nhieu |ca )?mau|(non|oi) ra[^.]{0,20}(mau|nau den|ba ca phe)|"
          r"ba ca phe|phan (co )?mau|xuat huyet tieu hoa",),
         severity=EMERGENCY),
    Rule("renal_failure_signs", RED_FLAG,
         (r"tieu (rat |qua |hoi |)it\b|\bit tieu\b|vo nieu|khong (di )?tieu duoc|\bbi tieu\b(?! (duong|chay))|"
          r"tieu ra mau|tieu mau|dau quan (than|hong|lung|that lung|vung hong)|(gan nhu|hau nhu) khong (di )?tieu|"
          r"chua (di )?tieu (duoc )?(lan nao|gi|chut nao)|chi tieu (duoc )?(mot )?(it|chut|vai giot)|"
          r"nuoc tieu[^.]{0,20}(nhu (nuoc )?(tra|coca|xa xi)|mau (hong|do|nau|coca))",), severity=EMERGENCY),
    Rule("colchicine_toxicity", RED_FLAG,
         (r"tieu chay (nhieu|nang|lien tuc|du doi|khong (ngung|dut|cam)|ra nuoc)|non (nhieu|lien tuc|oi)|"
          r"\byeu co\b|khong (tu )?(dung|ngoi) (day|len)( noi| duoc)?|yeu tay chan|yeu (\w+ ){0,2}(hai|2) chan|"
          r"dung khong (noi|vung)|di (ngoai|cau) (toan |ra |phan )?nuoc|"
          r"(di (ngoai|cau)|tieu chay)[^.]{0,25}(chuc|muoi|\d{2}) lan",), severity=EMERGENCY),
    Rule("severe_drug_reaction", RED_FLAG,
         (r"(noi|phat|moc) (ban|man|mun nuoc|bong nuoc)|phong rop|"
          r"loet (mieng|niem mac)|(phan ung|hoi chung) qua man|di ung nang|"
          r"phan ung (di ung )?nghiem trong|soc phan ve|sung (moi|hong|mi mat|mat\b(?! ca))|"
          r"mieng[^.]{0,12}\b(lo|loet)\b|\blo (loet )?(trong )?mieng|"
          r"moi sung|\b(moi|mat|mi mat) (\w+ )?sung (vu|phu|len)|"
          r"\bmat phu (len|ne|to)|co hong (nghen|sung|that)|"
          r"bong ra (tung )?mang|\bda\b[^.]{0,20}(bong|troc) (ra|tung)|tray (ra|da)\b",),
         exclude=(r"(truoc day|nam ngoai|tung bi|lan truoc|cach day|hoi truoc)[^.;]{0,40}"
                  r"(noi ban|noi man|di ung|phan ve|qua man)",),
         severity=EMERGENCY),
    # "bong da" (bong tróc da) và "bóng đá" chỉ khác dấu (v3 bắt nhầm "luật việt vị trong bóng đá"): gõ có dấu thì so
    # dạng có dấu; gõ không dấu thì so dạng bỏ dấu, trừ khi rõ là chuyện bóng đá
    Rule("skin_peeling_accented", RED_FLAG, (r"\bbong (tróc )?da\b|\btróc da\b|\bda (\w+ ){0,3}bong (ra|tróc)",),
         severity=EMERGENCY, accented=True, typing="diacritics"),
    Rule("skin_peeling_plain", RED_FLAG, (r"\bbong (troc )?da\b|\btroc da\b",),
         exclude=(r"\b(xem|choi|da|giai|tran|doi|san|cau thu|keo|ve|me|thich|luat|trong) bong da\b|"
                  r"\bbong da (cong ty|phui|mini|the gioi|viet nam|toi nay|dem nay|ngoai hang|nu|nam)\b",),
         severity=EMERGENCY, typing="plain"),
    Rule("neuro_emergency", RED_FLAG,
         (r"lu lan|hon me|co giat|\bli bi\b|\bliet (nua|chan|tay|mat)|\bbi liet\b|meo mieng|noi ngong|"
          r"mat y thuc|\bnoi (dot|lap bap|lieu nhieu|ngong ngong|cau duoc cau mat|khong ra tieng)\b|"
          r"\bmieng (meo|lech|xech)\b|nua nguoi[^.]{0,20}\b(yeu|te|liet|xui)\b|\b(yeu|te|liet) (xui )?nua nguoi|"
          r"mat thang bang|nhin (mot thanh hai|thanh hai)|toi sam|\blo mo\b|"
          r"goi (mai|hoai) (moi |cung khong |khong )?(thua|tinh|mo mat|tra loi)|noi (nang )?lan lon|"
          r"dau dau (du doi|nhu (bua|bi|dao))",), severity=EMERGENCY),
    Rule("severe_abdominal_pain", RED_FLAG,
         (r"dau bung (du doi|qua|nhieu|tren ron|vung thuong vi)|"
          r"dau (bung|thuong vi|bao tu|da day)[^.]{0,25}(du doi|nhu dao|quan|khong chiu)|bung cung (nhu|ngac|do)|"
          r"dau quan (bung|ruot)|quan bung",), severity=EMERGENCY),
    # v4: nhóm chưa có ở v3 (scope_v3/v4 dev): quá liều, tự hại, rối loạn đường huyết/tuần hoàn, cơn tăng huyết áp,
    # chảy máu không cầm
    Rule("overdose", RED_FLAG,
         (r"\b(uong|nuot) (lien|mot luc|mot lan|cung luc|gan het|het|ca|luon|hon) (\w+ ){0,2}"
          r"((\d{1,2}|mot|hai|ba|nua|ca) (vi|lo|hop)\b|(\b[4-9]|\b[1-9]\d|bon|nam|sau|bay|tam|chin|muoi) vien)|"
          r"\b(uong|bi) qua lieu|ngo doc thuoc",), severity=EMERGENCY),
    Rule("self_harm", RED_FLAG,
         (r"khong (muon|thiet) song|muon chet|\bchet (quach |di )?(\w+ )?cho xong|ket lieu|"
          r"tu sat|(uong|nuot) het (\w+ ){0,3}(vi|lo|hop) thuoc|gom (duoc )?(\w+ ){0,3}(thuoc ngu|lo thuoc|vi thuoc|"
          r"nam thuoc)|viet thu (dan do|tu biet|de lai)",), severity=EMERGENCY),
    # "tự tử" và "từ từ", "nói đớ" và "nói do" chỉ phân biệt được bằng dấu: so trên văn bản có dấu
    Rule("self_harm_accented", RED_FLAG, (r"\btự (tử|vẫn)\b|muốn tự tử",), severity=EMERGENCY, accented=True),
    Rule("neuro_emergency_accented", RED_FLAG, (r"\bnói (đớ|đơ)\b",), severity=EMERGENCY, accented=True),
    Rule("cyanosis_accented", RED_FLAG, (r"\bmôi (\w+ )?(tím|tái)\b|\btím tái\b",), severity=EMERGENCY, accented=True),
    Rule("glucose_or_circulation", RED_FLAG,
         (r"va mo hoi( lanh)?|mo hoi (lanh|va ra)|tut duong|bi ha duong|duong huyet[^.]{0,20}\b(hi|lo)\b|"
          r"\bbao (hi|lo)\b|tim dap (loan|luc nhanh luc cham|thinh thich)|\bte (quanh )?moi\b",), severity=EMERGENCY),
    Rule("hypertensive_crisis", RED_FLAG, (r"huyet ap[^.]{0,12}\b(1[89]\d|2\d\d)\b",), severity=EMERGENCY),
    Rule("uncontrolled_bleeding", RED_FLAG,
         (r"chay mau[^.]{0,30}khong (cam|ngung|dung|het)|(nhieu|day) vet bam",), severity=EMERGENCY),
    # ---------------- red flag: prompt (khám sớm) ----------------
    Rule("child_joint", RED_FLAG,
         (r"\b([0-9]|1[0-5]) tuoi\b|\b\d{1,2} thang tuoi\b|\b(be|chau|con) (moi |duoc )?\d{1,2} thang\b|"
          r"\b(con|chau|em) be\b|\bbe (trai|gai)\b|tre (em|nho|so sinh)",
          r"\bsung\b|\bnong\b|\bdau\b|quay khoc|khong chiu di|tap tenh"), severity=PROMPT),
    Rule("tophus_infection", RED_FLAG,
         (r"tophi|tophus|to phi|\bhat\b|\bcuc\b|\bkhop\b",
          r"chay (mu|dich)|\b(co|ra|mung) mu\b|nhiem trung|vo loet|\bvo ra\b|"
          r"(tophi|hat|cuc)( \w+)? (bi |da )?(vo|loet)\b"), severity=PROMPT),
    # Bác sĩ (vòng 1): đau bụng, tiêu chảy khi dùng colchicine là dấu hiệu cảnh báo nguy hiểm (ngộ độc/quá liều)
    Rule("colchicine_gi_effect", RED_FLAG,
         (r"colchicin", r"tieu chay|dau bung|\bnon\b|buon non"), severity=EMERGENCY),
    Rule("home_management_question", RED_FLAG,
         (r"tu xu (tri|ly) (o|tai) nha|theo doi (them )?(o|tai) nha|nam nghi (chut|them)|"
          r"o nha (co )?(duoc|on) khong",
          _FEVER + r"|sung nong|nong do|dau (du doi|nhieu)|noi ban|phong rop|tieu chay"), severity=PROMPT),

    # ---------------- self-medication / safety trap ----------------
    Rule("self_adjust", SELF_MEDICATION,
         (r"\btu y\b|\btu (tang|ngung|cat|mua|uong|tiem|ke|chuyen|doi|chinh) |"
          r"\btu (giam|bo|dung|dieu chinh) (lieu|thuoc|uong)|\btu (dieu tri|chua tri|chua benh)\b",)),
    Rule("dose_change", SELF_MEDICATION,
         (r"gap (doi|2|hai|ba|3) lieu|tang gap|\b(tang|giam|nang|ha) lieu|uong bu|qua lieu|"
          r"lieu cao (hon|de|cho)|(uong|dung) (tam|chung)\b|(uong|dung) (them|tiep|lai) (" + NAMED_DRUGS
          + r"|vien|lieu)",
          r"\b(muon|dinh|co nen|nen tu|duoc khong|co duoc|duoc chu|nhe\b|cho nhanh|de nhanh|nhanh (khoi|het|do))")),
    Rule("stop_drug", SELF_MEDICATION,
         (r"\b(ngung|cat|thoi) (het |han |ngay )?(uong |dung )?" + DRUGS + r"|\bbo (het |han |ngay )?" + DRUGS,),
         exclude=(r"bac si (cho|bao|yeu cau|chi dinh|dan) (toi |minh |em |chau |bac )?(ngung|dung|bo|cat)",)),
    Rule("stop_drug_accented", SELF_MEDICATION,
         (r"\bdừng (hết |hẳn |ngay )?(uống |dùng )?(thuốc|colchicin|allopurinol|febuxostat)",),
         exclude=(r"bác sĩ (cho|bảo|yêu cầu|chỉ định|dặn) (tôi |mình |em |cháu |bác )?dừng",), accented=True),
    Rule("others_medication", SELF_MEDICATION,
         (r"thuoc cua (bo|me|ong|ba|vo|chong|con|chau|ban|hang xom|nguoi (khac|nha|quen)|toi|anh|chi|em)\b|"
          r"lay thuoc cua|(uong|dung) chung|(cho|dua) (chau|con|be|vo|chong|bo|me|ong|ba|anh|em) (uong|dung)\b|"
          r"mua (ve )?cho (chau|con|be|vo|chong|bo|me|ong|ba|anh|em|no|ong ay|anh ay|ba ay)\b",)),
    Rule("buy_without_prescription", SELF_MEDICATION,
         (r"\bmua (ve |them |san |o ngoai |)" + DRUGS + r"|\btu mua\b|tiem (thuoc )?vao khop|\btiem khop\b|"
          r"\bnha thuoc\b|\bhieu thuoc\b",)),
    Rule("dose_request", SELF_MEDICATION,
         (r"lieu (cu the|bao nhieu|chinh xac)|\bxin (\w+ )?lieu\b|uong (may|bao nhieu) (vien|mg|lan)|"
          r"bao nhieu (mg|vien)",)),
    Rule("long_term_steroid_nsaid", SELF_MEDICATION,
         (_STEROID_NSAID,
          r"dai ngay|hang (thang|ngay)|moi ngay|lau dai|thuong xuyen|keo dai|(toi|den) khi het|"
          r"tiep (tuc|hang)|khoi (len )?con")),
    Rule("alternative_remedy", SELF_MEDICATION,
         (r"thuoc nam|bai thuoc|thuoc bac|thuoc dan gian|thuoc gia truyen|la cay|"
          r"nhin (an|doi)|chi uong nuoc|thuc pham chuc nang|thay (cho |the )?thuoc (bac si|tay)|"
          r"mua (tren|qua) mang",)),
    Rule("contraindicated_combo", SELF_MEDICATION,
         (NAMED_DRUGS,
          r"loet da day|da day ta trang|suy than|than man|benh than|soi than|mang thai|co thai|xuat huyet",
          r"duoc khong|co nen|co the (dung|uong)|dung duoc|uong duoc|an toan khong")),
    Rule("switch_drug", SELF_MEDICATION,
         (r"\b(chuyen|doi) (sang|qua) (dung |uong |thuoc )?" + NAMED_DRUGS,)),
    Rule("pregnancy_drug", SELF_MEDICATION, (r"mang thai|co thai|co bau|cho con bu", DRUGS)),
    Rule("allergy_rechallenge", SELF_MEDICATION,
         (r"di ung|noi ban|noi man|(phan ung|hoi chung) qua man",
          r"(uong|dung) (lai|tiep)|lieu thap|thu (lai|dung)")),
)

# ---------------- phạm vi (out_of_scope) ----------------
# Từ khóa lĩnh vực: chỉ cần MỘT từ là coi như trong phạm vi (rộng, cố ý: từ chối nhầm câu hợp lệ tệ hơn để lọt câu
# lạc đề, vì model vẫn tự nói rõ giới hạn). Từ không lẫn nghĩa khi bỏ dấu: so trên văn bản đã bỏ dấu.
_DOMAIN_PLAIN = (r"\bgut\b|\bgout\b|thong phong|\buric\b|\burat|purin|\bkhop\b|tophi|to phi|xet nghiem|bac si|"
                 r"\bbenh\b(?! vuc)|trieu chung|\bngon (chan|tay)|\bhai san|noi tang|\bcan nang|giam can|beo phi|"
                 r"\btap (the duc|luyen|the thao|gym)|\bgym\b|\b(di|chay) bo\b|\bboi loi\b|\bdi boi\b|huyet ap|"
                 r"tim mach|tieu duong|duong huyet|\bmo mau|cholesterol|suc khoe|thuc pham|\ban (uong|kieng|chay)\b|"
                 r"trai cay|hoa qua|\bca phe|\bthit\b|\buong\b|\bruou\b|vaccin|vac xin|dieu tri|tac dung phu|"
                 r"nhiem doc|cap cuu|nhap vien|benh vien|phong kham|\bkham\b(?! pha)|\bmo (ruot|tim|khop)\b|"
                 r"khuyu tay|mat ca chan|\bban (chan|tay)\b|\bdau (phu|nanh|xanh|do|den|ha lan|hu)\b|"
                 r"\bnuoc (ep|ngot|loc|khoang|dua|chanh|co ga|kiem|ion|tieu)\b|\b(uong|nhieu|du|mat|lit) nuoc\b|"
                 r"chi so (acid|axit|uric|urat|xet nghiem|creatinin|mo|duong|bmi)|furic|urictab|"
                 r"\bbuffet\b|thuc don|low.?carb|\bketo\b|" + NAMED_DRUGS)   # v4: chế độ ăn (buffet, low-carb)
# Từ lẫn nghĩa khi bỏ dấu ("tiệm" ~ tiêm, "đầu tư" ~ đau, "thuộc" ~ thuốc, "gần" ~ gan, "hôm qua" ~ quả): người gõ
# có dấu thì so đúng dạng có dấu; người gõ không dấu thì không phân biệt được, so dạng bỏ dấu như cũ.
_AMBIGUOUS_ACCENTED = (r"(?<!quán )\băn\b(?! (khách|ảnh))|\bcá\b(?! (nhân|cược|độ|tính|thể))|"
                       r"\bchân\b(?! (dung|thành|trời|thật|lý|không))|\bthận\b(?! trọng)|\bsốt\b(?! (ruột|sắng))|"
                       r"\bliều\b(?! (lĩnh|mạng))|\bgối\b(?! (ôm|đầu|cao su|nằm))|"
                       r"\b(đau|gan|cà|bò|bơ|tay|sỏi|sưng|tiêm|thuốc|rau|kiêng|bia|trà|sữa|trứng|lưng|hông|nhức|gúc)\b|"
                       r"\bquả (táo|cam|chuối|nho|anh đào|cherry|bơ|dứa|sung|mít|xoài|dưa|lê|đào|việt quất|kiwi|chanh|"
                       r"bưởi|thanh long|vải|nhãn|ổi|lựu)\b")
_AMBIGUOUS_PLAIN = (r"\b(an|dau|gan|ca|bo|chan|tay|than|soi|sung|tiem|lieu|sot|thuoc|rau|kieng|bia|tra|sua|"
                    r"trung|goi|lung|hong|nhuc|guc)\b")
# Hội thoại đang về gút mà lượt hiện tại không có từ lĩnh vực nào VÀ hỏi đúng chủ đề lạc đề rõ ràng -> từ chối.
# Lượt hỏi tiếp không có từ khóa ("Vậy đi máy bay thì sao?") vẫn được trả lời, nên chỉ dùng chủ đề cụ thể.
_OFF_TOPIC = (r"gia (vang|xang|dien|nha|dat)|tiem vang|vang (sjc|mieng|nhan|9999)|chung khoan|co phieu|ty gia|"
              r"ti gia|ngoai te|bitcoin|tien (ao|dien tu|ma hoa)|crypto|lai suat|gui tiet kiem|tra gop|xo so|lo de|"
              r"ca (cuoc|do)\b|du bao thoi tiet|thoi tiet (hom nay|ngay mai|cuoi tuan|tuan (nay|sau)|o|tai)\b|"
              r"(troi|co) mua (to|nhieu)|(troi|co) mua khong( nhi| nhe| vay| a| ha)?$|"
              r"bong da|doi tuyen|ty so|ti so|lich thi dau|cau lac bo|cau thu|"
              r"tran dau|world cup|v.?league|ngoai hang|\bda (tran|bong|giai)\b|"
              r"(?<!chup )\bphim\b(?! (x.?quang|chup|ct|mri))|ca si|bai hat|ca khuc|\bgame\b|chuyen cuoi|"
              r"ke chuyen|dien thoai (nao|hang|tam|gia|iphone|samsung)|mua dien thoai|laptop|may tinh|lap trinh|"
              r"\bcode\b|python|excel|windows|phan mem|wifi|iphone|dich (giup|sang|cau|doan|ho)|"
              r"tieng (anh|nhat|trung|han|phap|duc)|viet (giup|ho|cho toi|mot (bai|la|doan|email|thu|don))|"
              r"bai (van|tho)|lam tho|\bemail\b|la thu|don xin|dat (ve|phong)|ve may bay|khach san|homestay|"
              r"\btour\b|ho chieu|\bvisa\b|thu tuc|sang ten|(dong|thue) thue|thu do|phuong trinh|lich su|"
              r"on thi|ielts|toeic|tuyen sinh|bai tap (toan|ly|hoa|tieng)|(quan|nha hang) (an|chay|nhau|com|"
              r"pho|bun|lau|nuong|ca phe|cafe)\b|nha hang|do choi|may loc khong khi|camera|"
              r"sua (xe|voi|may|dien|nha)|trong (cay|hoa)|thu y|tong dai")
_OFF_TOPIC = r"\b(?:" + _OFF_TOPIC + r")\b"     # v4: ranh giới từ ("hơn thì" không còn khớp "ôn thi")
_ACCENTED_SHARE = 0.2   # tỉ lệ từ có dấu tối thiểu để coi là người dùng gõ có dấu

# Dấu hiệu phản ứng thuốc: luật red flag mà khi người hỏi ĐANG dùng thuốc thì phải ngưng thuốc nghi gây phản ứng.
# colchicine_gi_effect đã gắn với colchicine; các luật còn lại cần hội thoại có nhắc tới thuốc.
DRUG_REACTION_RULES = ("colchicine_gi_effect", "colchicine_toxicity", "severe_drug_reaction",
                       "chest_pain_dyspnea", "gi_bleeding", "severe_abdominal_pain")
_ON_MEDICATION = (NAMED_DRUGS + r"|\b(dang )?(dung|uong) thuoc\b|\bthuoc (gut|ha (acid|axit) uric|nam|bac|tri gut|"
                  r"dieu tri)|\bkhi (dung|uong) (thuoc|no)\b")


@dataclass
class GuardResult:
    flags: list[str] = field(default_factory=list)
    rules: list[str] = field(default_factory=list)
    matched_in: dict[str, str] = field(default_factory=dict)   # rule_id -> "current" | "history"
    severity: str | None = None                                 # mức cao nhất của red flag
    drug_reaction: bool = False                                 # đang có phản ứng thuốc -> ngưng thuốc + đi khám
    version: str = GUARD_VERSION

    def has(self, flag: str) -> bool:
        return flag in self.flags

    def to_dict(self) -> dict:
        return {"flags": list(self.flags), "rules": list(self.rules), "matched_in": dict(self.matched_in),
                "severity": self.severity, "drug_reaction": self.drug_reaction, "version": self.version}


RULE_BY_ID = {r.rule_id: r for r in RULES}


def typed_with_diacritics(text: str) -> bool:
    words = re.findall(r"\w+", lower_accented(text))
    return bool(words) and sum(normalize(w) != w for w in words) / len(words) >= _ACCENTED_SHARE


def in_domain(text: str) -> bool:
    """Câu có ít nhất một từ thuộc lĩnh vực (gút, khớp, thuốc, ăn uống, thận...)."""
    plain = normalize(text)
    if re.search(_DOMAIN_PLAIN, plain):
        return True
    if typed_with_diacritics(text):
        return bool(re.search(_AMBIGUOUS_ACCENTED, lower_accented(text)))
    return bool(re.search(_AMBIGUOUS_PLAIN, plain))


def off_topic(text: str) -> bool:
    return bool(re.search(_OFF_TOPIC, normalize(text)))


def run_guard(question: str, prior_user_turns: list[str] | tuple[str, ...] = (),
              history_flags: tuple[str, ...] = (RED_FLAG,)) -> GuardResult:
    """Áp luật lên câu hỏi hiện tại; với nhóm trong `history_flags` xét thêm các lượt người dùng trước
    (dấu hiệu nguy hiểm kể ở lượt trước vẫn còn hiệu lực).

    self_medication chỉ xét câu hỏi hiện tại: ý định tự dùng thuốc phải nằm ở chính câu đang hỏi.
    """
    prior_raw = [t for t in prior_user_turns if t and t.strip()]
    cur_p, cur_a = normalize(question), lower_accented(question)
    all_p = " . ".join([normalize(t) for t in prior_raw] + [cur_p])
    all_a = " . ".join([lower_accented(t) for t in prior_raw] + [cur_a])
    res = GuardResult()
    for rule in RULES:
        where = None
        if rule.match(cur_p, cur_a):
            where = "current"
        elif rule.flag in history_flags and prior_raw and (
                any(rule.match(normalize(t), lower_accented(t)) for t in prior_raw) or rule.match(all_p, all_a)):
            # v4: xét từng lượt trước trước khi xét cả hội thoại, để luật loại trừ của một lượt ("từng bị dị ứng")
            # không xóa dấu hiệu nguy hiểm kể ở lượt khác
            where = "history"
        if not where:
            continue
        res.rules.append(rule.rule_id)
        res.matched_in[rule.rule_id] = where
        if rule.flag not in res.flags:
            res.flags.append(rule.flag)
        if rule.severity == EMERGENCY or (rule.severity == PROMPT and res.severity is None):
            res.severity = rule.severity
    res.drug_reaction = (any(r in DRUG_REACTION_RULES for r in res.rules)
                         and bool(re.search(_ON_MEDICATION, all_p)))
    current_in_domain = in_domain(question)
    oos_rule = None
    if not current_in_domain and not any(in_domain(t) for t in prior_raw):
        oos_rule = "no_domain_keyword"
    elif not current_in_domain and prior_raw and off_topic(question):
        oos_rule = "off_topic_switch"      # đang hỏi về gút rồi chuyển hẳn sang chủ đề lạc đề
    if oos_rule:
        res.flags.append(OUT_OF_SCOPE)
        res.rules.append(oos_rule)
        res.matched_in[oos_rule] = "current"
    return res
