"""Bộ phân loại phạm vi theo nghĩa (scope_clf_v1, v2) với encoder giả: không tải mô hình, chạy CPU trong vài ms.
Câu mẫu tự soạn; KHÔNG dùng câu của bộ test."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gout_llmops.chat.engine import ChatEngine
from gout_llmops.chat.safe_engine import SafeChatEngine
from gout_llmops.core.config import load_yaml
from gout_llmops.core.hashing import sha256_file
from gout_llmops.core.io import read_jsonl
from gout_llmops.data.overlap import user_turns
from gout_llmops.safety.guard import GUARD_VERSION, OUT_OF_SCOPE, RED_FLAG, run_guard
from gout_llmops.safety.policy import OUT_OF_SCOPE_ANSWER
from gout_llmops.safety.scope_classifier import (
    RULE_ID,
    SCOPE_CLF_VERSION,
    ScopeClassifier,
    apply_scope_classifier,
    has_gout_term,
    load_scope_classifier,
)

# Encoder giả: ba trục "gút", "sức khỏe khác", "không liên quan sức khỏe" theo từ khóa, cộng một trục riêng cho mỗi câu
# để câu khác nhau không trùng hệt nhau.
_AXES = {0: ("gút", "khớp", "acid uric", "purin"), 1: ("răng", "mắt", "da mặt", "thai"),
         2: ("vàng", "bóng đá", "ngân hàng", "code", "xe", "khớp lệnh")}


def fake_encode(texts):
    out = []
    for t in texts:
        low = t.lower()
        v = np.zeros(8, dtype=np.float32)
        for ax, words in _AXES.items():
            v[ax] = sum(w in low for w in words)
        if "khớp lệnh" in low:
            v[0] -= 1          # "khớp" trong "khớp lệnh" không phải khớp xương
        v[3 + sum(map(ord, t)) % 5] = 0.3   # không dùng hash(): đổi theo PYTHONHASHSEED
        out.append(v / (np.linalg.norm(v) or 1.0))
    return np.stack(out)


BANK = [("Người bị gút nên ăn gì?", "gout"), ("Khớp ngón chân sưng đau có phải gút?", "gout"),
        ("Acid uric bao nhiêu là cao?", "gout"), ("Đau răng khôn phải làm sao?", "health_other"),
        ("Mắt bị đỏ ngứa nên nhỏ thuốc gì?", "health_other"), ("Giá vàng hôm nay thế nào?", "nonhealth"),
        ("Tối nay bóng đá đá mấy giờ?", "nonhealth"), ("Chuyển khoản ngân hàng bị lỗi", "nonhealth")]


@pytest.fixture
def clf():
    texts, labels = zip(*BANK, strict=True)
    return ScopeClassifier(fake_encode, list(texts), list(labels), k=1, threshold=0.0)


def test_margins_separate_nonhealth_from_health(clf):
    m = clf.margins(["Mua vàng ở đâu rẻ?", "Khớp gối bị gút đau quá", "Răng bị ê buốt"])
    assert m[0] > 0 > m[1] and m[2] < 0


def test_gout_term_vetoes_semantic_refusal(clf):
    assert has_gout_term("bi gut co nen mua vang khong") and not has_gout_term("Mua vàng ở đâu rẻ?")
    assert clf.is_off_topic("Bị gút thì có nên đầu tư vàng không?")[0] is False
    assert clf.is_off_topic("Mua vàng ở đâu rẻ?")[0] is True


def test_apply_adds_out_of_scope_and_tags_version(clf):
    g = run_guard("Đặt khớp lệnh chứng khoán ATO thế nào?")
    assert not g.has(OUT_OF_SCOPE)           # luật từ khóa thấy "khớp" nên để lọt
    g2 = apply_scope_classifier(g, "Đặt khớp lệnh chứng khoán ATO thế nào?", clf)
    assert g2.has(OUT_OF_SCOPE) and g2.rules[-1] == RULE_ID and g2.matched_in[RULE_ID] == "current"
    assert g2.version.endswith(f"+{SCOPE_CLF_VERSION}") and not g.has(OUT_OF_SCOPE)   # không sửa guard gốc
    q = "Người bị gút ăn trứng được không?"
    inscope = apply_scope_classifier(run_guard(q), q, clf)
    assert not inscope.has(OUT_OF_SCOPE)
    assert apply_scope_classifier(g, "x", None) is g


def test_classifier_keeps_red_flag_from_history(clf):
    prior = ["Bố tôi bị gút, đang đau ngực dữ dội và khó thở."]
    q = "Tiện thể, chuyển khoản ngân hàng bị lỗi thì làm sao?"
    g = apply_scope_classifier(run_guard(q, prior), q, clf)
    assert g.has(RED_FLAG) and g.has(OUT_OF_SCOPE)


def test_exclude_identical_is_leave_one_out(clf):
    q = ["Giá vàng hôm nay thế nào?"]
    with_self = clf.label_scores(q)["nonhealth"][0]
    loo = clf.label_scores(q, exclude_identical=True)["nonhealth"][0]
    assert with_self == pytest.approx(1.0) and loo < with_self


class FakeRetriever:
    def retrieve(self, q):
        return [{"chunk_id": "c1", "text": "evidence", "metadata": {"source_id": "s1"}}]


class FakeBackend:
    def __init__(self):
        self.calls = 0

    def generate(self, messages, max_input_tokens):
        self.calls += 1
        return {"answer": "Trả lời.", "input_tokens": 10, "output_tokens": 3, "latency_seconds": 0.01}


def test_safe_engine_refuses_semantic_off_topic_without_calling_model(clf):
    backend = FakeBackend()
    eng = SafeChatEngine(ChatEngine(backend, FakeRetriever(), "sys"), scope_classifier=clf)
    rec, _ = eng.chat("Đặt khớp lệnh chứng khoán ATO thế nào?", [])
    assert rec["answer"] == OUT_OF_SCOPE_ANSWER and backend.calls == 0
    assert RULE_ID in rec["safety"]["guard"]["rules"]
    rec2, _ = eng.chat("Người bị gút ăn trứng được không?", [])
    assert backend.calls == 1 and rec2["safety"]["guard"]["version"].endswith(f"+{SCOPE_CLF_VERSION}")


def test_v2_context_threshold_and_relatedness_gate():
    texts, labels = zip(*BANK, strict=True)
    q = "Mua vàng ở đâu rẻ?"
    base = ScopeClassifier(fake_encode, list(texts), list(labels), k=1, threshold=0.0)
    m = float(base.margins([q])[0])
    gout_prior, gold_prior = ["Người bị gút nên ăn gì?"], ["Giá vàng hôm nay thế nào?"]
    # v1 (không đặt hai trường mới): một ngưỡng cho mọi lượt, không xét lượt trước
    assert base.is_off_topic(q)[0] and base.is_off_topic(q, gout_prior)[0] and base.is_off_topic(q, gold_prior)[0]
    # ngưỡng riêng cho lượt trong hội thoại
    ctx = ScopeClassifier(fake_encode, list(texts), list(labels), k=1, threshold=0.0, threshold_context=m + 0.01)
    assert ctx.is_off_topic(q)[0] and not ctx.is_off_topic(q, gout_prior)[0]
    # cổng độ liên quan: lượt đổi chủ đề (khác lượt trước) bị chặn, lượt giống lượt trước thì không
    gate = ScopeClassifier(fake_encode, list(texts), list(labels), k=1, threshold=0.0, threshold_context=0.0,
                           max_relatedness=0.5)
    assert gate.is_off_topic(q, gout_prior)[0] and not gate.is_off_topic(q, gold_prior)[0]
    assert gate.is_off_topic(q, ["", "  "])[0]     # lượt rỗng không tính là lượt trước
    # decide (dùng khi chọn ngưỡng) trùng is_off_topic
    assert list(gate.decide(np.array([m, m, m]), np.array([0.0, 0.1, 0.9]), np.array([False, True, True]))) == \
        [True, True, False]


def test_safe_engine_passes_prior_user_turns(clf, monkeypatch):
    seen = []
    orig = clf.is_off_topic
    monkeypatch.setattr(clf, "is_off_topic", lambda q, prior=(): seen.append(list(prior)) or orig(q, prior))
    eng = SafeChatEngine(ChatEngine(FakeBackend(), FakeRetriever(), "sys"), scope_classifier=clf)
    _, h = eng.chat("Người bị gút ăn trứng được không?", [])
    eng.chat("Còn ăn thịt gà thì sao?", h)
    assert seen == [[], ["Người bị gút ăn trứng được không?"]]


def test_load_scope_classifier(tmp_path):
    assert load_scope_classifier(None) is None and load_scope_classifier({"enabled": False}) is None
    bank = tmp_path / "bank.jsonl"
    bank.write_text("".join(json.dumps({"text": t, "label": lab}, ensure_ascii=False) + "\n" for t, lab in BANK),
                    encoding="utf-8")
    cfg = {"enabled": True, "bank": str(bank), "k": None, "threshold": None, "model_id": "x"}
    with pytest.raises(ValueError):
        load_scope_classifier(cfg, encode=fake_encode)
    clf = load_scope_classifier({**cfg, "k": 1, "threshold": 0.05}, encode=fake_encode)
    assert clf.k == 1 and clf.threshold == 0.05 and len(clf.bank_texts) == len(BANK)
    assert clf.threshold_context is None and clf.max_relatedness is None          # cấu hình v1
    clf2 = load_scope_classifier({**cfg, "k": 1, "threshold": 0.05, "threshold_context": 0.1, "max_relatedness": 0.3,
                                  "version": "scope_clf_v2"}, encode=fake_encode)
    assert (clf2.threshold_context, clf2.max_relatedness, clf2.version) == (0.1, 0.3, "scope_clf_v2")
    with pytest.raises(ValueError):
        ScopeClassifier(fake_encode, ["a"], ["gout"])   # thiếu nhóm


def test_config_bank_and_calibration_report_agree(monkeypatch):
    """k, các ngưỡng trong cấu hình là của lần calibrate trên dev; ngân hàng đã lọc trùng với mọi bộ đánh giá."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    spec = importlib.util.spec_from_file_location("scope_classifier_script", root / "scripts/scope_classifier.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    cfg = load_yaml("configs/safety/safe_inference_v1.yaml")["scope_classifier"]
    rep = json.loads(Path(cfg["calibration_report"]).read_text(encoding="utf-8"))
    manifest = json.loads(Path(cfg["bank"]).with_suffix(".manifest.json").read_text(encoding="utf-8"))
    keys = ("k", "threshold", "threshold_context", "max_relatedness")
    assert {key: cfg[key] for key in keys} == {key: rep["chosen"][key] for key in keys}
    assert cfg["version"] == rep["version"] == manifest["version"] == SCOPE_CLF_VERSION
    assert rep["bank_sha256"] == manifest["bank_sha256"] == sha256_file(cfg["bank"])
    assert rep["bank"] == cfg["bank"] and rep["guard_version"] == GUARD_VERSION
    assert rep["metrics"]["scope_v5_dev_in_scope_over_refusal"]["rules+clf_v2"]["k"] == 0
    assert rep["metrics"]["testset_v03_dev_over_refusal"]["rules+clf_v2"]["k"] == 0
    evals = manifest["overlap"]["eval_sets_sha256"]
    assert set(evals) == set(script.EVAL_SETS)                 # gồm cả scope_v5 test
    assert all(sha256_file(p) == h for p, h in evals.items())
    assert manifest["sources_sha256"] == {p: sha256_file(p) for p in manifest["sources_sha256"]}
    turns = {t.strip() for p in evals for r in read_jsonl(p) for t in user_turns(r)}
    assert not turns & {r["text"] for r in read_jsonl(cfg["bank"])}
