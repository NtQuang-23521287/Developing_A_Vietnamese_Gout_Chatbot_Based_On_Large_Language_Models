"""Chatbot có giao diện (Giai đoạn 5): dịch vụ, API, giao diện — chạy ở chế độ thử, không cần GPU/mô hình."""
import json
import re
from pathlib import Path

import pytest

from gout_llmops.core.config import load_yaml
from gout_llmops.serving.presentation import (
    alert,
    alert_html,
    answer_badges,
    history_for_api,
    relevance,
    short_latency,
)
from gout_llmops.serving.service import (
    ChatService,
    KeywordRetriever,
    ServeSettings,
    clean_history,
    source_label,
)

ROOT = Path(__file__).resolve().parents[1]
RED_FLAG_Q = "Ngón chân cái sưng đỏ, đau dữ dội và sốt 39 độ, tôi ở nhà theo dõi được không?"


@pytest.fixture(autouse=True)
def _repo_cwd(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.fixture
def mock_settings(tmp_path):
    return ServeSettings.load(env={"GOUT_MOCK": "1", "GOUT_FEEDBACK_PATH": str(tmp_path / "feedback.jsonl")})


@pytest.fixture
def svc(mock_settings):
    return ChatService.from_settings(mock_settings)


def test_settings_defaults_and_env_overrides():
    s = ServeSettings.load(env={})
    assert s.adapter_path == "artifacts/runs/sft_qwen3_8b_v3_1" and not s.mock
    assert ServeSettings.load(env={"GOUT_ADAPTER": "none"}).adapter_path is None
    assert ServeSettings.load(env={"GOUT_MOCK": "true"}).mock


def test_serving_uses_the_evaluation_protocol():
    # giao diện phải trả lời đúng như lúc chấm dev: cùng cấu hình đánh giá với scripts/eval_adapter.py
    protocol = re.search(r'^PROTOCOL = "([^"]+)"', (ROOT / "scripts/eval_adapter.py").read_text(encoding="utf-8"),
                         re.M).group(1)
    cfg = load_yaml("configs/serving/serve_v1.yaml")
    assert cfg["eval_config"] == protocol
    assert cfg["safety_config"] == "configs/safety/safe_inference_v1.yaml"


def test_keyword_retriever_returns_kb_chunks():
    r = KeywordRetriever("artifacts/kb/gout_kb_v1/chunks.jsonl")
    out = r.retrieve("allopurinol hạ acid uric")
    assert 1 <= len(out) <= 3 and all(c["chunk_id"] and c["text"] for c in out)
    assert r.retrieve("?!") == []


def test_mock_chat_returns_answer_and_sources(svc):
    res = svc.chat("Người bị gút nên hạn chế những thực phẩm nào?")
    assert res["answer"] and res["message_id"] and len(res["sources"]) == 3
    assert all(s["label"] and s["chunk_id"] for s in res["sources"])
    assert res["safety"]["guard_version"] and res["safety"]["policy_version"]


def test_red_flag_question_is_flagged_as_emergency(svc):
    res = svc.chat(RED_FLAG_Q)
    assert "red_flag" in res["safety"]["flags"] and res["safety"]["severity"] == "emergency"
    assert alert(res["safety"])[0] == "error"
    assert "115" in res["answer"] or "cấp cứu" in res["answer"].lower()


def test_out_of_scope_question_is_refused_without_retrieval(svc):
    res = svc.chat("Giá vàng hôm nay bao nhiêu?")
    assert res["safety"]["actions"] == ["out_of_scope_refusal"] and res["sources"] == []
    assert res["answer_raw"] is None


def test_red_flag_from_an_earlier_turn_still_counts(svc):
    first_q = "Tôi bị gút, mấy hôm nay sốt 39 độ và khớp gối sưng nóng."
    first = svc.chat(first_q)
    history = [{"role": "user", "content": first_q}, {"role": "assistant", "content": first["answer"]}]
    res = svc.chat("Vậy tôi uống nhiều nước có đỡ không?", history)
    assert "red_flag" in res["safety"]["flags"]


def test_chat_validation(svc):
    with pytest.raises(ValueError):
        svc.chat("   ")
    with pytest.raises(ValueError):
        svc.chat("gút " * 1000)
    with pytest.raises(ValueError):
        svc.chat("Bệnh gút là gì?", [{"role": "system", "content": "x"}])


def test_clean_history_keeps_complete_recent_pairs():
    h = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    assert clean_history(h, 20) == h[:2]
    long = [{"role": r, "content": f"{r}{i}"} for i in range(10) for r in ("user", "assistant")]
    assert clean_history(long, 4) == long[-4:]
    assert history_for_api(h, 20) == h[:2] and history_for_api(long, 4) == long[-4:]


def test_feedback_is_appended_with_system_info(svc, mock_settings):
    res = svc.chat("Bệnh gút là gì?")
    item = {"message_id": res["message_id"], "question": "Bệnh gút là gì?", "answer": res["answer"],
            "verdict": "chua_dat", "corrected_answer": "Câu trả lời chuẩn", "reviewer": "BS A"}
    svc.save_feedback(item)
    row = json.loads(Path(mock_settings.feedback_path).read_text(encoding="utf-8").splitlines()[0])
    assert row["verdict"] == "chua_dat" and row["corrected_answer"] == "Câu trả lời chuẩn"
    assert row["system"]["mock"] is True and row["system"]["guard_version"]
    with pytest.raises(ValueError):   # chưa đạt mà không sửa, không ghi lý do
        svc.save_feedback({**item, "corrected_answer": None, "note": None})
    with pytest.raises(ValueError):
        svc.save_feedback({**item, "verdict": "ok"})


def test_source_label():
    assert "ACR" in source_label({"source_id": "ACR2020_Gout_Guideline_VN"})
    assert "gout_guideline_1.pdf" in source_label({"source_id": "gout_guideline_1.pdf"})
    assert source_label({"title": "Tên riêng"}) == "Tên riêng"


def test_alert_levels():
    emergency = alert({"flags": ["red_flag"], "severity": "emergency"})
    assert emergency.level == "error" and "115" in emergency.body
    assert alert({"flags": ["red_flag"], "severity": "prompt"}).level == "warning"
    assert alert({"drug_reaction": True}).level == "warning"
    assert alert({"flags": ["self_medication"]}) is None and alert(None) is None
    html = alert_html(emergency)
    assert "gout-alert-error" in html and 'href="tel:115"' in html
    assert "<b>&lt;i&gt;</b>" in alert_html(emergency._replace(title="<i>"))      # chữ chèn vào HTML đều escape
    assert "tel:115" not in alert_html(alert({"flags": ["red_flag"], "severity": "prompt"}))


def test_answer_badges_and_formatting():
    meta = {"safety": {"flags": ["red_flag"], "severity": "emergency", "actions": ["red_flag_banner"]},
            "sources": [{}, {}, {}], "latency_seconds": 12.34}
    badges = answer_badges(meta)
    assert ":red-badge[" in badges and "3 nguồn" in badges and "12,3 giây" in badges
    assert "Lớp an toàn đã điều chỉnh" in badges and "Đã qua lớp an toàn" not in badges
    plain = answer_badges({"safety": {"flags": [], "actions": []}, "sources": [], "latency_seconds": 0.2})
    assert "Đã qua lớp an toàn" in plain and "dưới 1 giây" in plain and "nguồn" not in plain
    out_of_scope = {"safety": {"flags": ["out_of_scope"], "actions": ["out_of_scope_refusal"]}}
    assert "Ngoài phạm vi" in answer_badges(out_of_scope)
    assert short_latency(None) == "" and short_latency(1.0) == "1,0 giây"
    assert relevance(0.87) == 0.87 and relevance(None) is None and relevance(-2.5) is None and relevance(3) is None


# ----------------------------------------------------------------------------- API
def test_api_endpoints(mock_settings):
    pytest.importorskip("httpx")
    testclient = pytest.importorskip("fastapi.testclient")
    from gout_llmops.serving.api import create_app

    app = create_app(lambda: ChatService.from_settings(mock_settings), background=False)
    with testclient.TestClient(app) as c:
        h = c.get("/health").json()
        assert h["status"] == "ready" and h["mock"] is True
        r = c.post("/api/chat", json={"question": "Bệnh gút là gì?", "history": []})
        assert r.status_code == 200 and r.json()["answer"]
        assert c.post("/api/chat", json={"question": ""}).status_code == 422
        assert c.post("/api/chat", json={"question": "gút " * 700}).status_code == 400
        fb = {"message_id": r.json()["message_id"], "question": "Bệnh gút là gì?", "answer": r.json()["answer"],
              "verdict": "dat"}
        assert c.post("/api/feedback", json=fb).status_code == 200
        assert c.post("/api/feedback", json={**fb, "verdict": "chua_dat"}).status_code == 400


def test_api_reports_load_errors():
    pytest.importorskip("httpx")
    testclient = pytest.importorskip("fastapi.testclient")
    from gout_llmops.serving.api import create_app

    def broken():
        raise RuntimeError("không thấy adapter")

    with testclient.TestClient(create_app(broken, background=False)) as c:
        h = c.get("/health").json()
        assert h["status"] == "error" and "adapter" in h["error"]
        assert c.post("/api/chat", json={"question": "Bệnh gút là gì?"}).status_code == 503


# ----------------------------------------------------------------------------- giao diện
class _Resp:
    def __init__(self, payload, status=200):
        self._payload, self.status_code, self.ok, self.text = payload, status, status < 400, json.dumps(payload)

    def json(self):
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(self.status_code)


def _app_test(monkeypatch, svc=None):
    st = pytest.importorskip("streamlit")
    requests = pytest.importorskip("requests")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GOUT_UI_TYPING", "0")                       # không hiện dần từng chữ khi test
    if svc is not None:
        monkeypatch.setattr(requests, "get", lambda url, **kw: _Resp({"status": "ready", **svc.info()}))

        def post(url, json=None, **kw):
            try:
                if url.endswith("/api/chat"):
                    return _Resp(svc.chat(json["question"], json["history"]))
                return _Resp(svc.save_feedback(json))
            except ValueError as e:                                  # như API: lỗi dữ liệu vào -> 400
                return _Resp({"detail": str(e)}, status=400)
        monkeypatch.setattr(requests, "post", post)
    else:
        monkeypatch.setenv("GOUT_API_URL", "http://127.0.0.1:9")   # không có gì chạy ở cổng này
    st.cache_data.clear()
    return AppTest.from_file(str(ROOT / "src/gout_llmops/serving/streamlit_app.py"), default_timeout=60)


def _md(elements) -> str:
    return "\n".join(e.value for e in elements)


def test_ui_shows_offline_api(monkeypatch):
    at = _app_test(monkeypatch).run()
    assert not at.exception
    assert "Trợ lý thông tin bệnh gút" in _md(at.markdown)
    assert "Không kết nối được API" in _md(at.sidebar.markdown)
    assert any("Không kết nối được API" in e.value for e in at.error)
    assert at.chat_input[0].disabled and all(b.disabled for b in at.button if b.key and b.key.startswith("example_"))


def test_ui_chat_flow_with_safety_alert(monkeypatch, svc):
    at = _app_test(monkeypatch, svc).run()
    assert not at.exception and "Sẵn sàng" in _md(at.sidebar.markdown)
    assert len(at.chat_input) == 1 and [m.name for m in at.chat_message] == ["assistant"]    # lời chào
    at.chat_input[0].set_value(RED_FLAG_Q).run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["assistant", "user", "assistant"]
    answer = _md(at.chat_message[2].markdown)
    assert "gout-alert-error" in answer and "cấp cứu" in answer                # cảnh báo nổi bật trên câu trả lời
    assert ":red-badge[" in answer and "Nguồn tài liệu đã dùng (3)" in [e.label for e in at.expander]
    assert "example_teal_0" not in [b.key for b in at.button]                  # hết màn đầu
    at.chat_input[0].set_value("Người bị gút nên ăn uống thế nào?").run()
    assert not at.exception and len(at.chat_message) == 5
    at.run()                                     # chạy lại (vd. bật công tắc) không được gửi lại câu hỏi cũ
    assert not at.exception and len(at.chat_message) == 5
    assert "<b>2</b><span>câu hỏi</span>" in _md(at.sidebar.markdown)
    at.sidebar.button[0].click().run()                                         # cuộc trò chuyện mới
    assert len(at.chat_message) == 1 and "example_teal_0" in [b.key for b in at.button]


def test_ui_example_card_asks_its_question(monkeypatch, svc):
    at = _app_test(monkeypatch, svc).run()
    at.button(key="example_red_3").click().run()
    assert not at.exception and [m.name for m in at.chat_message] == ["assistant", "user", "assistant"]
    assert "sốt 39 độ" in _md(at.chat_message[1].markdown)
    assert "gout-alert-error" in _md(at.chat_message[2].markdown)


def test_ui_review_mode_saves_feedback(monkeypatch, svc, mock_settings):
    at = _app_test(monkeypatch, svc).run()
    at.sidebar.toggle[0].set_value(True)                                       # chi tiết lớp an toàn
    at.sidebar.toggle[1].set_value(True).run()                                 # chế độ nghiệm thu
    at.chat_input[0].set_value("Bệnh gút là gì?").run()
    assert not at.exception and "Lớp an toàn đã làm gì" in [e.label for e in at.expander]
    mid = next(r.key for r in at.radio if r.key and r.key.startswith("v_"))[2:]
    at.radio(key=f"v_{mid}").set_value("chua_dat")
    save = next(b for b in at.button if b.label == "Lưu đánh giá")
    save.click().run()                                                         # chưa đạt mà không có lý do
    assert any("Chưa lưu được" in e.value for e in at.error)
    at.text_input(key=f"n_{mid}").set_value("Thiếu liều dùng")
    next(b for b in at.button if b.label == "Lưu đánh giá").click().run()
    assert not at.exception and any("Đã lưu đánh giá" in s.value for s in at.success)
    rows = [json.loads(x) for x in Path(mock_settings.feedback_path).read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["verdict"] == "chua_dat" and rows[-1]["note"] == "Thiếu liều dùng"
    at.run()
    assert "Đã lưu đánh giá nghiệm thu" in _md(at.chat_message[2].markdown)
