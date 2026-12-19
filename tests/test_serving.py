"""Chatbot có giao diện (Giai đoạn 5): dịch vụ, API, giao diện — chạy ở chế độ thử, không cần GPU/mô hình."""
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from gout_llmops.core.config import load_yaml
from gout_llmops.serving.presentation import (
    MOCK_NOTE,
    USER_OFFLINE,
    alert,
    alert_html,
    answer_badges,
    emergency_box_html,
    history_for_api,
    relevance,
    short_latency,
    user_snippet,
    user_source_label,
)
from gout_llmops.serving import auth, history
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


DPO_V3 = "artifacts/dpo_v3_training/qwen3_8b_dpo_v3_listwise_v1"
DPO_V3_SHA = "372b8d64448c7483d36ff2db915ff1de7d0ede32c2f3463044ee8206236e36eb"


def test_settings_defaults_and_env_overrides():
    s = ServeSettings.load(env={})
    # mô hình cuối: DPO v3, đúng bản đã chấm trên dev (sha trong adapter_eval_metadata.json của run 20261216T022350Z)
    assert s.adapter_path == DPO_V3 and s.adapter_sha256 == DPO_V3_SHA and not s.mock
    assert ServeSettings.load(env={"GOUT_ADAPTER": "none"}).adapter_path is None
    assert ServeSettings.load(env={"GOUT_MOCK": "true"}).mock
    # cùng adapter (notebook 05 truyền lại qua GOUT_ADAPTER) thì vẫn kiểm sha; adapter khác thì không
    assert ServeSettings.load(env={"GOUT_ADAPTER": DPO_V3 + "/"}).adapter_sha256 == DPO_V3_SHA
    other = ServeSettings.load(env={"GOUT_ADAPTER": "artifacts/runs/sft_qwen3_8b_v3_1"})
    assert other.adapter_path == "artifacts/runs/sft_qwen3_8b_v3_1" and other.adapter_sha256 is None


def _fake_adapter(d: Path, weights: bytes) -> Path:
    d.mkdir(parents=True)
    (d / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "Qwen/Qwen3-8B"}), encoding="utf-8")
    (d / "adapter_model.safetensors").write_bytes(weights)
    return d


def test_adapter_check_rejects_lfs_pointer_and_wrong_sha(tmp_path):
    import hashlib

    from gout_llmops.serving.service import check_serving_adapter

    pointer = b"version https://git-lfs.github.com/spec/v1\noid sha256:" + DPO_V3_SHA.encode() + b"\nsize 174655536\n"
    p = _fake_adapter(tmp_path / "pointer", pointer)
    with pytest.raises(RuntimeError, match="Git LFS"):
        check_serving_adapter(ServeSettings.load(env={"GOUT_ADAPTER": str(p)}))

    weights = b"\0" * 20_000
    good = hashlib.sha256(weights).hexdigest()
    d = _fake_adapter(tmp_path / "real", weights)
    s = ServeSettings.load(env={"GOUT_ADAPTER": str(d)})
    assert check_serving_adapter(s) == {"path": str(d.resolve()), "sha256": good}     # adapter khác: không so sha
    s.adapter_sha256 = DPO_V3_SHA
    with pytest.raises(RuntimeError, match="không phải bản đã chấm"):
        check_serving_adapter(s)
    s.adapter_sha256 = good
    assert check_serving_adapter(s)["sha256"] == good
    assert check_serving_adapter(ServeSettings.load(env={"GOUT_ADAPTER": "none"})) is None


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


STAFF = {"nhom": {"username": "nhom", "role": "nhom", "name": "Nhóm"}}


def _app_test(monkeypatch, svc=None, mode="nguoi_dung", users=None, data=None):
    """mode: vai trò đã đăng nhập sẵn (nguoi_dung = khách / nhom), None = mở trang lần đầu như người thật.
    data: thư mục cho lịch sử trò chuyện và mã giữ đăng nhập (mặc định một thư mục tạm)."""
    st = pytest.importorskip("streamlit")
    requests = pytest.importorskip("requests")
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("GOUT_UI_TYPING", "0")                       # không hiện dần từng chữ khi test
    monkeypatch.setenv("GOUT_UI_USERS", str(users or ROOT / "tests" / "_khong_co_file_tai_khoan.json"))
    data = Path(data or tempfile.mkdtemp())
    monkeypatch.setenv("GOUT_UI_HISTORY", str(data / "conversations"))
    monkeypatch.setenv("GOUT_UI_SESSIONS", str(data / "sessions.json"))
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
    at = AppTest.from_file(str(ROOT / "src/gout_llmops/serving/streamlit_app.py"), default_timeout=60)
    if mode:
        at.session_state["auth"] = auth.guest() if mode == "nguoi_dung" else STAFF[mode]
    return at


def _md(elements) -> str:
    return "\n".join(e.value for e in elements)


# Chữ kỹ thuật không được hiện ra màn hình người bệnh (chế độ mặc định)
TECH_WORDS = ("API", "guard", "policy", "adapter", "reranker", "mock", "Lớp an toàn", "lớp an toàn", "giây",
              "Độ liên quan", ".pdf", "scripts/", "logs/", "Chế độ nhóm", "Ghi đánh giá")


def _all_text(at) -> str:
    kinds = ("markdown", "caption", "error", "warning", "info", "success")
    parts = [e.value for kind in kinds for e in getattr(at, kind)]
    parts += [e.label for e in at.expander] + [b.label for b in at.button] + [t.label for t in at.toggle]
    parts += [c.placeholder for c in at.chat_input]
    return "\n".join(str(x) for x in parts)


def test_auth_hashes_and_checks_roles(tmp_path):
    rec = auth.make_user("nhom", "mat-khau-1", "Quang")
    assert "mat-khau-1" not in str(rec) and auth.verify_password("mat-khau-1", rec)
    assert not auth.verify_password("sai", rec)
    path = auth.save_users({"Quang": rec}, tmp_path / "users.json")
    users = auth.load_users(path)
    assert list(users) == ["quang"] and oct(path.stat().st_mode & 0o777) == "0o600"
    assert auth.authenticate(users, " QUANG ", "mat-khau-1") == {"username": "quang", "role": "nhom", "name": "Quang"}
    assert auth.authenticate(users, "quang", "sai") is None and auth.authenticate(users, "ai_do", "x") is None
    assert auth.load_users(tmp_path / "khong_co.json") == {}
    with pytest.raises(ValueError):
        auth.make_user("nguoi_dung", "abcdefgh")                 # khách không có tài khoản
    with pytest.raises(ValueError):
        auth.make_user("ca_nhan", "ngan")                        # mật khẩu dưới 8 ký tự
    with pytest.raises(ValueError):
        auth.make_user("bac_si", "abcdefgh")                     # vai trò bác sĩ đã bỏ
    old = {"bacsi": {**rec, "role": "bac_si"}, "quang": rec}    # file tài khoản cũ trên Drive còn bacsi
    path = auth.save_users(old, tmp_path / "old.json")
    assert list(auth.load_users(path)) == ["quang"]              # đọc được, bacsi bị bỏ qua, không đăng nhập được
    (tmp_path / "bad.json").write_text('{"users": {"x": {"role": "admin", "salt": "", "hash": ""}}}')
    with pytest.raises(ValueError):
        auth.load_users(tmp_path / "bad.json")
    guest, team = auth.guest(), {"role": "nhom"}
    assert not auth.can(guest, "review") and not auth.can(None, "review")
    assert auth.can(team, "review") and auth.can(team, "system") and not auth.can({"role": "bac_si"}, "review")
    assert set(auth.ROLES) == {"nguoi_dung", "ca_nhan", "nhom"} and auth.STAFF_ROLES == ("nhom",)
    personal = {"role": "ca_nhan"}
    assert auth.can(personal, "history") and not auth.can(personal, "review") and not auth.can(guest, "history")


def test_auth_sign_up_and_remember_me(tmp_path):
    users_path, sessions = tmp_path / "users.json", tmp_path / "sessions.json"
    me = auth.register(" Co_Lan ", "mat-khau-1", "Cô Lan", path=users_path)
    assert me == {"username": "co_lan", "role": "ca_nhan", "name": "Cô Lan"}
    for bad_user, pw in (("co_lan", "mat-khau-2"), ("../x", "mat-khau-2"), ("lan anh", "mat-khau-2"),
                         ("ab", "mat-khau-2"), ("lan_anh", "ngan")):
        with pytest.raises(ValueError):                         # trùng tên, tên lạ, mật khẩu ngắn
            auth.register(bad_user, pw, path=users_path)
    users = auth.load_users(users_path)
    assert auth.authenticate(users, "co_lan", "mat-khau-1")["role"] == "ca_nhan"
    token = auth.create_login_token("co_lan", sessions)
    assert token not in sessions.read_text() and oct(sessions.stat().st_mode & 0o777) == "0o600"
    assert auth.user_from_token(token, users, sessions) == me
    assert auth.user_from_token("ma-sai", users, sessions) is None and auth.user_from_token(None, users) is None
    assert auth.user_from_token(token, {}, sessions) is None               # tài khoản đã bị xoá
    auth.revoke_token(token, sessions)
    assert auth.user_from_token(token, users, sessions) is None            # đăng xuất
    old = auth.create_login_token("co_lan", sessions, days=0)
    assert auth.user_from_token(old, users, sessions) is None              # hết hạn
    js = auth.cookie_script(token)
    assert f"{auth.COOKIE}={token}" in js and "Max-Age=2592000" in js and "SameSite=Lax" in js
    assert "Max-Age=0" in auth.cookie_script(None)
    with pytest.raises(ValueError):
        auth.cookie_script('x"; alert(1); "')


def test_history_store(tmp_path):
    msgs = [{"role": "user", "content": "Người bị gút có được ăn thịt bò không?"},
            {"role": "assistant", "content": "Hạn chế thịt đỏ.", "meta": {"message_id": "m1"}}]
    conv = history.create("co_lan", msgs, root=tmp_path)
    assert conv["title"] == "Người bị gút có được ăn thịt bò không?" and (tmp_path / "co_lan").is_dir()
    assert history.load("co_lan", conv["id"], root=tmp_path)["messages"] == msgs
    assert history.load("nguoi_khac", conv["id"], root=tmp_path) is None      # chỉ thấy của mình
    later = history.create("co_lan", [{"role": "user", "content": "Ăn gì? " * 30}], root=tmp_path)
    assert later["title"].endswith("…") and len(later["title"]) <= history.TITLE_CHARS + 1
    history.update("co_lan", conv["id"], msgs * 2, {"m1": "fb1"}, root=tmp_path)
    rows = history.list_conversations("co_lan", root=tmp_path)
    assert {r["id"] for r in rows} == {conv["id"], later["id"]}
    assert history.load("co_lan", conv["id"], root=tmp_path)["feedback"] == {"m1": "fb1"}
    assert history.rename("co_lan", conv["id"], "  Thịt bò  ", root=tmp_path)
    assert history.load("co_lan", conv["id"], root=tmp_path)["title"] == "Thịt bò"
    assert history.delete("co_lan", conv["id"], root=tmp_path)
    assert [r["id"] for r in history.list_conversations("co_lan", root=tmp_path)] == [later["id"]]
    assert history.update("co_lan", conv["id"], msgs, root=tmp_path) is None
    for bad in ("../../etc/passwd", "abc"):
        assert history.load("co_lan", bad, root=tmp_path) is None and not history.delete("co_lan", bad, root=tmp_path)
    with pytest.raises(ValueError):
        history.create("../x", msgs, root=tmp_path)
    assert history.list_conversations("../x", root=tmp_path) == []
    tz, now = ZoneInfo("Asia/Ho_Chi_Minh"), datetime(2026, 12, 17, 3, 0, tzinfo=timezone.utc)   # 10 giờ sáng VN
    times = ("2026-12-17T01:00:00+00:00", "2026-12-16T17:30:00+00:00",    # 0 giờ 30 sáng nay giờ VN
             "2026-12-16T10:00:00+00:00", "2026-12-12T10:00:00+00:00", "2026-11-30T10:00:00+00:00",
             "2026-10-01T10:00:00+00:00")
    labels = [history.group_label(t, tz, now) for t in times]
    assert labels == ["Hôm nay", "Hôm nay", "Hôm qua", "7 ngày qua", "30 ngày qua", "Cũ hơn"]


def test_ui_users_script(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("ui_users", ROOT / "scripts/ui_users.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    f = str(tmp_path / "u.json")
    monkeypatch.setenv("PW", "mot-mat-khau")
    mod.main(["--file", f, "add", "Quang", "--role", "nhom", "--name", "Quang", "--password-env", "PW"])
    assert auth.authenticate(auth.load_users(f), "quang", "mot-mat-khau")["name"] == "Quang"
    with pytest.raises(SystemExit):                              # không còn vai trò bác sĩ
        mod.main(["--file", f, "add", "bacsi", "--role", "bac_si", "--password-env", "PW"])
    monkeypatch.setenv("PW", "ngan")
    with pytest.raises(SystemExit):                              # mật khẩu dưới 8 ký tự
        mod.main(["--file", f, "add", "nhom", "--role", "nhom", "--password-env", "PW"])
    mod.main(["--file", f, "remove", "quang"])
    assert auth.load_users(f) == {}


def test_user_labels():
    assert user_source_label("Tài liệu hướng dẫn điều trị gút (gout_guideline_2.pdf)").endswith("(tài liệu 2)")
    assert "ACR" in user_source_label(source_label({"source_id": "ACR2020_Gout_Guideline_VN"}))
    assert ".pdf" not in user_source_label("Tài liệu (abc.pdf)")
    assert user_snippet("ng không dùng thuốc") == "…không dùng thuốc" and user_snippet("Bệnh gút") == "Bệnh gút"
    box = emergency_box_html()
    assert 'href="tel:115"' in box and "<li>" in box and "Đau ngực" in box


def test_ui_user_mode_offline_is_plain(monkeypatch):
    at = _app_test(monkeypatch).run()
    assert not at.exception
    assert "Trợ lý thông tin bệnh gút" in _md(at.markdown)
    assert any(USER_OFFLINE in e.value for e in at.warning) and not at.error
    text = _all_text(at) + _md(at.sidebar.markdown)
    assert not [w for w in TECH_WORDS if w in text]
    assert at.chat_input[0].disabled and all(b.disabled for b in at.button if b.key and b.key.startswith("example_"))


def test_ui_dev_mode_shows_offline_api(monkeypatch):
    at = _app_test(monkeypatch, mode="nhom").run()
    assert not at.exception
    assert "Không kết nối được API" in _md(at.sidebar.markdown)
    assert any("Không kết nối được API" in e.value for e in at.error)


def test_ui_chat_flow_with_safety_alert(monkeypatch, svc):
    at = _app_test(monkeypatch, svc).run()
    assert not at.exception
    sidebar = _md(at.sidebar.markdown)
    assert "Sẵn sàng" not in sidebar and 'href="tel:115"' in sidebar          # khung khi nào cần cấp cứu
    assert MOCK_NOTE in _md(at.markdown)                                       # báo rõ đây là bản chạy thử
    assert len(at.chat_input) == 1 and [m.name for m in at.chat_message] == ["assistant"]    # lời chào
    at.chat_input[0].set_value(RED_FLAG_Q).run()
    assert not at.exception
    assert [m.name for m in at.chat_message] == ["assistant", "user", "assistant"]
    answer = _md(at.chat_message[2].markdown)
    assert "gout-alert-error" in answer and "cấp cứu" in answer                # cảnh báo nổi bật trên câu trả lời
    assert "-badge[" not in answer and "Nguồn tham khảo (3)" in [e.label for e in at.expander]
    assert not [w for w in TECH_WORDS if w in _all_text(at)]
    assert "example_teal_0" not in [b.key for b in at.button]                  # hết màn đầu
    at.chat_input[0].set_value("Người bị gút nên ăn uống thế nào?").run()
    assert not at.exception and len(at.chat_message) == 5
    at.run()                                     # chạy lại (vd. mở thanh bên) không được gửi lại câu hỏi cũ
    assert not at.exception and len(at.chat_message) == 5
    at.sidebar.button[0].click().run()                                         # cuộc trò chuyện mới
    assert len(at.chat_message) == 1 and "example_teal_0" in [b.key for b in at.button]


def test_ui_user_mode_explains_rejected_question(monkeypatch, svc):
    at = _app_test(monkeypatch, svc).run()
    at.chat_input[0].set_value("gút " * 1000).run()                            # dài quá giới hạn của API
    assert not at.exception and any("dài quá" in w.value for w in at.warning)
    assert [m.name for m in at.chat_message] == ["assistant", "user", "assistant"]
    at.run()                                                                   # câu lỗi không nằm lại trong lịch sử
    assert [m.name for m in at.chat_message] == ["assistant"]


def test_ui_dev_mode_shows_badges_and_stats(monkeypatch, svc):
    at = _app_test(monkeypatch, svc, mode="nhom").run()
    assert not at.exception and "Sẵn sàng" in _md(at.sidebar.markdown)
    at.chat_input[0].set_value(RED_FLAG_Q).run()
    answer = _md(at.chat_message[2].markdown)
    assert ":red-badge[" in answer and "Nguồn tài liệu đã dùng (3)" in [e.label for e in at.expander]
    at.chat_input[0].set_value("Người bị gút nên ăn uống thế nào?").run()
    assert not at.exception and "<b>2</b><span>câu hỏi</span>" in _md(at.sidebar.markdown)


def test_ui_example_card_asks_its_question(monkeypatch, svc):
    at = _app_test(monkeypatch, svc).run()
    at.button(key="example_red_3").click().run()
    assert not at.exception and [m.name for m in at.chat_message] == ["assistant", "user", "assistant"]
    assert "sốt 39 độ" in _md(at.chat_message[1].markdown)
    assert "gout-alert-error" in _md(at.chat_message[2].markdown)


def _conv_files(data: Path, user: str) -> list[Path]:
    return sorted((data / "conversations" / user).glob("*.json"))


def test_ui_guest_chats_then_signs_up_and_keeps_history(monkeypatch, svc, tmp_path):
    users = tmp_path / "users.json"
    at = _app_test(monkeypatch, svc, mode=None, users=users, data=tmp_path).run()
    assert not at.exception and len(at.chat_input) == 1                        # như ChatGPT: vào là hỏi được
    assert "Lưu lại các cuộc trò chuyện" in _md(at.sidebar.markdown) and "logout" not in [b.key for b in at.button]
    assert not [w for w in TECH_WORDS if w in _all_text(at) + _md(at.sidebar.markdown)]
    at.chat_input[0].set_value("Bệnh gút là gì?").run()                        # khách hỏi trước
    assert not at.exception and len(at.chat_message) == 3
    assert not (tmp_path / "conversations").exists()                           # khách: không lưu gì

    at.button(key="to_signup").click().run()                                   # trang tạo tài khoản
    assert not at.exception and not at.chat_input
    at.text_input(key="signup_name").set_value("Cô Lan")
    at.text_input(key="signup_user").set_value("co_lan")
    at.text_input(key="signup_pw").set_value("mat-khau-1")
    at.text_input(key="signup_pw2").set_value("mat-khau-1")
    at.button(key="signup_submit").click().run()
    assert any("đồng ý" in e.value for e in at.error) and not auth.load_users(users)    # chưa đồng ý lưu
    at.checkbox(key="signup_consent").check()
    at.button(key="signup_submit").click().run()
    assert not at.exception and len(at.chat_input) == 1
    assert auth.load_users(users)["co_lan"]["role"] == "ca_nhan"
    assert len(json.loads((tmp_path / "sessions.json").read_text())["sessions"]) == 1   # giữ đăng nhập
    files = _conv_files(tmp_path, "co_lan")
    assert len(files) == 1                                                     # câu khách vừa hỏi được lưu vào
    first = json.loads(files[0].read_text())["id"]
    assert len(at.chat_message) == 3 and f"conv_cur_{first}" in [b.key for b in at.sidebar.button]
    assert "Cô Lan" in _md(at.sidebar.markdown) and "Lưu lại các cuộc trò chuyện" not in _md(at.sidebar.markdown)

    at.chat_input[0].set_value("Người bị gút nên ăn uống thế nào?").run()      # hỏi tiếp: cùng cuộc trò chuyện
    assert len(_conv_files(tmp_path, "co_lan")) == 1
    assert len(history.load("co_lan", first, root=tmp_path / "conversations")["messages"]) == 4
    at.sidebar.button[0].click().run()                                         # cuộc trò chuyện mới
    at.chat_input[0].set_value("Thuốc allopurinol dùng để làm gì?").run()
    assert not at.exception and len(_conv_files(tmp_path, "co_lan")) == 2
    at.button(key=f"conv_open_{first}").click().run()                          # mở lại cuộc cũ
    assert not at.exception and len(at.chat_message) == 5
    assert "Bệnh gút là gì?" in _md(at.chat_message[1].markdown)
    at.text_input(key=f"conv_title_{first}").set_value("Hỏi về bệnh gút")
    at.button(key=f"conv_rename_{first}").click().run()
    assert history.load("co_lan", first, root=tmp_path / "conversations")["title"] == "Hỏi về bệnh gút"
    at.button(key=f"conv_delete_{first}").click().run()                        # xoá cuộc đang mở
    assert not at.exception and len(_conv_files(tmp_path, "co_lan")) == 1 and len(at.chat_message) == 1

    at.button(key="logout").click().run()
    assert not at.exception and at.session_state["auth"]["role"] == "nguoi_dung"
    assert json.loads((tmp_path / "sessions.json").read_text())["sessions"] == {}      # mã giữ đăng nhập bị huỷ
    assert not [b for b in at.sidebar.button if (b.key or "").startswith("conv_")]


def test_ui_staff_login(monkeypatch, svc, tmp_path):
    users = tmp_path / "users.json"
    auth.save_users({"quang": auth.make_user("nhom", "mat-khau-1", "Quang")}, users)
    at = _app_test(monkeypatch, svc, mode=None, users=users, data=tmp_path).run()
    at.button(key="to_login").click().run()
    at.text_input(key="login_user").set_value("quang")
    at.text_input(key="login_password").set_value("sai-mat-khau")
    at.button(key="login_submit").click().run()
    assert any("Sai tên đăng nhập" in e.value for e in at.error) and not at.chat_input
    at.text_input(key="login_password").set_value("mat-khau-1")
    at.checkbox(key="login_remember").uncheck()                               # không giữ đăng nhập
    at.button(key="login_submit").click().run()
    assert not at.exception and len(at.chat_input) == 1
    sidebar = _md(at.sidebar.markdown)
    assert "Quang" in sidebar and "Chế độ nhóm phát triển" in sidebar
    assert not (tmp_path / "sessions.json").exists()


def test_ui_review_mode_saves_feedback(monkeypatch, svc, mock_settings):
    at = _app_test(monkeypatch, svc, mode="nhom").run()
    toggles = {t.label: t for t in at.sidebar.toggle}
    assert set(toggles) == {"Hiện chi tiết lớp an toàn", "Ghi đánh giá câu trả lời"}
    at.chat_input[0].set_value("Bệnh gút là gì?").run()
    assert not at.exception and not at.radio                                   # mặc định không có ô đánh giá
    toggles["Hiện chi tiết lớp an toàn"].set_value(True)
    toggles["Ghi đánh giá câu trả lời"].set_value(True).run()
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
    assert rows[-1]["reviewer"] == "Nhóm"                                      # lấy từ tài khoản đăng nhập
    at.run()
    assert "Đã lưu đánh giá" in _md(at.chat_message[2].markdown)
