"""Đăng nhập và phân quyền đơn giản cho giao diện chatbot (giống ChatGPT: không đăng nhập vẫn hỏi được, đăng nhập
thì lưu lịch sử trò chuyện).

Vai trò:
  - nguoi_dung: khách, không có tài khoản. Hỏi đáp bình thường, không lưu lịch sử (tải lại trang là mất).
  - ca_nhan:    tài khoản người bệnh, người nhà tự tạo ở trang "Tạo tài khoản". Lưu và mở lại cuộc trò chuyện cũ.
  - nhom:       nhóm phát triển: thêm trạng thái API, cấu hình đang chạy, nhãn kỹ thuật dưới câu trả lời, chi tiết
                lớp an toàn và (bật khi cần) ô ghi đánh giá Đạt / Chưa đạt.
Tài khoản nhóm chỉ tạo được bằng scripts/ui_users.py (hoặc notebook 05), không tự đăng ký được.
Không có vai trò bác sĩ riêng: bác sĩ góp ý theo từng phần việc của nhóm, không chấm từng câu trên giao diện. Tài khoản
vai trò bac_si cũ (đã bỏ) còn trong file thì bị bỏ qua khi đọc, không đăng nhập được nữa.

Tài khoản nằm trong một file JSON trên máy chủ (mặc định .streamlit/ui_users.json, không đưa lên git; đổi bằng
GOUT_UI_USERS). Mật khẩu chỉ lưu dạng băm PBKDF2-SHA256 có salt.

"Giữ đăng nhập": một mã ngẫu nhiên lưu ở cookie trình duyệt (30 ngày); máy chủ chỉ giữ bản băm SHA-256 của mã trong
.streamlit/ui_sessions.json (GOUT_UI_SESSIONS). Đăng xuất là xoá mã ở cả hai phía.

Giới hạn (đủ cho demo, không phải hệ thống đăng nhập thật):
  - không khoá tài khoản khi nhập sai nhiều lần, không giới hạn số tài khoản tạo mới, không có "quên mật khẩu";
  - cookie do JavaScript đặt nên không có cờ HttpOnly;
  - API (cổng 8000) chỉ nghe trên 127.0.0.1, nên người ngoài chỉ vào được qua giao diện; phân quyền nằm ở giao diện.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_USERS_FILE = ROOT / ".streamlit" / "ui_users.json"
DEFAULT_SESSIONS_FILE = ROOT / ".streamlit" / "ui_sessions.json"
ROLES: dict[str, str] = {"nguoi_dung": "Khách", "ca_nhan": "Tài khoản cá nhân", "nhom": "Nhóm phát triển"}
SELF_SERVICE_ROLE = "ca_nhan"                       # vai trò duy nhất tự đăng ký được
STAFF_ROLES = ("nhom",)
RETIRED_ROLES = frozenset({"bac_si"})               # vai trò đã bỏ: tài khoản cũ bị bỏ qua khi đọc
ACCOUNT_ROLES = (SELF_SERVICE_ROLE, *STAFF_ROLES)
# Quyền của từng vai trò. Giao diện chỉ hỏi can(role, quyền), không so tên vai trò trực tiếp.
PERMISSIONS: dict[str, frozenset[str]] = {
    "nguoi_dung": frozenset(),
    "ca_nhan": frozenset({"history"}),
    "nhom": frozenset({"history", "review", "safety_details", "system"}),
}
USERNAME_RE = re.compile(r"[a-z0-9][a-z0-9_.-]{2,31}")
USERNAME_RULE = "Tên đăng nhập dài 3–32 ký tự, chỉ gồm chữ không dấu, số, dấu chấm, gạch dưới hoặc gạch ngang."
MIN_PASSWORD = 8
COOKIE = "gout_phien"
SESSION_DAYS = 30
ITERATIONS = 200_000
_DUMMY = {"salt": "00" * 16, "hash": "00" * 32, "iterations": ITERATIONS}   # để sai tên và sai mật khẩu tốn ngang nhau


_LOCK = threading.Lock()      # các phiên Streamlit chạy chung một tiến trình: tránh hai người ghi file cùng lúc


def users_file(env: dict[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("GOUT_UI_USERS") or DEFAULT_USERS_FILE)


def sessions_file(env: dict[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("GOUT_UI_SESSIONS") or DEFAULT_SESSIONS_FILE)


def normalize(username: str) -> str:
    return (username or "").strip().lower()


def valid_username(username: str) -> bool:
    return bool(USERNAME_RE.fullmatch(username or ""))


def hash_password(password: str, *, salt: bytes | None = None, iterations: int = ITERATIONS) -> dict[str, Any]:
    if not password:
        raise ValueError("Mật khẩu đang trống")
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return {"salt": salt.hex(), "hash": digest.hex(), "iterations": iterations}


def verify_password(password: str, record: dict[str, Any]) -> bool:
    salt = bytes.fromhex(record["salt"])
    digest = hashlib.pbkdf2_hmac("sha256", (password or "").encode("utf-8"), salt, int(record["iterations"]))
    return hmac.compare_digest(digest.hex(), record["hash"])


def make_user(role: str, password: str, name: str | None = None) -> dict[str, Any]:
    if role not in ACCOUNT_ROLES:
        raise ValueError(f"Vai trò phải là một trong {ACCOUNT_ROLES}")
    if len(password or "") < MIN_PASSWORD:
        raise ValueError(f"Mật khẩu cần ít nhất {MIN_PASSWORD} ký tự.")
    return {"role": role, "name": (name or "").strip() or None, **hash_password(password)}


def load_users(path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """{tên đăng nhập: bản ghi}. Không có file thì rỗng (chỉ dùng được vai trò người dùng)."""
    p = Path(path) if path else users_file()
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    users = {u: r for u, r in data.get("users", data).items() if r.get("role") not in RETIRED_ROLES}
    bad = [u for u, r in users.items() if r.get("role") not in ACCOUNT_ROLES or not {"salt", "hash"} <= set(r)]
    if bad:
        raise ValueError(f"{p}: tài khoản sai định dạng: {bad}")
    return {normalize(u): r for u, r in users.items()}


def _write_private(p: Path, data: dict[str, Any]) -> Path:
    """Ghi JSON chỉ chủ máy đọc được (quyền 600), thay file một lần để không ai đọc phải file ghi dở."""
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with contextlib.suppress(OSError):          # Google Drive trên Colab không cho đổi quyền file
        os.chmod(tmp, 0o600)
    tmp.replace(p)
    return p


def save_users(users: dict[str, dict[str, Any]], path: str | Path | None = None) -> Path:
    return _write_private(Path(path) if path else users_file(), {"users": users})


def register(username: str, password: str, name: str | None = None,
             path: str | Path | None = None) -> dict[str, Any]:
    """Tự tạo tài khoản cá nhân (trang "Tạo tài khoản"). Lỗi ValueError mang lời báo đưa thẳng cho người dùng."""
    u = normalize(username)
    if not valid_username(u):
        raise ValueError(USERNAME_RULE)
    record = make_user(SELF_SERVICE_ROLE, password, name)
    p = Path(path) if path else users_file()
    with _LOCK:
        users = load_users(p)
        if u in users:
            raise ValueError("Tên đăng nhập này đã có người dùng, bạn chọn tên khác nhé.")
        users[u] = record
        save_users(users, p)
    return {"username": u, "role": record["role"], "name": record["name"] or u}


def authenticate(users: dict[str, dict[str, Any]], username: str, password: str) -> dict[str, Any] | None:
    """Phiên đăng nhập {username, role, name} nếu đúng, None nếu sai (không nói sai tên hay sai mật khẩu)."""
    u = normalize(username)
    record = users.get(u)
    ok = verify_password(password, record or _DUMMY)
    if not (record and ok):
        return None
    return {"username": u, "role": record["role"], "name": record.get("name") or u}


# ----------------------------------------------------------------------------- giữ đăng nhập
def _token_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _load_sessions(p: Path) -> dict[str, dict[str, Any]]:
    if not p.is_file():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8")).get("sessions", {})
    except ValueError:
        return {}


def create_login_token(username: str, path: str | Path | None = None, days: int = SESSION_DAYS) -> str:
    """Mã cho cookie "giữ đăng nhập". Máy chủ chỉ lưu bản băm, kèm hạn dùng."""
    token = secrets.token_urlsafe(32)
    p = Path(path) if path else sessions_file()
    now = time.time()
    with _LOCK:
        sessions = {k: v for k, v in _load_sessions(p).items() if v.get("expires", 0) > now}   # bỏ mã hết hạn
        sessions[_token_key(token)] = {"username": normalize(username), "expires": now + days * 86400}
        _write_private(p, {"sessions": sessions})
    return token


def user_from_token(token: str | None, users: dict[str, dict[str, Any]],
                    path: str | Path | None = None) -> dict[str, Any] | None:
    """Phiên đăng nhập từ cookie, None nếu mã sai, hết hạn hoặc tài khoản đã bị xoá."""
    if not isinstance(token, str) or not token:
        return None
    entry = _load_sessions(Path(path) if path else sessions_file()).get(_token_key(token))
    if not entry or entry.get("expires", 0) <= time.time():
        return None
    record = users.get(entry["username"])
    if not record:
        return None
    return {"username": entry["username"], "role": record["role"], "name": record.get("name") or entry["username"]}


def revoke_token(token: str | None, path: str | Path | None = None) -> None:
    if not isinstance(token, str) or not token:
        return
    p = Path(path) if path else sessions_file()
    with _LOCK:
        sessions = _load_sessions(p)
        if sessions.pop(_token_key(token), None) is not None:
            _write_private(p, {"sessions": sessions})


def cookie_script(token: str | None, days: int = SESSION_DAYS) -> str:
    """JavaScript đặt (token) hoặc xoá (None) cookie giữ đăng nhập; chạy bằng st.html(..., unsafe_allow_javascript)."""
    if token is None:
        return f'<script>document.cookie = "{COOKIE}=; Max-Age=0; Path=/; SameSite=Lax";</script>'
    if not re.fullmatch(r"[A-Za-z0-9_-]+", token):
        raise ValueError("token không hợp lệ")
    return (f'<script>document.cookie = "{COOKIE}={token}; Max-Age={days * 86400}; Path=/; SameSite=Lax"'
            ' + (location.protocol === "https:" ? "; Secure" : "");</script>')


def guest() -> dict[str, Any]:
    return {"username": None, "role": "nguoi_dung", "name": None}


def can(session: dict[str, Any] | None, permission: str) -> bool:
    return permission in PERMISSIONS.get((session or {}).get("role", ""), frozenset())
