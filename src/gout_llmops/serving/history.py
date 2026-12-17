"""Lịch sử trò chuyện của người đã đăng nhập (như ChatGPT, Gemini). Khách không được lưu gì.

Mỗi cuộc trò chuyện là một file JSON: <thư mục>/<tên đăng nhập>/<id>.json. Thư mục mặc định artifacts/conversations/
(không đưa lên git; đổi bằng GOUT_UI_HISTORY; notebook 05 chép lên Drive). Một file gồm:
  id, title (câu hỏi đầu, rút gọn; người dùng đổi được), created_at, updated_at (giờ UTC),
  messages (đúng như st.session_state.messages: câu hỏi, câu trả lời cuối kèm nguồn và kết quả lớp an toàn),
  feedback ({message_id: feedback_id}: câu nào bác sĩ đã nghiệm thu).
Chỉ giao diện đọc và ghi các file này; người dùng chỉ thấy thư mục của chính mình.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any

from gout_llmops.serving.auth import valid_username

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DIR = ROOT / "artifacts" / "conversations"
TITLE_CHARS = 60
_ID_RE = re.compile(r"[0-9a-f]{16}")


def history_dir(env: dict[str, str] | None = None) -> Path:
    env = os.environ if env is None else env
    return Path(env.get("GOUT_UI_HISTORY") or DEFAULT_DIR)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _user_dir(username: str, root: Path | None) -> Path:
    if not valid_username(username):                    # tên đăng nhập là tên thư mục: chặn "../"
        raise ValueError(f"Tên đăng nhập không hợp lệ: {username!r}")
    return (root or history_dir()) / username


def _path(username: str, conv_id: str, root: Path | None) -> Path:
    if not _ID_RE.fullmatch(conv_id or ""):
        raise ValueError(f"Mã cuộc trò chuyện không hợp lệ: {conv_id!r}")
    return _user_dir(username, root) / f"{conv_id}.json"


def title_from(messages: list[dict[str, Any]]) -> str:
    """Tên mặc định: câu hỏi đầu tiên, cắt ở ranh giới từ."""
    first = next((m["content"] for m in messages if m.get("role") == "user"), "")
    text = " ".join(str(first).split()) or "Cuộc trò chuyện mới"
    if len(text) <= TITLE_CHARS:
        return text
    return text[:TITLE_CHARS].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


def _write(p: Path, conv: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(conv, ensure_ascii=False) + "\n", encoding="utf-8")
    with contextlib.suppress(OSError):          # Google Drive trên Colab không cho đổi quyền file
        os.chmod(tmp, 0o600)
    tmp.replace(p)


def create(username: str, messages: list[dict[str, Any]], feedback: dict[str, Any] | None = None,
           root: Path | None = None) -> dict[str, Any]:
    now = _now()
    conv = {"id": secrets.token_hex(8), "title": title_from(messages), "created_at": now, "updated_at": now,
            "messages": messages, "feedback": feedback or {}}
    _write(_path(username, conv["id"], root), conv)
    return conv


def load(username: str, conv_id: str, root: Path | None = None) -> dict[str, Any] | None:
    try:
        p = _path(username, conv_id, root)
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def update(username: str, conv_id: str, messages: list[dict[str, Any]], feedback: dict[str, Any] | None = None,
           root: Path | None = None) -> dict[str, Any] | None:
    """Ghi lại tin nhắn của một cuộc trò chuyện đã có (giữ tên và ngày tạo). None nếu nó đã bị xoá."""
    conv = load(username, conv_id, root)
    if conv is None:
        return None
    conv.update(messages=messages, feedback=feedback or {}, updated_at=_now())
    _write(_path(username, conv_id, root), conv)
    return conv


def rename(username: str, conv_id: str, title: str, root: Path | None = None) -> bool:
    conv = load(username, conv_id, root)
    title = " ".join((title or "").split())[:120]
    if conv is None or not title:
        return False
    conv["title"] = title
    _write(_path(username, conv_id, root), conv)
    return True


def delete(username: str, conv_id: str, root: Path | None = None) -> bool:
    try:
        _path(username, conv_id, root).unlink()
        return True
    except (ValueError, OSError):
        return False


def list_conversations(username: str, root: Path | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """Các cuộc trò chuyện mới nhất trước: [{id, title, updated_at}]."""
    try:
        d = _user_dir(username, root)
    except ValueError:
        return []
    rows = []
    for p in d.glob("*.json") if d.is_dir() else ():
        try:
            c = json.loads(p.read_text(encoding="utf-8"))
            rows.append({"id": c["id"], "title": c.get("title") or "Cuộc trò chuyện", "updated_at": c["updated_at"]})
        except (ValueError, KeyError, OSError):
            continue                                     # file hỏng thì bỏ qua, không làm sập thanh bên
    rows.sort(key=lambda r: r["updated_at"], reverse=True)
    return rows[:limit]


def group_label(updated_at: str, tz: tzinfo, now: datetime | None = None) -> str:
    """Nhóm ở thanh bên như ChatGPT: Hôm nay / Hôm qua / 7 ngày qua / 30 ngày qua / Cũ hơn (theo giờ người xem)."""
    day = datetime.fromisoformat(updated_at).astimezone(tz).date()
    today = (now or datetime.now(timezone.utc)).astimezone(tz).date()
    if day >= today:
        return "Hôm nay"
    if day == today - timedelta(days=1):
        return "Hôm qua"
    if day > today - timedelta(days=7):
        return "7 ngày qua"
    if day > today - timedelta(days=30):
        return "30 ngày qua"
    return "Cũ hơn"
