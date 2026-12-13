"""Chạy API + giao diện chatbot ở tiến trình nền. Dùng cho scripts/run_chatbot.py và notebook Colab 05.

Link công khai (để mở trên máy khác, gửi giảng viên, bác sĩ) đi qua Cloudflare Quick Tunnel: không cần tài khoản,
link dạng https://<ngẫu nhiên>.trycloudflare.com và chỉ sống khi tiến trình còn chạy.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
UI_SCRIPT = SRC / "gout_llmops" / "serving" / "streamlit_app.py"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
_TUNNEL_URL = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")


def _env(extra: dict[str, str | None] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC), env.get("PYTHONPATH", "")) if p)
    env.update({k: str(v) for k, v in (extra or {}).items() if v is not None})
    return env


def _spawn(cmd: list[str], log_path: str | Path, env: dict[str, str]) -> subprocess.Popen:
    log = ROOT / log_path
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as f:   # tiến trình con giữ bản sao của file handle
        return subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)


def start_api(port: int = 8000, *, mock: bool = False, adapter: str | None = None, host: str = "127.0.0.1",
              log_path: str = "logs/chatbot_api.log") -> subprocess.Popen:
    extra = {"GOUT_MOCK": "1" if mock else None, "GOUT_ADAPTER": adapter}
    cmd = [sys.executable, "-m", "uvicorn", "gout_llmops.serving.api:app", "--host", host, "--port", str(port)]
    return _spawn(cmd, log_path, _env(extra))


def start_ui(port: int = 8501, *, api_url: str = "http://127.0.0.1:8000", host: str = "127.0.0.1",
             log_path: str = "logs/chatbot_ui.log") -> subprocess.Popen:
    cmd = [sys.executable, "-m", "streamlit", "run", str(UI_SCRIPT), "--server.port", str(port),
           "--server.address", host, "--server.headless", "true", "--browser.gatherUsageStats", "false",
           "--client.toolbarMode", "viewer"]   # ẩn nút Deploy và menu dành cho lập trình viên
    return _spawn(cmd, log_path, _env({"GOUT_API_URL": api_url}))


def get_health(api_url: str, timeout: float = 5) -> dict[str, Any]:
    with urllib.request.urlopen(f"{api_url.rstrip('/')}/health", timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_ready(api_url: str, *, proc: subprocess.Popen | None = None, timeout: float = 1800, poll: float = 5,
               log: Callable[[str], None] = print) -> dict[str, Any]:
    """Chờ /health báo ready (nạp Qwen3-8B 4-bit + reranker mất vài phút). Báo lỗi ngay nếu API dừng hoặc nạp hỏng."""
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"API đã dừng (mã {proc.returncode}); xem logs/chatbot_api.log")
        try:
            h = get_health(api_url)
        except OSError:
            h = {"status": "starting"}
        status = h.get("status")
        if status == "ready":
            return h
        if status == "error":
            raise RuntimeError(f"Chatbot không nạp được: {h.get('error')}")
        if status != last:
            log(f"[{time.time() - t0:5.0f}s] API: {status}")
            last = status
        time.sleep(poll)
    raise TimeoutError(f"API chưa sẵn sàng sau {timeout:.0f} giây; xem logs/chatbot_api.log")


def wait_http(url: str, *, timeout: float = 120, proc: subprocess.Popen | None = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Tiến trình đã dừng (mã {proc.returncode}); xem log")
        try:
            with urllib.request.urlopen(url, timeout=5):
                return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"{url} chưa phản hồi sau {timeout:.0f} giây")


def ensure_cloudflared(dest: str = "bin/cloudflared") -> str:
    found = shutil.which("cloudflared")
    if found:
        return found
    path = ROOT / dest
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CLOUDFLARED_URL, path)   # bản Linux amd64 (Colab)
        path.chmod(0o755)
    return str(path)


def start_tunnel(port: int, *, binary: str | None = None, log_path: str = "logs/chatbot_tunnel.log",
                 timeout: float = 90) -> tuple[subprocess.Popen, str]:
    """Mở Cloudflare Quick Tunnel tới cổng `port`; trả (tiến trình, link https công khai)."""
    proc = _spawn([binary or ensure_cloudflared(), "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                  log_path, _env())
    log = ROOT / log_path
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared đã dừng (mã {proc.returncode}); xem {log_path}")
        m = _TUNNEL_URL.search(log.read_text(encoding="utf-8", errors="ignore"))
        if m:
            return proc, m.group(0)
        time.sleep(1)
    proc.terminate()
    raise TimeoutError(f"Không lấy được link công khai sau {timeout:.0f} giây; xem {log_path}")


def stop(*procs: subprocess.Popen | None) -> None:
    for p in procs:
        if p is not None and p.poll() is None:
            p.terminate()
    for p in procs:
        if p is not None:
            try:
                p.wait(timeout=15)
            except subprocess.TimeoutExpired:
                p.kill()
