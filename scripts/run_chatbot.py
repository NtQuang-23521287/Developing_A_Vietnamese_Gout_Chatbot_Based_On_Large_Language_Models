"""Chạy chatbot: API (FastAPI) + giao diện (Streamlit). Ctrl+C để dừng cả hai.

  python scripts/run_chatbot.py --mock      # không cần GPU: thử giao diện (truy xuất từ khoá, không sinh văn bản)
  python scripts/run_chatbot.py             # mô hình thật (cần GPU), adapter theo configs/serving/serve_v1.yaml
  python scripts/run_chatbot.py --adapter artifacts/runs/<adapter> --tunnel   # thêm link công khai (cloudflared)

Cần: pip install -e ".[serve]" (mô hình thật cần thêm GPU + bitsandbytes). Trên Colab dùng notebooks/05.
"""
from __future__ import annotations

import argparse
import functools
import signal
import sys
import time
from pathlib import Path

print = functools.partial(print, flush=True)   # noqa: A001 — log hiện ngay cả khi chạy nền

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gout_llmops.serving.launcher import (  # noqa: E402
    start_api,
    start_tunnel,
    start_ui,
    stop,
    wait_http,
    wait_ready,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mock", action="store_true", help="chế độ thử, không nạp mô hình")
    ap.add_argument("--adapter", default=None, help="ghi đè adapter_path trong configs/serving/serve_v1.yaml "
                                                    "(none = mô hình gốc)")
    ap.add_argument("--api-port", type=int, default=8000)
    ap.add_argument("--ui-port", type=int, default=8501)
    ap.add_argument("--tunnel", action="store_true", help="tạo link công khai qua Cloudflare Quick Tunnel")
    ap.add_argument("--timeout", type=float, default=1800, help="số giây tối đa chờ nạp mô hình")
    args = ap.parse_args()

    def on_term(*_):   # bị kill (SIGTERM) cũng dừng API, giao diện, tunnel như Ctrl+C
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, on_term)

    api_url = f"http://127.0.0.1:{args.api_port}"
    api = ui = tunnel = None
    try:
        api = start_api(args.api_port, mock=args.mock, adapter=args.adapter)
        info = wait_ready(api_url, proc=api, timeout=args.timeout)
        print(f"API sẵn sàng: {info.get('model')} | adapter={info.get('adapter')} | {info.get('retrieval')}")
        ui = start_ui(args.ui_port, api_url=api_url)
        wait_http(f"http://127.0.0.1:{args.ui_port}", proc=ui)
        print(f"Giao diện: http://127.0.0.1:{args.ui_port}")
        if args.tunnel:
            tunnel, url = start_tunnel(args.ui_port)
            print(f"Link công khai: {url}")
        print("Ctrl+C để dừng.")
        while all(p.poll() is None for p in (api, ui)):
            time.sleep(2)
        print("Một tiến trình đã dừng; xem logs/chatbot_*.log")
    except KeyboardInterrupt:
        pass
    finally:
        stop(tunnel, ui, api)


if __name__ == "__main__":
    main()
