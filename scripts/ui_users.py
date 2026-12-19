"""Quản lý tài khoản bác sĩ / nhóm của giao diện chatbot (src/gout_llmops/serving/auth.py).

Người bệnh không cần tài khoản; muốn lưu lịch sử trò chuyện thì tự tạo tài khoản cá nhân trên giao diện. Script này
xem được cả tài khoản cá nhân (list) và xoá được (remove). Mật khẩu chỉ lưu dạng băm, trong .streamlit/ui_users.json
(không đưa lên git; đổi bằng --file hoặc GOUT_UI_USERS). Không truyền mật khẩu trên dòng lệnh: script hỏi bằng
getpass, hoặc đọc từ một biến môi trường (--password-env, dùng trên Colab với mật khẩu lấy từ Secrets).

  python scripts/ui_users.py add bacsi_lan --role bac_si --name "BS. Lan"
  python scripts/ui_users.py add nhom --role nhom
  python scripts/ui_users.py list
  python scripts/ui_users.py remove bacsi_lan
"""
from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gout_llmops.serving import auth  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=None,
                    help="file tài khoản (mặc định GOUT_UI_USERS hoặc .streamlit/ui_users.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add", help="thêm hoặc đổi mật khẩu một tài khoản")
    a.add_argument("username")
    a.add_argument("--role", choices=auth.STAFF_ROLES, required=True)
    a.add_argument("--name", help="tên hiển thị, cũng là tên người nghiệm thu ghi vào phiếu")
    a.add_argument("--password-env", help="đọc mật khẩu từ biến môi trường này thay vì hỏi")
    r = sub.add_parser("remove")
    r.add_argument("username")
    sub.add_parser("list")
    args = ap.parse_args(argv)

    path = Path(args.file) if args.file else auth.users_file()
    users = auth.load_users(path)
    if args.cmd == "list":
        for u, rec in sorted(users.items()):
            print(f"{u}\t{auth.ROLES[rec['role']]}\t{rec.get('name') or ''}")
        print(f"({len(users)} tài khoản trong {path})")
        return
    username = auth.normalize(args.username)
    if not auth.valid_username(username):
        raise SystemExit(auth.USERNAME_RULE)
    if args.cmd == "remove":
        if users.pop(username, None) is None:
            raise SystemExit(f"Không có tài khoản {username}")
        auth.save_users(users, path)
        print(f"Đã xoá {username}")
        return
    if args.password_env:
        password = os.environ.get(args.password_env, "")
        if not password:
            raise SystemExit(f"Biến môi trường {args.password_env} đang trống")
    else:
        password = getpass.getpass(f"Mật khẩu cho {username}: ")
        if password != getpass.getpass("Nhập lại: "):
            raise SystemExit("Hai lần nhập không khớp")
    if len(password) < auth.MIN_PASSWORD:
        raise SystemExit(f"Mật khẩu cần ít nhất {auth.MIN_PASSWORD} ký tự")
    existed = username in users
    users[username] = auth.make_user(args.role, password, args.name)
    auth.save_users(users, path)
    print(f"{'Đã đổi' if existed else 'Đã tạo'} tài khoản {username} ({auth.ROLES[args.role]}) trong {path}")


if __name__ == "__main__":
    main()
