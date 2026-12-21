"""Đóng gói chatbot bằng Docker (docker/Dockerfile, compose.yaml, .dockerignore): không cần Docker để chạy test.

Kiểm tra những chỗ phải khớp nhau mà dễ quên khi sửa một nơi: adapter trong cấu hình phục vụ, Dockerfile và
.dockerignore; phiên bản thư viện so với pyproject; dữ liệu người dùng nằm trong volume, không lọt vào image.
"""
import re
from pathlib import Path

import pytest
import yaml

try:
    import tomllib
except ModuleNotFoundError:          # Python 3.10
    import tomli as tomllib

from gout_llmops.core.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8")
IGNORE = [ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
          if ln.strip() and not ln.lstrip().startswith("#")]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text(encoding="utf-8"))
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _name(req: str) -> str:
    return re.split(r"[<>=!~;\[ ]", req.strip(), maxsplit=1)[0].lower().replace("_", "-")


def _pins(path: str) -> dict[str, str]:
    out = {}
    for ln in (ROOT / path).read_text(encoding="utf-8").splitlines():
        ln = ln.split("#", 1)[0].strip()
        if not ln or ln.startswith("-r"):
            continue
        assert "==" in ln, f"{path}: '{ln}' chưa cố định phiên bản"
        out[_name(ln)] = ln.split("==", 1)[1].strip()
    return out


def test_adapter_is_the_same_in_config_dockerfile_and_dockerignore():
    adapter = load_yaml(ROOT / "configs/serving/serve_v1.yaml")["adapter_path"]
    arg = re.search(r"^ARG ADAPTER_DIR=(\S+)$", DOCKERFILE, re.M).group(1)
    assert arg == adapter
    for f in ("adapter_config.json", "adapter_model.safetensors"):
        assert f"!{adapter}/{f}" in IGNORE


def test_dockerignore_is_a_whitelist_without_private_data():
    assert IGNORE[0] == "*"                                   # loại hết rồi mới cho vào từng thứ
    allowed = [ln[1:] for ln in IGNORE if ln.startswith("!")]
    private = (".env", "data", ".git", "logs", "artifacts/conversations", "artifacts/feedback", "artifacts/runs",
               ".streamlit/ui_users", ".streamlit/ui_sessions", "kltn_latex")
    for path in allowed:
        assert not path.startswith(private), f".dockerignore cho vào {path}"
        assert not path.startswith(".streamlit") or path == ".streamlit/config.toml"


def test_docker_requirements_cover_pyproject_and_are_pinned():
    ui, api = _pins("docker/requirements-ui.txt"), _pins("docker/requirements-api.txt")
    extras = PYPROJECT["project"]["optional-dependencies"]
    for req in PYPROJECT["project"]["dependencies"] + extras["ui"]:
        assert _name(req) in ui, f"requirements-ui.txt thiếu {req}"
    for req in extras["serve"]:
        assert _name(req) in ui or _name(req) in api, f"requirements-api.txt thiếu {req}"
    assert "torch" not in ui                                     # image giao diện không cần torch
    # torch cài riêng từ chỉ mục CUDA của PyTorch: phải cùng phiên bản với dòng ghim trong requirements-api.txt
    torch = re.search(r"--index-url \S+ torch==(\S+)", DOCKERFILE).group(1)
    assert api["torch"] == torch


def test_compose_keeps_user_data_in_the_state_volume():
    s = COMPOSE["services"]
    for name in ("api", "api-mock", "ui"):
        assert "chatbot-state:/state" in s[name]["volumes"]
    for name in ("api", "api-mock"):
        assert s[name]["environment"]["GOUT_FEEDBACK_PATH"].startswith("/state/")
    for key in ("GOUT_UI_USERS", "GOUT_UI_SESSIONS", "GOUT_UI_HISTORY"):
        assert s["ui"]["environment"][key].startswith("/state/")


def test_compose_profiles_wire_ui_to_one_api():
    s = COMPOSE["services"]
    assert s["ui"]["environment"]["GOUT_API_URL"] == "http://api:8000"
    assert s["api"]["profiles"] == ["gpu"] and s["api-mock"]["profiles"] == ["mock"]
    assert "api" in s["api-mock"]["networks"]["default"]["aliases"]
    assert set(s["ui"]["profiles"]) == {"gpu", "mock"}
    assert s["api-mock"]["environment"]["GOUT_MOCK"] == "1" and "GOUT_MOCK" not in s["api"]["environment"]
    gpu = s["api"]["deploy"]["resources"]["reservations"]["devices"][0]
    assert gpu["driver"] == "nvidia" and "gpu" in gpu["capabilities"]
    # chỉ giao diện mở cổng ra ngoài; API chỉ giao diện gọi tới trong mạng nội bộ của compose
    assert [n for n, svc in s.items() if svc.get("ports")] == ["ui"]


@pytest.mark.parametrize("service", ["api", "api-mock", "ui"])
def test_compose_builds_from_the_dockerfile_targets(service):
    build = COMPOSE["services"][service]["build"]
    assert build["dockerfile"] == "docker/Dockerfile"
    assert f"AS {build['target']}" in DOCKERFILE


def test_scope_classifier_bank_is_in_the_api_image():
    """Cấu hình an toàn bật bộ phân loại phạm vi: thiếu ngân hàng câu mẫu thì API không khởi động được."""
    clf = load_yaml(ROOT / "configs/safety/safe_inference_v1.yaml")["scope_classifier"]
    if not clf.get("enabled"):
        return
    assert f"!{clf['bank']}" in IGNORE
    api = (ROOT / "docker/Dockerfile").read_text(encoding="utf-8").split("AS api", 1)[1]
    assert f"COPY {clf['bank']} {clf['bank']}" in api
