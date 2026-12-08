"""Hugging Face Space deployment files (offline: fake HfApi, no token used)."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SECRET = "hf_deploy_secret_never_printed"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"_test_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = _load("deploy_hf")
space_start = _load("space_start")


class FakeApi:
    def __init__(self):
        self.created: list[dict] = []
        self.uploads: list[dict] = []

    def create_repo(self, repo_id, **kwargs):
        self.created.append({"repo_id": repo_id, **kwargs})
        return f"https://huggingface.co/{repo_id}"

    def upload_folder(self, **kwargs):
        self.uploads.append(kwargs)
        return "commit"


def _tree(root: Path, files: list[str]) -> None:
    for name in files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x", encoding="utf-8")


# --- exclude list ----------------------------------------------------------------


@pytest.mark.parametrize("pattern", [".env", "data/*", ".claude/*", ".venv/*", "*/__pycache__/*"])
def test_exclude_list_covers_secrets_data_and_caches(pattern):
    assert pattern in deploy.EXCLUDE_PATTERNS


def test_files_to_upload_drops_secrets_data_and_caches(tmp_path):
    _tree(tmp_path, [
        ".env", ".env.example", "Dockerfile", "README.md", "uv.lock", "pyproject.toml",
        "data/qa_agent.db", "data/chroma/x.bin", "data/backups/old.db",
        ".claude/settings.local.json", ".agents/skill.md", ".venv/Lib/site.py",
        "src/qa_agent/app.py", "src/qa_agent/__pycache__/app.cpython-313.pyc",
        ".pytest_cache/v/cache", ".ruff_cache/x", ".git/config", "tests/replay/cassettes/a.json",
        "tests/unit/test_x.py", "src/qa_agent/nested/.env", "stray.sqlite3",
    ])
    files = set(deploy.files_to_upload(tmp_path))
    assert files == {
        ".env.example", "Dockerfile", "README.md", "uv.lock", "pyproject.toml",
        "src/qa_agent/app.py", "tests/unit/test_x.py",
    }


def test_the_real_repo_uploads_no_secret_or_data_file():
    files = deploy.files_to_upload(ROOT)
    for name in files:
        top = name.split("/", 1)[0]
        assert top not in {"data", ".claude", ".agents", ".venv", ".git"}, name
        assert Path(name).name != ".env", name
        assert "__pycache__" not in name, name
        assert not name.endswith((".db", ".sqlite3")), name
    for needed in ("Dockerfile", "README.md", "uv.lock", "pyproject.toml", ".dockerignore",
                   "scripts/space_start.py", "src/qa_agent/console/app.py"):
        assert needed in files, needed


# --- CLI -----------------------------------------------------------------------


def test_dry_run_lists_files_without_a_token(tmp_path, monkeypatch, capsys):
    _tree(tmp_path, ["Dockerfile", ".env", "src/a.py"])
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "owner/qa")
    api = FakeApi()
    assert deploy.main(["--dry-run", "--root", str(tmp_path)], api_factory=lambda token: api) == 0
    out = capsys.readouterr().out
    assert "Dockerfile" in out and "src/a.py" in out
    assert ".env\n" not in out
    assert SECRET not in out
    assert api.uploads == [] and api.created == []


def test_deploy_uploads_with_the_exclude_list(tmp_path, monkeypatch, capsys):
    _tree(tmp_path, ["Dockerfile"])
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "owner/qa")
    monkeypatch.setenv("HF_DATA_REPO", "owner/qa-data")
    seen_tokens: list[str] = []
    api = FakeApi()

    def factory(token):
        seen_tokens.append(token)
        return api

    assert deploy.main(["--root", str(tmp_path)], api_factory=factory) == 0
    assert seen_tokens == [SECRET]
    assert api.created == []
    upload = api.uploads[0]
    assert upload["repo_id"] == "owner/qa" and upload["repo_type"] == "space"
    assert upload["folder_path"] == str(tmp_path)
    assert set(deploy.EXCLUDE_PATTERNS) <= set(upload["ignore_patterns"])
    out = capsys.readouterr()
    assert SECRET not in out.out and SECRET not in out.err


def test_create_makes_a_docker_space_and_a_private_dataset(tmp_path, monkeypatch):
    _tree(tmp_path, ["Dockerfile"])
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "owner/qa")
    monkeypatch.setenv("HF_DATA_REPO", "owner/qa-data")
    api = FakeApi()
    assert deploy.main(["--create", "--root", str(tmp_path)], api_factory=lambda t: api) == 0
    space, dataset = api.created
    assert space["repo_id"] == "owner/qa" and space["repo_type"] == "space"
    assert space["space_sdk"] == "docker" and space["exist_ok"] is True
    assert dataset["repo_id"] == "owner/qa-data" and dataset["repo_type"] == "dataset"
    assert dataset["private"] is True and dataset["exist_ok"] is True


def test_create_without_upload_only_creates_the_repos(tmp_path, monkeypatch):
    _tree(tmp_path, ["Dockerfile"])
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "owner/qa")
    monkeypatch.setenv("HF_DATA_REPO", "owner/qa-data")
    api = FakeApi()
    assert deploy.main(["--create", "--no-upload", "--root", str(tmp_path)], api_factory=lambda t: api) == 0
    assert len(api.created) == 2 and api.uploads == []


def test_missing_space_or_token_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "")
    assert deploy.main(["--root", str(tmp_path)], api_factory=lambda t: FakeApi()) == 2
    monkeypatch.setenv("HF_SPACE", "owner/qa")
    monkeypatch.setenv("HF_TOKEN", "")
    assert deploy.main(["--root", str(tmp_path)], api_factory=lambda t: FakeApi()) == 2


def test_space_id_must_be_owner_slash_name(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", SECRET)
    monkeypatch.setenv("HF_SPACE", "no-owner")
    assert deploy.main(["--root", str(tmp_path)], api_factory=lambda t: FakeApi()) == 2


# --- container files -------------------------------------------------------------


def test_readme_front_matter_configures_a_docker_space():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, re.S)
    assert match, "README.md must start with YAML front matter"
    import yaml

    meta = yaml.safe_load(match.group(1))
    assert meta["sdk"] == "docker" and meta["app_port"] == 7860
    assert meta["pinned"] is False and meta["title"] and meta["emoji"]


def test_dockerfile_follows_the_space_rules():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^FROM python:3\.13-slim", text, re.M)
    assert "ghcr.io/astral-sh/uv:" in text
    assert "uv sync --frozen --no-dev" in text
    assert "useradd -m -u 1000 user" in text and "USER user" in text
    assert "HOME=/home/user" in text
    assert "EXPOSE 7860" in text
    assert "all-MiniLM-L6-v2" in text
    assert "scripts/space_start.py" in text


def test_dockerfile_bakes_the_onnx_model_not_torch():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "sentence_transformers" not in text and "SentenceTransformer" not in text
    assert "ONNXMiniLM_L6_V2" in text and "_download_model_if_not_exists" in text


def test_dockerignore_keeps_secrets_and_data_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()}
    for needed in (".env", "data/", ".venv/", ".claude/", "**/__pycache__/"):
        assert needed in lines, needed


def test_uv_lock_is_no_longer_ignored():
    lines = [line.strip() for line in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "uv.lock" not in lines


def test_torch_and_sentence_transformers_are_gone():
    """Embeddings run on onnxruntime (qa_agent.evidence.embed): no torch, no
    PyTorch CPU index, nothing in the lock pulls either."""
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    names = [re.split(r"[<>=!~\[; ]", dep, maxsplit=1)[0].lower() for dep in project["project"]["dependencies"]]
    assert "torch" not in names and "sentence-transformers" not in names
    assert {"onnxruntime", "tokenizers", "chromadb", "huggingface-hub"} <= set(names)
    uv = project["tool"]["uv"]
    assert "sources" not in uv and "index" not in uv
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = {pkg["name"] for pkg in lock["package"]}
    assert not locked & {"torch", "sentence-transformers", "transformers", "scipy", "scikit-learn"}
    assert {"onnxruntime", "tokenizers"} <= locked


def test_dev_tools_are_an_extra_so_a_plain_uv_sync_skips_them():
    """Streamlit Community Cloud runs uv sync on uv.lock: an optional extra
    is never installed without --extra, unlike a [dependency-groups] dev."""
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dev = " ".join(project["project"]["optional-dependencies"]["dev"])
    assert "pytest" in dev and "deepeval" in dev
    assert "dependency-groups" not in project
    names = [re.split(r"[<>=!~\[; ]", dep, maxsplit=1)[0].lower() for dep in project["project"]["dependencies"]]
    assert "pytest" not in names and "deepeval" not in names


# --- entrypoint ------------------------------------------------------------------


def test_streamlit_command_serves_the_console_on_7860():
    cmd = space_start.streamlit_command({})
    assert cmd[1:4] == ["-m", "streamlit", "run"]
    assert cmd[4] == "src/qa_agent/console/app.py"
    assert "--server.port=7860" in cmd and "--server.address=0.0.0.0" in cmd
    assert "--server.headless=true" in cmd
    assert "--server.port=9000" in space_start.streamlit_command({"PORT": "9000"})


def test_entrypoint_pulls_then_serves_then_pushes(monkeypatch):
    events: list[str] = []

    class Proc:
        def wait(self):
            events.append("wait")
            return 0

        def poll(self):
            return 0

    monkeypatch.setattr(space_start, "pull_data", lambda: events.append("pull"))
    monkeypatch.setattr(space_start, "launch", lambda cmd: events.append("launch") or Proc())
    monkeypatch.setattr(space_start, "final_push", lambda: events.append("push"))
    monkeypatch.setattr(space_start, "install_signal_handlers", lambda proc: None)
    assert space_start.main() == 0
    assert events == ["pull", "launch", "wait", "push"]


def test_entrypoint_tells_the_console_it_already_pulled(monkeypatch):
    """The console's own start-up pull (for Streamlit Community Cloud) must
    not download the dataset a second time inside the Docker Space."""
    from qa_agent import hf_sync
    from qa_agent.console import data_sync

    monkeypatch.setenv(data_sync.PULLED_ENV, "0")  # restored (removed) after the test
    monkeypatch.setattr(hf_sync, "pull_from_env", lambda: hf_sync.PullResult(status="kept"))
    space_start.pull_data()
    import os

    assert os.environ[data_sync.PULLED_ENV] == "1"
