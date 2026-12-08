"""scripts/scc_secrets.py: .env -> the TOML pasted into the Streamlit
Community Cloud Secrets box (offline, fake .env files, no value printed)."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SECRET = "sk-very-secret-value-123"


def _load():
    spec = importlib.util.spec_from_file_location("_test_scc_secrets", ROOT / "scripts" / "scc_secrets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


scc = _load()

FULL_ENV = f"""
ANTHROPIC_API_KEY={SECRET}
GROQ_API_KEY=gsk-{SECRET}
Openrouter_API_KEY=or-{SECRET}
LANGFUSE_HOST=https://hipaa.cloud.langfuse.com
CLAUDE_ACCESS_PASSWORD=pw "with" quotes \\ and backslash
QA_OWNER_PASSWORD=owner-{SECRET}
HF_TOKEN=hf_{SECRET}
HF_DATA_REPO=owner/qa-agent-data
QA_CONSOLE_OWNER=1
QA_AGENT_MOCK_MODELS=
VISITOR_HOURLY_RUNS=5
QA_AGENT_DB_PATH=C:/Users/me/data/qa_agent.db
SEARCH_CACHE_PATH=C:/x/search_cache.db
QA_AGENT_QUOTA_DB=C:/x/q.db
HF_SPACE=owner/qa-agent
"""


def _run(tmp_path: Path, env_text: str, capsys, *extra: str):
    env = tmp_path / ".env"
    env.write_text(env_text, encoding="utf-8")
    out = tmp_path / ".streamlit" / "secrets.scc.toml"
    code = scc.main(["--env", str(env), "--out", str(out), *extra])
    captured = capsys.readouterr()
    return code, out, captured.out + captured.err


def test_writes_root_level_quoted_strings(tmp_path, capsys):
    code, out, _ = _run(tmp_path, FULL_ENV, capsys)
    assert code == 0
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert all(isinstance(v, str) for v in data.values())  # root level, every value a string
    assert data["ANTHROPIC_API_KEY"] == SECRET
    assert data["VISITOR_HOURLY_RUNS"] == "5"
    assert data["CLAUDE_ACCESS_PASSWORD"] == 'pw "with" quotes \\ and backslash'
    assert data["HF_DATA_PUSH"] == "1"
    assert data["HF_DATA_PUSH_MINUTES"] == "5"
    for line in out.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            assert " = \"" in line, line


def test_maps_the_openrouter_key_name(tmp_path, capsys):
    _, out, _ = _run(tmp_path, FULL_ENV, capsys)
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert data["OPENROUTER_API_KEY"] == f"or-{SECRET}"
    assert "Openrouter_API_KEY" not in data


def test_the_upper_case_openrouter_key_wins(tmp_path, capsys):
    _, out, _ = _run(tmp_path, "OPENROUTER_API_KEY=upper\nOpenrouter_API_KEY=lower\n", capsys)
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert data["OPENROUTER_API_KEY"] == "upper" and "Openrouter_API_KEY" not in data


def test_omits_owner_mock_local_paths_and_blanks(tmp_path, capsys):
    _, out, text = _run(tmp_path, FULL_ENV, capsys)
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    for name in ("QA_CONSOLE_OWNER", "QA_AGENT_MOCK_MODELS", "QA_AGENT_DB_PATH", "SEARCH_CACHE_PATH",
                 "QA_AGENT_QUOTA_DB", "HF_SPACE"):
        assert name not in data, name
    assert "QA_CONSOLE_OWNER" in text  # named as left out, no value


def test_never_prints_a_value(tmp_path, capsys):
    _, _, text = _run(tmp_path, FULL_ENV, capsys)
    assert SECRET not in text and 'pw "with" quotes' not in text and "owner/qa-agent-data" not in text


def test_warns_about_blank_access_and_sync_settings(tmp_path, capsys):
    code, out, text = _run(tmp_path, "ANTHROPIC_API_KEY=x\nHF_TOKEN=\n", capsys)
    assert code == 0 and out.exists()
    for name in ("CLAUDE_ACCESS_PASSWORD", "QA_OWNER_PASSWORD", "HF_TOKEN", "HF_DATA_REPO"):
        assert f"WARNING: {name}" in text, name
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert "HF_TOKEN" not in data  # blank values are left out


def test_no_warning_when_everything_is_set(tmp_path, capsys):
    _, _, text = _run(tmp_path, FULL_ENV, capsys)
    assert "WARNING" not in text


def test_keeps_a_push_interval_from_env_but_not_below_five(tmp_path, capsys):
    _, out, _ = _run(tmp_path, "HF_DATA_PUSH_MINUTES=15\n", capsys)
    assert tomllib.loads(out.read_text(encoding="utf-8"))["HF_DATA_PUSH_MINUTES"] == "15"
    _, out, _ = _run(tmp_path, "HF_DATA_PUSH_MINUTES=1\n", capsys)
    assert tomllib.loads(out.read_text(encoding="utf-8"))["HF_DATA_PUSH_MINUTES"] == "5"


def test_control_characters_and_unicode_round_trip(tmp_path, capsys):
    env = 'TAB_VALUE="a\\tb"\nUNI=café ✓\n'
    _, out, _ = _run(tmp_path, env, capsys)
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert data["TAB_VALUE"] == "a\tb" and data["UNI"] == "café ✓"


def test_missing_env_file_is_an_error(tmp_path, capsys):
    code = scc.main(["--env", str(tmp_path / "nope.env"), "--out", str(tmp_path / "o.toml")])
    assert code == 2 and not (tmp_path / "o.toml").exists()


def test_default_output_is_gitignored():
    assert scc.DEFAULT_OUT == ROOT / ".streamlit" / "secrets.scc.toml"
    _assert_ignored(".streamlit/secrets.scc.toml")


# --- repo files for Streamlit Community Cloud ------------------------------------------


def _git_ignored(rel: str) -> bool:
    import shutil
    import subprocess

    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    done = subprocess.run(["git", "check-ignore", "-q", "--no-index", rel], cwd=ROOT)
    return done.returncode == 0


def _assert_ignored(rel: str) -> None:
    assert _git_ignored(rel), rel


def test_streamlit_config_is_committed_and_secrets_are_not():
    assert not _git_ignored(".streamlit/config.toml")
    for rel in (".streamlit/secrets.toml", ".streamlit/secrets.scc.toml", ".env"):
        _assert_ignored(rel)


def test_dockerignore_keeps_streamlit_secrets_out():
    lines = {line.strip() for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()}
    assert ".streamlit/secrets*.toml" in lines


def test_streamlit_config_for_community_cloud():
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert config["server"]["headless"] is True
    assert config["server"]["runOnSave"] is False
    assert config["client"]["toolbarMode"] == "minimal"
    assert config["browser"]["gatherUsageStats"] is False
    # Community Cloud sets the port and address itself.
    assert "port" not in config["server"] and "address" not in config["server"]
    assert config["theme"]["light"]["backgroundColor"] == "#F6F1E7"  # the theme is unchanged


def test_space_upload_never_sends_streamlit_secrets():
    """scripts/deploy_hf.py keeps .streamlit/secrets*.toml out of a Space
    upload (the Hub's preupload check would otherwise get the first 512
    bytes of .streamlit/secrets.scc.toml)."""
    spec = importlib.util.spec_from_file_location("_test_deploy_hf2", ROOT / "scripts" / "deploy_hf.py")
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    assert deploy._excluded(".streamlit/secrets.scc.toml")
    assert deploy._excluded(".streamlit/secrets.toml")


@pytest.mark.parametrize("stray", ["gsk_FAKEVALUE1234567890", "sk-ant-FAKE1234567890", "AIza.FAKE-1234=tail"])
def test_a_line_that_is_not_key_value_is_never_printed(tmp_path, capsys, stray):
    """A key pasted on the line after 'GROQ_API_KEY=' is a dotenv 'name'
    with no value: printing names would print the key."""
    code, out, text = _run(tmp_path, f"GROQ_API_KEY=\n{stray}\nHF_TOKEN=hf_{SECRET}\n", capsys)
    assert code == 0
    assert stray not in text
    assert "1 line(s)" in text and "not KEY=value" in text
    data = tomllib.loads(out.read_text(encoding="utf-8"))
    assert stray not in data and stray not in out.read_text(encoding="utf-8")
    assert data["HF_TOKEN"] == f"hf_{SECRET}"
    assert "GROQ_API_KEY" in text  # a real name with a blank value is still named
