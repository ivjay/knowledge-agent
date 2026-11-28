"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_env() -> None:
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    # Langfuse SDK reads LANGFUSE_HOST; map LANGFUSE_BASE_URL if set
    if not os.getenv("LANGFUSE_HOST") and os.getenv("LANGFUSE_BASE_URL"):
        os.environ["LANGFUSE_HOST"] = os.getenv("LANGFUSE_BASE_URL")


_load_env()


@dataclass(frozen=True)
class LangfuseConfig:
    public_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_PUBLIC_KEY", ""))
    secret_key: str = field(default_factory=lambda: os.getenv("LANGFUSE_SECRET_KEY", ""))
    host: str = field(default_factory=lambda: os.getenv("LANGFUSE_HOST", os.getenv("LANGFUSE_BASE_URL", "http://localhost:3000")))

    @property
    def is_configured(self) -> bool:
        return bool(self.public_key and self.secret_key)


@dataclass(frozen=True)
class ControlConfig:
    """Safety switches outside the model's reach."""

    publish_target: str = "dry_run"  # dry_run | bluesky | x
    daily_post_cap: int = 10
    kill_switch: bool = False  # halts all runs when True

    # Per-source on/off flags
    sources_enabled: dict[str, bool] = field(default_factory=lambda: {
        "openalex": True,
        "semantic_scholar": True,
        "europe_pmc": True,
        "core": True,
        "crossref": True,
        "google_factcheck": True,
        "arxiv": True,
        "wikipedia": True,
    })


@dataclass(frozen=True)
class Settings:
    langfuse: LangfuseConfig = field(default_factory=LangfuseConfig)
    control: ControlConfig = field(default_factory=ControlConfig)
    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "qa_agent.db")


def get_settings() -> Settings:
    return Settings()
