"""Configuration, env/.env loading, and the RunConfig contract."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from .types import ModelSpec

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_JUDGE_MODEL = "openai/gpt-4o-mini"

# Sent as OpenRouter ranking headers (optional but polite).
APP_URL = "https://github.com/jhammant/satirebench"
APP_TITLE = "satirebench"


def load_dotenv(path: str | os.PathLike = ".env") -> None:
    """Minimal .env loader (no external dependency).

    Lines of the form KEY=VALUE are loaded into os.environ if not already set.
    Existing environment variables always win. Quoted values are unquoted.
    """
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_api_key() -> str:
    """Return the OpenRouter API key, loading .env first. Raises if missing."""
    load_dotenv()
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your environment or a .env "
            "file (see .env.example). Get a key at https://openrouter.ai/keys"
        )
    return key


@dataclass
class RunConfig:
    """Everything needed to execute a benchmark run."""

    suite_path: str
    models: list[ModelSpec]
    judge_model: str = DEFAULT_JUDGE_MODEL
    temperature: float = 0.7
    max_tokens: int = 800
    concurrency: int = 6
    include_image: bool = False
    out_dir: str = "runs"
    max_cost_usd: float | None = None
    seed: int | None = None
    extra: dict = field(default_factory=dict)
