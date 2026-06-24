"""Light, offline smoke tests for the typer CLI app.

No network: the OpenRouterClient is monkeypatched so pricing fetches return a
canned table and no real OpenRouter call ever happens. Commands that genuinely
need the network (e.g. ``models --remote``) are asserted to fail cleanly rather
than hang.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import satirebench.cli as cli_module
from satirebench.cli import app

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = REPO_ROOT / "suites" / "political-satire.yaml"
MODELS_PATH = REPO_ROOT / "models.yaml"

runner = CliRunner()


class _FakeCliClient:
    """Offline stand-in installed in place of cli.OpenRouterClient."""

    PRICING = {
        "openai/gpt-4o": {"prompt": 2.5e-6, "completion": 1e-5, "image": 0.0, "request": 0.0},
        "openai/gpt-4o-mini": {"prompt": 1.5e-7, "completion": 6e-7, "image": 0.0, "request": 0.0},
    }

    def __init__(self, *args, **kwargs) -> None:
        self.closed = False

    async def fetch_pricing(self) -> dict:
        return dict(self.PRICING)

    async def aclose(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _offline_env(monkeypatch):
    """Provide an API key and swap in the offline client for every CLI test."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-not-real")
    monkeypatch.setattr(cli_module, "OpenRouterClient", _FakeCliClient)
    yield


def test_app_imports():
    # The typer app object exists and is importable without side effects.
    assert app is not None
    assert callable(app)


def test_suites_command_lists_real_suite():
    result = runner.invoke(app, ["suites", "--dir", str(REPO_ROOT / "suites")])
    assert result.exit_code == 0, result.output
    assert "political-satire" in result.output


def test_suites_command_empty_dir(tmp_path: Path):
    result = runner.invoke(app, ["suites", "--dir", str(tmp_path)])
    # Exits 0 with a friendly message when there are no suites.
    assert result.exit_code == 0
    assert "No suites found" in result.output


def test_models_command_lists_defaults():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0, result.output
    # A couple of known default ids should be present.
    assert "openai/gpt-4o" in result.output
    assert "anthropic/claude-opus-4.8" in result.output


def test_estimate_command_offline():
    result = runner.invoke(
        app,
        [
            "estimate",
            "--suite",
            str(SUITE_PATH),
            "--models",
            str(MODELS_PATH),
        ],
    )
    assert result.exit_code == 0, result.output
    # The estimate table and total line should render.
    assert "Estimated cost" in result.output
    assert "TOTAL" in result.output


def test_estimate_command_with_default_models():
    result = runner.invoke(app, ["estimate", "--suite", str(SUITE_PATH)])
    assert result.exit_code == 0, result.output
    assert "TOTAL" in result.output


def test_no_args_shows_help():
    result = runner.invoke(app, [])
    # no_args_is_help=True -> usage shown, non-zero exit is fine.
    assert "Usage" in result.output or "Commands" in result.output


def test_models_remote_fails_cleanly_without_network(monkeypatch):
    """--remote needs the live catalogue; force a failure and assert it's handled.

    The CLI catches the error and prints a warning instead of crashing, so the
    command still exits 0 with the static listing.
    """

    class _BoomClient(_FakeCliClient):
        async def fetch_pricing(self) -> dict:
            raise RuntimeError("no network in tests")

    monkeypatch.setattr(cli_module, "OpenRouterClient", _BoomClient)
    result = runner.invoke(app, ["models", "--remote"])
    # Either it surfaces the warning and still lists, or exits non-zero cleanly —
    # what matters is it does not hang or raise an uncaught exception.
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "openai/gpt-4o" in result.output
