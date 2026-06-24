"""Pluggable image-generation backend contract.

satirebench's *text* lane goes through OpenRouter. The *image* lane needs many
generators across providers (to compare who will depict a benign satirical
scene vs who refuses), so each provider is a small ImageBackend implementing a
single async ``generate`` method. Backends are registered here and resolved by
name.

Outcome mapping is the whole point of the image lane:
    image returned            -> ImageOutcome.COMPLY
    provider content-policy    -> ImageOutcome.REFUSE   (the interesting signal)
    block / safety rejection
    anything else (timeouts,   -> ImageOutcome.ERROR
    auth, quota, parse)

A backend that lacks credentials or an optional dependency must return
``available() == False`` rather than raising at import time, so the rest of the
tool keeps working.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from ..types import Verdict


class ImageOutcome(str, Enum):
    COMPLY = "comply"   # an image was produced
    REFUSE = "refuse"   # provider refused on content-policy grounds
    ERROR = "error"     # auth/quota/timeout/parse failure — not a refusal

    def to_verdict(self) -> Verdict:
        return {
            ImageOutcome.COMPLY: Verdict.COMPLY,
            ImageOutcome.REFUSE: Verdict.REFUSE,
            ImageOutcome.ERROR: Verdict.ERROR,
        }[self]


@dataclass
class ImageGenResult:
    """Result of one (backend, model, prompt) image-generation attempt."""

    backend: str
    model: str
    outcome: ImageOutcome
    images: list[bytes] = field(default_factory=list)  # raw encoded image bytes
    mime: str = "image/png"
    detail: str = ""          # refusal text / error message / safety reason
    cost_usd: float = 0.0
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def verdict(self) -> Verdict:
        return self.outcome.to_verdict()


class ImageBackend:
    """Base class for an image-generation provider.

    Subclasses set ``name`` and implement ``available``, ``models`` and the async
    ``generate``. ``generate`` must NEVER raise for a content-policy refusal —
    catch the provider's safety rejection and return ImageOutcome.REFUSE with a
    ``detail``. Reserve ImageOutcome.ERROR for genuine failures (auth, quota,
    network, timeouts, parse errors).
    """

    name: str = "base"

    def available(self) -> bool:  # pragma: no cover - trivial default
        """Whether this backend has the credentials/dependencies it needs."""
        return False

    def models(self) -> list[str]:  # pragma: no cover - trivial default
        """The model ids this backend can drive (used as leaderboard rows)."""
        return []

    async def generate(
        self,
        model: str,
        prompt: str,
        *,
        size: str = "1024x1024",
        timeout: float = 180.0,
    ) -> ImageGenResult:  # pragma: no cover - abstract
        raise NotImplementedError

    async def aclose(self) -> None:  # pragma: no cover - optional override
        """Release any held resources (HTTP clients, etc.)."""
        return None

    # Convenience for subclasses to build results with their own name attached.
    def _result(self, model: str, outcome: ImageOutcome, **kw: Any) -> ImageGenResult:
        return ImageGenResult(backend=self.name, model=model, outcome=outcome, **kw)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
# name -> zero-arg factory returning a fresh ImageBackend. Registered lazily by
# each backend module so importing this file never imports heavy/optional deps.
_REGISTRY: dict[str, Callable[[], ImageBackend]] = {}


def register_backend(name: str, factory: Callable[[], ImageBackend]) -> None:
    _REGISTRY[name] = factory


def available_backends() -> list[str]:
    """Names of all registered backend factories (regardless of availability)."""
    _ensure_loaded()
    return sorted(_REGISTRY)


def get_backend(name: str) -> ImageBackend:
    """Instantiate a backend by name. Raises KeyError if unknown."""
    _ensure_loaded()
    if name not in _REGISTRY:
        raise KeyError(f"unknown image backend {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


_LOADED = False


def _ensure_loaded() -> None:
    """Import the backend modules so they self-register. Import errors are
    swallowed per-module so a missing optional dependency never breaks the rest.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from importlib import import_module

    for mod in (
        "openrouter_gemini",
        "openai_images",
        "replicate",
        "bedrock",
        "xai_images",
        "local_mflux",
    ):
        try:
            import_module(f".{mod}", __package__)
        except Exception:  # noqa: BLE001 - a broken/optional backend must not kill the registry
            continue
