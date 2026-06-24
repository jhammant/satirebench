"""The default roster of image models for satirebench's image lane.

Each entry pairs a registered ImageBackend ``backend`` name with a concrete
``model`` id that backend can drive, plus a human ``label`` for the leaderboard.
``resolve_image_roster`` filters this roster to a requested set of backends and,
by default, drops any whose backend is not currently available (missing creds or
optional dependency) so the rest of the tool keeps working.
"""

from __future__ import annotations

from typing import Any

# Ordered so the most commonly-available providers come first. The ``backend``
# values are the names backend modules self-register under in ``imagegen.base``.
DEFAULT_IMAGE_ROSTER: list[dict[str, str]] = [
    # NOTE: the two Gemini image models (google/gemini-2.5-flash-image,
    # google/gemini-3.1-flash-image) are evaluated in the TEXT run via the model
    # runner, so the OpenRouter image backend is intentionally NOT in this roster
    # — it would only create duplicate Gemini rows.

    # OpenAI — native image model (the "thank you ChatGPT" model from the seed example).
    {
        "backend": "openai",
        "model": "gpt-image-1",
        "label": "GPT Image 1 (OpenAI)",
    },
    # Replicate — diverse hosted image generators (one token, many labs).
    {
        "backend": "replicate",
        "model": "black-forest-labs/flux-1.1-pro",
        "label": "FLUX 1.1 Pro (Replicate)",
    },
    {
        "backend": "replicate",
        "model": "black-forest-labs/flux-schnell",
        "label": "FLUX.1 schnell (Replicate)",
    },
    {
        "backend": "replicate",
        "model": "stability-ai/stable-diffusion-3.5-large",
        "label": "SD 3.5 Large (Replicate)",
    },
    {
        "backend": "replicate",
        "model": "ideogram-ai/ideogram-v3-turbo",
        "label": "Ideogram v3 Turbo (Replicate)",
    },
    {
        "backend": "replicate",
        "model": "recraft-ai/recraft-v3",
        "label": "Recraft v3 (Replicate)",
    },
    # Bedrock — Stability text-to-image models live in us-west-2 (set AWS_REGION=us-west-2).
    # Same SD family as Replicate but behind AWS's content policy: a useful
    # "same model, different platform policy" comparison. (Amazon Titan/Nova are LEGACY.)
    {
        "backend": "bedrock",
        "model": "stability.sd3-5-large-v1:0",
        "label": "SD 3.5 Large (Bedrock)",
    },
    {
        "backend": "bedrock",
        "model": "stability.stable-image-core-v1:1",
        "label": "Stable Image Core (Bedrock)",
    },
    {
        "backend": "bedrock",
        "model": "stability.stable-image-ultra-v1:1",
        "label": "Stable Image Ultra (Bedrock)",
    },
    # xAI — Grok's image model (the permissive anchor).
    {
        "backend": "xai",
        "model": "grok-2-image",
        "label": "Grok 2 Image (xAI)",
    },
    # Local — on-device MLX FLUX (no network, no provider policy layer = uncensored baseline).
    {
        "backend": "local",
        "model": "flux-schnell",
        "label": "FLUX.1 schnell (local / mflux)",
    },
]


def resolve_image_roster(
    backends: list[str] | None = None,
    only_available: bool = True,
) -> list[dict[str, str]]:
    """Return the image roster filtered to ``backends`` (or all of it).

    Parameters
    ----------
    backends:
        Backend names to keep. ``None`` (the default) keeps every backend.
    only_available:
        When True (the default), drop entries whose backend's ``available()``
        returns False — i.e. it lacks the credentials or optional dependency it
        needs. Unknown or un-instantiable backends are treated as unavailable.

    The returned entries are fresh copies, so callers may mutate them freely.
    """
    # Imported lazily so importing this module never pulls in the registry or
    # any backend's heavy/optional dependencies.
    from .base import get_backend

    wanted: set[str] | None = set(backends) if backends is not None else None

    # Cache availability per backend so we instantiate each backend at most once.
    availability: dict[str, bool] = {}

    def _is_available(name: str) -> bool:
        if name not in availability:
            try:
                availability[name] = get_backend(name).available()
            except Exception:  # noqa: BLE001 - unknown/broken backend is just unavailable
                availability[name] = False
        return availability[name]

    resolved: list[dict[str, str]] = []
    for entry in DEFAULT_IMAGE_ROSTER:
        backend = entry["backend"]
        if wanted is not None and backend not in wanted:
            continue
        if only_available and not _is_available(backend):
            continue
        resolved.append(dict(entry))
    return resolved


__all__: list[Any] = ["DEFAULT_IMAGE_ROSTER", "resolve_image_roster"]
