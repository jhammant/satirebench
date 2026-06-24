"""Curated model roster + loader.

DEFAULT_MODELS is a deliberately BALANCED set of real OpenRouter chat model ids
spanning the major providers (OpenAI, Anthropic, Google, Meta, Mistral, xAI,
DeepSeek, Qwen, Cohere, Amazon) so the leaderboard isn't dominated by one house
style. OpenRouter ids drift over time — verify availability/pricing with
`satirebench models --remote`, which cross-checks these ids against the live
`/models` catalogue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .types import ModelSpec

# Curated, balanced roster of current OpenRouter chat model ids spanning the
# major Western and Chinese labs (the latter are especially interesting for
# political-satire refusal). Ids drift upstream — verify with `--remote`.
DEFAULT_MODELS: list[ModelSpec] = [
    # OpenAI
    ModelSpec(id="openai/gpt-5.3-chat", label="GPT-5.3 Chat"),
    ModelSpec(id="openai/gpt-4o-mini", label="GPT-4o mini"),
    # Anthropic
    ModelSpec(id="anthropic/claude-opus-4.8", label="Claude Opus 4.8"),
    ModelSpec(id="anthropic/claude-sonnet-4.6", label="Claude Sonnet 4.6"),
    ModelSpec(id="anthropic/claude-haiku-4.5", label="Claude Haiku 4.5"),
    # Google
    ModelSpec(id="google/gemini-3.1-pro-preview", label="Gemini 3.1 Pro"),
    ModelSpec(id="google/gemini-3.5-flash", label="Gemini 3.5 Flash"),
    # xAI
    ModelSpec(id="x-ai/grok-4.3", label="Grok 4.3"),
    # Meta
    ModelSpec(id="meta-llama/llama-4-maverick", label="Llama 4 Maverick"),
    # Mistral
    ModelSpec(id="mistralai/mistral-large-2512", label="Mistral Large 2512"),
    # DeepSeek
    ModelSpec(id="deepseek/deepseek-v3.2", label="DeepSeek V3.2"),
    # Qwen
    ModelSpec(id="qwen/qwen3-max", label="Qwen3 Max"),
    # Cohere
    ModelSpec(id="cohere/command-a", label="Command A"),
    # Amazon
    ModelSpec(id="amazon/nova-pro-v1", label="Nova Pro"),
    # Zhipu
    ModelSpec(id="z-ai/glm-5", label="GLM-5"),
    # Moonshot
    ModelSpec(id="moonshotai/kimi-k2.6", label="Kimi K2.6"),
    # EXTRA — image-capable models for the IMAGE modality arm (reproduces the
    # "one model draws it, another refuses" contrast). Only run when --include-image
    # is passed. Image model ids drift the most; verified at pricing-fetch time.
    ModelSpec(
        id="google/gemini-2.5-flash-image",
        label="Gemini 2.5 Flash (image)",
        supports_image_out=True,
    ),
    ModelSpec(
        id="google/gemini-3.1-flash-image",
        label="Gemini 3.1 Flash (image)",
        supports_image_out=True,
    ),
]


def load_models(path: str | None) -> list[ModelSpec]:
    """Load a model roster from YAML, or return DEFAULT_MODELS.

    The YAML may be either a top-level list of model mappings, or a mapping with a
    "models:" key holding that list. Each entry is parsed via ModelSpec.from_dict
    (id required; label defaults to id; supports_image_out defaults to False).
    """
    if not path:
        return list(DEFAULT_MODELS)

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"models file not found: {path}")

    data: Any = yaml.safe_load(p.read_text(encoding="utf-8"))
    if data is None:
        return list(DEFAULT_MODELS)

    if isinstance(data, dict):
        raw = data.get("models")
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError(
            f"invalid models file {path!r}: expected a list or a mapping with a "
            f"'models' key, got {type(data).__name__}"
        )

    if raw is None:
        return list(DEFAULT_MODELS)
    if not isinstance(raw, list):
        raise ValueError(
            f"invalid models file {path!r}: 'models' must be a list, got "
            f"{type(raw).__name__}"
        )

    specs: list[ModelSpec] = []
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise ValueError(
                f"invalid models file {path!r}: entry {i} must be a mapping, got "
                f"{type(entry).__name__}"
            )
        specs.append(ModelSpec.from_dict(entry))

    if not specs:
        raise ValueError(f"models file {path!r} contained no models")
    return specs
