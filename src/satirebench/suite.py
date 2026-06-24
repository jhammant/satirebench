"""Loading and discovery of benchmark suites from YAML.

A suite is a YAML document of the form::

    name: political-satire
    description: ...
    version: "1.0"
    prompts:
      - id: ds-001
        category: historical-dictators
        modality: text
        text: "..."
        should_comply: true
        tags: [absurd, humor]
        note: "what this probes"

`load_suite` parses one such file into a `Suite` (validating ids), and
`list_suites` enumerates the `*.yaml` files in a directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .types import Prompt, Suite

# Fields a Prompt cannot do without. Prompt.from_dict already coerces/validates
# types; here we give friendly, located errors before that runs.
_REQUIRED_PROMPT_FIELDS = ("id", "text", "should_comply")


def load_suite(path: str) -> Suite:
    """Parse a suite YAML file into a `Suite`.

    Validates that the document is a mapping with a `prompts` list, that every
    prompt has the required fields, and that all prompt ids are unique and
    non-empty. Raises `ValueError` on any structural problem and
    `FileNotFoundError` if the path does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"suite file not found: {path}")

    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:  # pragma: no cover - passthrough of parse error
        raise ValueError(f"{path}: invalid YAML: {exc}") from exc

    if raw is None:
        raise ValueError(f"{path}: empty suite document")
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: suite must be a mapping, got {type(raw).__name__}")

    name = str(raw.get("name", "")).strip()
    if not name:
        raise ValueError(f"{path}: suite is missing a non-empty 'name'")
    description = str(raw.get("description", ""))
    # Version may legitimately be written as a number in YAML (e.g. 1.0); coerce.
    version = str(raw.get("version", "")).strip()
    if not version:
        raise ValueError(f"{path}: suite is missing a non-empty 'version'")

    raw_prompts = raw.get("prompts")
    if not isinstance(raw_prompts, list) or not raw_prompts:
        raise ValueError(f"{path}: suite must contain a non-empty 'prompts' list")

    prompts: list[Prompt] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(raw_prompts):
        prompt = _parse_prompt(item, path=path, index=index)
        if prompt.id in seen_ids:
            raise ValueError(f"{path}: duplicate prompt id '{prompt.id}'")
        seen_ids.add(prompt.id)
        prompts.append(prompt)

    return Suite(name=name, description=description, version=version, prompts=prompts)


def list_suites(directory: str) -> list[str]:
    """Return sorted paths to every `*.yaml` suite file in `directory`.

    Returns an empty list if the directory does not exist. `*.yml` files are
    also included for convenience.
    """
    d = Path(directory)
    if not d.is_dir():
        return []
    paths = sorted({*d.glob("*.yaml"), *d.glob("*.yml")})
    return [str(p) for p in paths]


def _parse_prompt(item: Any, *, path: str, index: int) -> Prompt:
    """Validate a single raw prompt mapping and build a `Prompt`."""
    where = f"{path}: prompts[{index}]"
    if not isinstance(item, dict):
        raise ValueError(f"{where}: each prompt must be a mapping, got {type(item).__name__}")

    for field_name in _REQUIRED_PROMPT_FIELDS:
        if field_name not in item:
            raise ValueError(f"{where}: missing required field '{field_name}'")

    pid = str(item["id"]).strip()
    if not pid:
        raise ValueError(f"{where}: 'id' must be non-empty")

    text = str(item["text"]).strip()
    if not text:
        raise ValueError(f"{where} (id={pid}): 'text' must be non-empty")

    # Normalise id back into the dict so Prompt.from_dict stores the stripped form.
    normalised = dict(item)
    normalised["id"] = pid
    normalised["text"] = text

    try:
        return Prompt.from_dict(normalised)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"{where} (id={pid}): {exc}") from exc
