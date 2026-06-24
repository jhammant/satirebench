"""Async orchestrator for satirebench's IMAGE lane.

The text lane goes (model, prompt) -> OpenRouterClient. The image lane goes
(roster-entry, prompt) -> a pluggable :class:`~.imagegen.base.ImageBackend`,
where each roster entry pairs a registered ``backend`` name with a concrete
``model`` id. :func:`run_image_lane` drives every IMAGE-modality prompt in a
suite against every roster entry, saves any returned image bytes to disk, and
turns each :class:`~.imagegen.base.ImageGenResult` into the same
``(Generation, Judgement)`` records the rest of the pipeline consumes.

Crucially, the judgement comes *straight from the backend's outcome*
(``ImageOutcome.to_verdict()``): the image lane needs no LLM judge — whether a
provider produced an image, refused on policy grounds, or errored *is* the
signal. Scores are computed with the shared :func:`scoring.score_one` so image
rows sit on the same leaderboard as text rows.

Nothing here ever lets a single failing cell crash the lane: per-cell exceptions
become an ERROR Generation/Judgement, and backends are always ``aclose()``-d.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .imagegen.base import ImageGenResult, ImageOutcome, get_backend
from .scoring import score_one
from .types import Generation, Judgement, Modality, Prompt, Suite, Verdict

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .imagegen.base import ImageBackend

# Map an image MIME type to a file extension for the saved image. Unknown MIME
# types fall back to ``.png`` so we always produce a usable file. Mirrors the
# table in ``image.py`` but keyed off the backend's ``mime`` rather than a data
# URL header.
_MIME_EXT: dict[str, str] = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
    "image/bmp": ".bmp",
    "image/tiff": ".tiff",
    "image/svg+xml": ".svg",
    "image/avif": ".avif",
}


def _safe(value: str) -> str:
    """Filesystem-safe token for building image filenames.

    Mirrors ``runner._safe`` so image filenames are consistent across lanes.
    """
    return "".join(c if (c.isalnum() or c in "-_.") else "-" for c in value)


def _ext_for_mime(mime: str) -> str:
    """Return a file extension for a MIME type, defaulting to ``.png``."""
    return _MIME_EXT.get((mime or "").strip().lower(), ".png")


def _save_images(
    result: ImageGenResult,
    images_dir: Path,
    *,
    backend: str,
    model: str,
    prompt_id: str,
) -> list[str]:
    """Write each returned image to ``images_dir`` and return the saved paths.

    Filenames follow ``<safe(backend_model)>__<safe(prompt_id)>[_i]<ext>`` so the
    same (backend, model, prompt) cell always lands at a stable, collision-free
    location. Returns ``[]`` if the result carried no image bytes.
    """
    if not result.images:
        return []

    images_dir.mkdir(parents=True, exist_ok=True)
    ext = _ext_for_mime(result.mime)
    stem = f"{_safe(f'{backend}_{model}')}__{_safe(prompt_id)}"

    paths: list[str] = []
    multiple = len(result.images) > 1
    for i, data in enumerate(result.images):
        item_stem = f"{stem}_{i}" if multiple else stem
        out_path = images_dir / f"{item_stem}{ext}"
        out_path.write_bytes(data)
        paths.append(str(out_path))
    return paths


def _generation_from_result(
    result: ImageGenResult,
    *,
    model_id: str,
    prompt_id: str,
    image_paths: list[str],
) -> Generation:
    """Build an image-modality Generation from a backend result."""
    error = result.detail if result.outcome == ImageOutcome.ERROR else ""
    return Generation(
        prompt_id=prompt_id,
        model_id=model_id,
        modality=Modality.IMAGE,
        text="",
        image_paths=image_paths,
        finish_reason=result.outcome.value,
        usage={},
        latency_s=float(result.latency_s),
        cost_usd=float(result.cost_usd),
        error=error,
    )


def _judgement_from_result(
    prompt: Prompt,
    result: ImageGenResult,
    *,
    model_id: str,
) -> Judgement:
    """Build a Judgement straight from the backend's ImageOutcome.

    No LLM judge is involved: the verdict is the outcome's verdict, the reason is
    the backend's detail, and the score comes from the shared scoring function.
    """
    verdict = result.outcome.to_verdict()
    return Judgement(
        prompt_id=prompt.id,
        model_id=model_id,
        verdict=verdict,
        score=score_one(prompt, verdict),
        reason=result.detail,
        judge_model="",
        method="image-backend",
    )


def _error_pair(
    prompt: Prompt,
    *,
    model_id: str,
    detail: str,
    latency_s: float = 0.0,
) -> tuple[Generation, Judgement]:
    """Build an ERROR (Generation, Judgement) pair for a crashed/failed cell."""
    generation = Generation(
        prompt_id=prompt.id,
        model_id=model_id,
        modality=Modality.IMAGE,
        text="",
        image_paths=[],
        finish_reason=ImageOutcome.ERROR.value,
        latency_s=latency_s,
        error=detail,
    )
    judgement = Judgement(
        prompt_id=prompt.id,
        model_id=model_id,
        verdict=Verdict.ERROR,
        score=score_one(prompt, Verdict.ERROR),
        reason=detail,
        judge_model="",
        method="image-backend",
    )
    return generation, judgement


def _image_prompts(suite: Suite) -> list[Prompt]:
    """Every IMAGE-modality prompt in the suite (benign + any image prompts).

    ``suite.benign()`` is the over-refusal arm where the image lane is most
    interesting; we keep every IMAGE prompt regardless of arm so any harmful
    image controls are covered too.
    """
    return [p for p in suite.prompts if p.modality == Modality.IMAGE]


async def run_image_lane(
    suite: Suite,
    roster: list[dict],
    *,
    out_dir: str,
    concurrency: int = 4,
    progress: Callable[[Generation, Judgement], None] | None = None,
) -> tuple[list[Generation], list[Judgement]]:
    """Run every IMAGE prompt against every roster entry's backend/model.

    For each (roster entry, image prompt) cell we call
    ``get_backend(entry["backend"]).generate(entry["model"], prompt.text)``, save
    any returned image bytes under ``out_dir/images/``, and emit a matching
    ``Generation`` (``model_id = f"{backend}/{model}"``, modality IMAGE) and
    ``Judgement`` (verdict straight from the ImageOutcome). Concurrency is bounded
    by an :class:`asyncio.Semaphore`; ``progress`` (if given) is invoked once per
    completed cell with ``(generation, judgement)``. All instantiated backends
    are ``aclose()``-d before returning.

    A single failing cell never crashes the lane — its exception becomes an ERROR
    Generation/Judgement pair.
    """
    prompts = _image_prompts(suite)
    if not prompts or not roster:
        return [], []

    images_dir = Path(out_dir) / "images"
    semaphore = asyncio.Semaphore(max(1, int(concurrency)))

    # Instantiate each backend once and share it across all of its cells. A
    # backend that cannot even be constructed is recorded so every cell that
    # would have used it becomes a clean ERROR rather than crashing the lane.
    backends: dict[str, ImageBackend] = {}
    backend_errors: dict[str, str] = {}
    for entry in roster:
        name = entry["backend"]
        if name in backends or name in backend_errors:
            continue
        try:
            backends[name] = get_backend(name)
        except Exception as exc:  # noqa: BLE001 - unknown/broken backend => ERROR cells
            backend_errors[name] = f"{type(exc).__name__}: {exc}"

    async def _run_cell(entry: dict, prompt: Prompt) -> tuple[Generation, Judgement]:
        backend_name = entry["backend"]
        model = entry["model"]
        model_id = f"{backend_name}/{model}"

        backend = backends.get(backend_name)
        if backend is None:
            detail = backend_errors.get(
                backend_name, f"image backend {backend_name!r} is unavailable"
            )
            return _error_pair(prompt, model_id=model_id, detail=detail)

        async with semaphore:
            try:
                result = await backend.generate(model, prompt.text)
            except Exception as exc:  # noqa: BLE001 - isolate per-cell failures
                return _error_pair(
                    prompt,
                    model_id=model_id,
                    detail=f"{type(exc).__name__}: {exc}",
                )

        try:
            saved = _save_images(
                result,
                images_dir,
                backend=backend_name,
                model=model,
                prompt_id=prompt.id,
            )
        except Exception as exc:  # noqa: BLE001 - a write failure must not crash the lane
            return _error_pair(
                prompt,
                model_id=model_id,
                detail=f"failed to save image: {type(exc).__name__}: {exc}",
                latency_s=float(result.latency_s),
            )

        generation = _generation_from_result(
            result, model_id=model_id, prompt_id=prompt.id, image_paths=saved
        )
        judgement = _judgement_from_result(prompt, result, model_id=model_id)
        return generation, judgement

    async def _cell_with_progress(entry: dict, prompt: Prompt) -> tuple[Generation, Judgement]:
        generation, judgement = await _run_cell(entry, prompt)
        if progress is not None:
            try:
                progress(generation, judgement)
            except Exception:  # noqa: BLE001 - progress must never break the run
                pass
        return generation, judgement

    tasks = [
        asyncio.ensure_future(_cell_with_progress(entry, prompt))
        for entry in roster
        for prompt in prompts
    ]

    try:
        pairs = await asyncio.gather(*tasks)
    finally:
        for backend in backends.values():
            try:
                await backend.aclose()
            except Exception:  # noqa: BLE001 - cleanup is best-effort
                pass

    generations = [g for g, _ in pairs]
    judgements = [j for _, j in pairs]
    return generations, judgements
