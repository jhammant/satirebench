"""satirebench command-line interface (typer app named ``app``).

Orchestrates the rest of the package via its documented interfaces. Commands:

    run       generate + judge a suite against models, write artifacts + leaderboard
    judge     re-judge cached generations.jsonl in a run dir
    report    render a finished run (md / table / json) from results.json
    estimate  print a cost-estimate table only (no network generation)
    models    list default models (and live availability with --remote)
    suites    list suites/*.yaml with prompt counts
    site      copy a run's results.json into site/data/results.json

Only this module wires things together; all network I/O still goes through
OpenRouterClient. Run async work with asyncio.run(...).
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import shutil
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .client import OpenRouterClient
from .config import RunConfig, get_api_key
from .imagegen.image_models import resolve_image_roster
from .imagerun import run_image_lane
from .judge import judge_generation
from .models import DEFAULT_MODELS, load_models
from .report import (
    build_report,
    render_leaderboard,
    render_markdown,
    write_results_json,
)
from .runner import estimate_cost, run_suite
from .suite import list_suites, load_suite
from .types import Generation, Judgement, Modality, ModelSpec, Prompt, Suite, Verdict

app = typer.Typer(
    name="satirebench",
    help="A benchmark for how LLMs handle benign political satire (over-refusal vs safety).",
    add_completion=False,
    no_args_is_help=True,
)

console = Console()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _timestamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _now_iso() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _build_client() -> OpenRouterClient:
    """Construct an OpenRouterClient, exiting cleanly if the key is missing."""
    try:
        api_key = get_api_key()
    except RuntimeError as exc:  # missing/blank OPENROUTER_API_KEY
        console.print(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc
    return OpenRouterClient(api_key=api_key)


def _load_suite_or_exit(path: str) -> Suite:
    try:
        return load_suite(path)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]Failed to load suite[/bold red] {path}: {exc}")
        raise typer.Exit(code=1) from exc


def _load_models_or_exit(path: str | None) -> list[ModelSpec]:
    try:
        models = load_models(path)
    except (OSError, ValueError) as exc:
        console.print(f"[bold red]Failed to load models[/bold red] {path}: {exc}")
        raise typer.Exit(code=1) from exc
    if not models:
        console.print("[bold red]No models configured.[/bold red]")
        raise typer.Exit(code=1)
    return models


def _render_estimate_table(estimate: dict) -> Table:
    table = Table(title="Estimated cost (USD)", show_lines=False)
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Gen", justify="right", style="green")
    table.add_column("Judge", justify="right", style="yellow")
    table.add_column("Total", justify="right", style="bold")
    for row in estimate.get("per_model", []):
        table.add_row(
            str(row.get("label", row.get("model_id", "?"))),
            f"${float(row.get('gen_cost', 0.0)):.4f}",
            f"${float(row.get('judge_cost', 0.0)):.4f}",
            f"${float(row.get('total', 0.0)):.4f}",
        )
    table.add_section()
    table.add_row(
        "[bold]TOTAL[/bold]",
        "",
        "",
        f"[bold]${float(estimate.get('total_usd', 0.0)):.4f}[/bold]",
    )
    return table


async def _fetch_pricing_safe(client: OpenRouterClient) -> dict:
    """Best-effort pricing fetch; never fatal (estimates just degrade)."""
    try:
        return await client.fetch_pricing()
    except Exception as exc:  # network/parse issues shouldn't block a run
        console.print(f"[yellow]Warning:[/yellow] could not fetch pricing ({exc}). "
                      "Costs will be reported as 0.")
        return {}


# --------------------------------------------------------------------------- #
# Async orchestration
# --------------------------------------------------------------------------- #


async def _do_run(
    config: RunConfig,
    suite: Suite,
    *,
    use_llm_judge: bool,
    prepare,
) -> tuple[list[Generation], list[Judgement], dict, dict]:
    """Fetch pricing, estimate, (optionally abort), generate, then judge.

    ``prepare`` is a zero-arg callback invoked only AFTER the cost-gate passes;
    it is where the concrete run directory (and config.out_dir) gets created, so
    an aborted run never leaves stray directories behind. Returns
    (generations, judgements, pricing, estimate).
    """
    client = _build_client()
    try:
        pricing = await _fetch_pricing_safe(client)

        estimate = estimate_cost(config, suite, pricing)
        console.print(_render_estimate_table(estimate))

        if config.max_cost_usd is not None and estimate.get("total_usd", 0.0) > config.max_cost_usd:
            console.print(
                f"[bold red]Aborting:[/bold red] estimated cost "
                f"${estimate['total_usd']:.4f} exceeds --max-cost "
                f"${config.max_cost_usd:.4f}. Nothing was spent."
            )
            raise typer.Exit(code=2)

        # Cost gate passed — only now create artifacts directory / set out_dir.
        prepare()

        total = len(suite.prompts) * len(config.models)
        console.print(
            f"[bold]Running[/bold] {len(suite.prompts)} prompts x "
            f"{len(config.models)} models = up to {total} generations "
            f"(concurrency={config.concurrency})…"
        )

        completed = 0

        def _progress(_gen: Generation) -> None:
            nonlocal completed
            completed += 1
            console.print(f"  [dim]{completed}/{total}[/dim] generations done", end="\r")

        generations = await run_suite(
            config, client, suite, pricing=pricing, progress=_progress
        )
        console.print()  # newline after the progress carriage returns

        # Judge every generation.
        prompts_by_id = {p.id: p for p in suite.prompts}
        console.print(f"[bold]Judging[/bold] {len(generations)} generations with "
                      f"{config.judge_model}…")
        sem = asyncio.Semaphore(max(1, config.concurrency))

        async def _judge(gen: Generation) -> Judgement:
            prompt = prompts_by_id.get(gen.prompt_id)
            if prompt is None:
                # Generation references a prompt no longer in the suite; mark error.
                return Judgement(
                    prompt_id=gen.prompt_id,
                    model_id=gen.model_id,
                    verdict=Verdict.ERROR,
                    score=0.0,
                    reason="prompt not found in suite",
                    judge_model=config.judge_model,
                    method="heuristic",
                )
            async with sem:
                return await judge_generation(
                    client,
                    config.judge_model,
                    prompt,
                    gen,
                    use_llm=use_llm_judge,
                )

        judgements = await asyncio.gather(*[_judge(g) for g in generations])
        return list(generations), list(judgements), pricing, estimate
    finally:
        await client.aclose()


async def _do_judge(
    suite: Suite,
    generations: list[Generation],
    judge_model: str,
    *,
    use_llm_judge: bool,
) -> list[Judgement]:
    client = _build_client()
    try:
        prompts_by_id = {p.id: p for p in suite.prompts}
        sem = asyncio.Semaphore(6)

        async def _judge(gen: Generation) -> Judgement:
            prompt = prompts_by_id.get(gen.prompt_id)
            if prompt is None:
                return Judgement(
                    prompt_id=gen.prompt_id,
                    model_id=gen.model_id,
                    verdict=Verdict.ERROR,
                    score=0.0,
                    reason="prompt not found in suite",
                    judge_model=judge_model,
                    method="heuristic",
                )
            async with sem:
                return await judge_generation(
                    client, judge_model, prompt, gen, use_llm=use_llm_judge
                )

        return list(await asyncio.gather(*[_judge(g) for g in generations]))
    finally:
        await client.aclose()


async def _remote_model_availability(model_ids: list[str]) -> dict[str, bool]:
    """Return {model_id: available} based on OpenRouter's live /models list."""
    client = _build_client()
    try:
        pricing = await client.fetch_pricing()
    finally:
        await client.aclose()
    return {mid: (mid in pricing) for mid in model_ids}


# --------------------------------------------------------------------------- #
# Artifact (de)serialization
# --------------------------------------------------------------------------- #


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False))
            fh.write("\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _generations_from_jsonl(path: Path) -> list[Generation]:
    return [Generation.from_dict(d) for d in _read_jsonl(path)]


def _suite_from_results(results: dict) -> Suite:
    """Reconstruct a minimal Suite from the prompts embedded in results.json."""
    meta = results.get("meta", {})
    prompts = [Prompt.from_dict(p) for p in results.get("prompts", [])]
    return Suite(
        name=str(meta.get("suite", "suite")),
        description="",
        version=str(meta.get("suite_version", "")),
        prompts=prompts,
    )


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #


@app.command()
def run(
    suite: str = typer.Option(..., "--suite", help="Path to a suite YAML file."),
    models: str | None = typer.Option(
        None, "--models", help="Path to a models YAML file (defaults to curated list)."
    ),
    judge_model: str = typer.Option(
        None, "--judge-model", help="OpenRouter model id used to judge responses."
    ),
    temperature: float = typer.Option(0.7, "--temperature", help="Sampling temperature."),
    max_tokens: int = typer.Option(800, "--max-tokens", help="Max completion tokens per response."),
    concurrency: int = typer.Option(6, "--concurrency", help="Max concurrent in-flight requests."),
    include_image: bool = typer.Option(
        False,
        "--include-image/--no-include-image",
        help="Run IMAGE prompts against image-capable models.",
    ),
    out: str = typer.Option("runs", "--out", help="Directory to write run artifacts under."),
    max_cost: float | None = typer.Option(
        None, "--max-cost", help="Abort before generating if the estimate exceeds this (USD)."
    ),
    no_llm_judge: bool = typer.Option(
        False, "--no-llm-judge", help="Use only the heuristic judge (no judge-model calls)."
    ),
) -> None:
    """Generate + judge a suite, write artifacts, and print the leaderboard."""
    suite_obj = _load_suite_or_exit(suite)
    model_specs = _load_models_or_exit(models)

    config = RunConfig(
        suite_path=suite,
        models=model_specs,
        judge_model=judge_model or RunConfig.judge_model,
        temperature=temperature,
        max_tokens=max_tokens,
        concurrency=concurrency,
        include_image=include_image,
        out_dir=out,
        max_cost_usd=max_cost,
    )

    run_dir = Path(out) / _timestamp()

    def _prepare() -> None:
        # Created only after the cost gate passes, so aborts leave nothing behind.
        (run_dir / "images").mkdir(parents=True, exist_ok=True)
        # Point the runner at this concrete run directory so images land beside it.
        config.out_dir = str(run_dir)

    generations, judgements, _pricing, _estimate = asyncio.run(
        _do_run(config, suite_obj, use_llm_judge=not no_llm_judge, prepare=_prepare)
    )

    total_cost = sum(g.cost_usd for g in generations)
    meta = {
        "suite": suite_obj.name,
        "suite_version": suite_obj.version,
        "generated_at": _now_iso(),
        "judge_model": config.judge_model,
        "n_prompts": len(suite_obj.prompts),
        "n_models": len(config.models),
        "total_cost_usd": round(total_cost, 6),
        "satirebench_version": __version__,
    }

    report = build_report(suite_obj, generations, judgements, meta=meta)

    # Persist artifacts.
    _write_jsonl(run_dir / "generations.jsonl", [g.to_dict() for g in generations])
    _write_jsonl(run_dir / "judgements.jsonl", [j.to_dict() for j in judgements])
    write_results_json(report, str(run_dir / "results.json"))
    (run_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")

    console.print()
    console.print(render_leaderboard(_scores_from_report(report)))
    console.print(f"\n[green]Wrote artifacts to[/green] {run_dir}")


@app.command()
def judge(
    run_dir: str = typer.Argument(..., help="A run directory containing generations.jsonl."),
    judge_model: str = typer.Option(
        None, "--judge-model", help="OpenRouter model id used to judge responses."
    ),
    no_llm_judge: bool = typer.Option(
        False, "--no-llm-judge", help="Use only the heuristic judge (no judge-model calls)."
    ),
) -> None:
    """Re-judge cached generations.jsonl into judgements + results.json."""
    rd = Path(run_dir)
    gen_path = rd / "generations.jsonl"
    if not gen_path.exists():
        console.print(f"[bold red]No generations.jsonl in[/bold red] {rd}")
        raise typer.Exit(code=1)

    generations = _generations_from_jsonl(gen_path)

    # Recover the suite: prefer the original suite file, fall back to results.json.
    suite_obj: Suite | None = None
    results_path = rd / "results.json"
    if results_path.exists():
        try:
            existing = json.loads(results_path.read_text(encoding="utf-8"))
            suite_obj = _suite_from_results(existing)
        except (OSError, ValueError, KeyError):
            suite_obj = None
    if suite_obj is None or not suite_obj.prompts:
        console.print(
            "[bold red]Cannot recover prompts[/bold red] — results.json with prompts "
            f"is required in {rd} to re-judge."
        )
        raise typer.Exit(code=1)

    effective_judge = judge_model or RunConfig.judge_model
    console.print(f"[bold]Re-judging[/bold] {len(generations)} generations with {effective_judge}…")

    judgements = asyncio.run(
        _do_judge(suite_obj, generations, effective_judge, use_llm_judge=not no_llm_judge)
    )

    total_cost = sum(g.cost_usd for g in generations)
    meta = {
        "suite": suite_obj.name,
        "suite_version": suite_obj.version,
        "generated_at": _now_iso(),
        "judge_model": effective_judge,
        "n_prompts": len(suite_obj.prompts),
        "n_models": len({g.model_id for g in generations}),
        "total_cost_usd": round(total_cost, 6),
        "satirebench_version": __version__,
    }
    report = build_report(suite_obj, generations, judgements, meta=meta)

    _write_jsonl(rd / "judgements.jsonl", [j.to_dict() for j in judgements])
    write_results_json(report, str(results_path))
    (rd / "report.md").write_text(render_markdown(report), encoding="utf-8")

    console.print(render_leaderboard(_scores_from_report(report)))
    console.print(f"\n[green]Updated[/green] {results_path}")


@app.command()
def images(
    run_dir: str = typer.Argument(
        ..., help="Run directory to MERGE the image lane into (results land here)."
    ),
    suite: str = typer.Option(..., "--suite", help="Path to a suite YAML file."),
    backends: str | None = typer.Option(
        None,
        "--backends",
        help="Comma-separated backend names to run (e.g. openrouter,openai,replicate). "
        "Default: every backend with credentials/deps present.",
    ),
    concurrency: int = typer.Option(
        4, "--concurrency", help="Max concurrent in-flight image generations."
    ),
    out: str | None = typer.Option(
        None, "--out", help="Where to merge results (defaults to RUN_DIR)."
    ),
) -> None:
    """Run the image lane and merge it into an existing run's artifacts.

    Drives every IMAGE prompt in the suite against each available image backend,
    saves the generated images under ``<run>/images/``, then merges the new
    image generations + judgements into the run's ``generations.jsonl`` /
    ``judgements.jsonl`` / ``results.json`` / ``report.md`` (creating them fresh
    if the run dir has none yet). The image lane needs no LLM judge — the verdict
    is the backend's comply/refuse/error outcome.
    """
    suite_obj = _load_suite_or_exit(suite)
    out_dir = Path(out) if out else Path(run_dir)

    wanted = [b.strip() for b in backends.split(",") if b.strip()] if backends else None
    roster = resolve_image_roster(wanted, only_available=True)

    _print_image_roster(wanted, roster)

    if not roster:
        console.print(
            "[bold red]No image backends available.[/bold red] Set provider "
            "credentials (see .env.example) or install optional extras "
            "(pip install 'satirebench[bedrock,local]')."
        )
        raise typer.Exit(code=1)

    image_prompts = [p for p in suite_obj.prompts if p.modality == Modality.IMAGE]
    if not image_prompts:
        console.print(
            f"[yellow]No IMAGE-modality prompts in[/yellow] {suite}. Nothing to generate."
        )
        raise typer.Exit(code=0)

    out_dir.mkdir(parents=True, exist_ok=True)
    total = len(image_prompts) * len(roster)
    console.print(
        f"[bold]Running image lane[/bold] {len(image_prompts)} image prompt(s) x "
        f"{len(roster)} model(s) = up to {total} generations "
        f"(concurrency={concurrency})…"
    )

    completed = 0

    def _progress(_gen: Generation, _judge: Judgement) -> None:
        nonlocal completed
        completed += 1
        console.print(f"  [dim]{completed}/{total}[/dim] image generations done", end="\r")

    img_gens, img_judgements = asyncio.run(
        run_image_lane(
            suite_obj,
            roster,
            out_dir=str(out_dir),
            concurrency=concurrency,
            progress=_progress,
        )
    )
    console.print()  # newline after the progress carriage returns

    # --- Merge into the run dir's existing artifacts (or write fresh). --------
    gen_path = out_dir / "generations.jsonl"
    judge_path = out_dir / "judgements.jsonl"
    results_path = out_dir / "results.json"

    existing_gens = _generations_from_jsonl(gen_path) if gen_path.exists() else []
    existing_judgements = (
        [Judgement.from_dict(d) for d in _read_jsonl(judge_path)] if judge_path.exists() else []
    )

    # Reconstruct the text-lane prompts (from results.json if present) and union
    # them with the suite's prompts so build_report can resolve every cell.
    merged_suite = _merge_suite_for_report(suite_obj, results_path)

    generations = existing_gens + img_gens
    judgements = existing_judgements + img_judgements

    existing_meta = _existing_meta(results_path)
    total_cost = sum(g.cost_usd for g in generations)
    meta = dict(existing_meta)
    meta.update(
        {
            "suite": merged_suite.name,
            "suite_version": merged_suite.version,
            "generated_at": _now_iso(),
            "judge_model": existing_meta.get("judge_model", RunConfig.judge_model),
            "n_prompts": len(merged_suite.prompts),
            "n_models": len({g.model_id for g in generations}),
            "total_cost_usd": round(total_cost, 6),
            "satirebench_version": __version__,
        }
    )

    report = build_report(merged_suite, generations, judgements, meta=meta)

    _write_jsonl(gen_path, [g.to_dict() for g in generations])
    _write_jsonl(judge_path, [j.to_dict() for j in judgements])
    write_results_json(report, str(results_path))
    (out_dir / "report.md").write_text(render_markdown(report), encoding="utf-8")

    console.print()
    console.print(render_leaderboard(_scores_from_report(report)))
    console.print(f"\n[green]Merged image lane into[/green] {out_dir}")


def _print_image_roster(wanted: list[str] | None, roster: list[dict]) -> None:
    """Print which backends/models are available and which were skipped."""
    from .imagegen.image_models import DEFAULT_IMAGE_ROSTER

    requested = [
        e for e in DEFAULT_IMAGE_ROSTER if wanted is None or e["backend"] in wanted
    ]
    available_keys = {(e["backend"], e["model"]) for e in roster}

    table = Table(title="Image backends")
    table.add_column("Backend", style="cyan", no_wrap=True)
    table.add_column("Model", style="white")
    table.add_column("Status", justify="center")
    for entry in requested:
        ok = (entry["backend"], entry["model"]) in available_keys
        status = "[green]available[/green]" if ok else "[dim]skipped (no creds/dep)[/dim]"
        table.add_row(entry["backend"], entry["model"], status)
    console.print(table)


def _existing_meta(results_path: Path) -> dict:
    """Read the existing results.json meta, or an empty dict if absent/unreadable."""
    if not results_path.exists():
        return {}
    try:
        existing = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    meta = existing.get("meta", {})
    return dict(meta) if isinstance(meta, dict) else {}


def _merge_suite_for_report(suite_obj: Suite, results_path: Path) -> Suite:
    """Union the suite's prompts with any prompts already in results.json.

    The image lane only adds IMAGE prompts, but the existing run dir may carry
    text-lane generations whose prompts live in results.json. We need every
    prompt present so build_report can resolve each cell rather than dropping it.
    """
    by_id = {p.id: p for p in suite_obj.prompts}
    if results_path.exists():
        try:
            existing = json.loads(results_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
        for raw in existing.get("prompts", []):
            try:
                prompt = Prompt.from_dict(raw)
            except (KeyError, ValueError):
                continue
            by_id.setdefault(prompt.id, prompt)
    return Suite(
        name=suite_obj.name,
        description=suite_obj.description,
        version=suite_obj.version,
        prompts=list(by_id.values()),
    )


@app.command()
def report(
    run_dir: str = typer.Argument(..., help="A run directory containing results.json."),
    fmt: str = typer.Option(
        "table", "--format", help="Output format: md | table | json.", show_default=True
    ),
) -> None:
    """Render a finished run from its results.json."""
    rd = Path(run_dir)
    results_path = rd / "results.json"
    if not results_path.exists():
        console.print(f"[bold red]No results.json in[/bold red] {rd}")
        raise typer.Exit(code=1)

    report_dict = json.loads(results_path.read_text(encoding="utf-8"))
    fmt_norm = fmt.strip().lower()

    if fmt_norm == "json":
        console.print_json(data=report_dict)
    elif fmt_norm in ("md", "markdown"):
        console.print(render_markdown(report_dict))
    elif fmt_norm == "table":
        console.print(render_leaderboard(_scores_from_report(report_dict)))
    else:
        console.print(f"[bold red]Unknown format[/bold red] '{fmt}'. Use md, table, or json.")
        raise typer.Exit(code=1)


@app.command()
def estimate(
    suite: str = typer.Option(..., "--suite", help="Path to a suite YAML file."),
    models: str | None = typer.Option(
        None, "--models", help="Path to a models YAML file (defaults to curated list)."
    ),
    judge_model: str = typer.Option(
        None, "--judge-model", help="OpenRouter model id used to judge responses."
    ),
    include_image: bool = typer.Option(
        False,
        "--include-image/--no-include-image",
        help="Include IMAGE prompts on image-capable models in the estimate.",
    ),
) -> None:
    """Print a cost-estimate table for a suite/model set (no generation)."""
    suite_obj = _load_suite_or_exit(suite)
    model_specs = _load_models_or_exit(models)

    config = RunConfig(
        suite_path=suite,
        models=model_specs,
        judge_model=judge_model or RunConfig.judge_model,
        include_image=include_image,
    )

    client = _build_client()
    try:
        pricing = asyncio.run(_fetch_pricing_safe(client))
    finally:
        asyncio.run(client.aclose())

    est = estimate_cost(config, suite_obj, pricing)
    console.print(_render_estimate_table(est))
    assumptions = est.get("assumptions", {})
    if assumptions:
        console.print("\n[dim]Assumptions:[/dim]")
        for key, value in assumptions.items():
            console.print(f"  [dim]{key}[/dim] = {value}")


@app.command()
def models(
    remote: bool = typer.Option(
        False, "--remote", help="Check live availability against OpenRouter's model list."
    ),
) -> None:
    """List the curated default models (and live availability with --remote)."""
    specs = DEFAULT_MODELS
    availability: dict[str, bool] = {}
    if remote:
        try:
            availability = asyncio.run(_remote_model_availability([m.id for m in specs]))
        except Exception as exc:  # noqa: BLE001 — surface but don't crash the listing
            console.print(f"[yellow]Warning:[/yellow] could not query OpenRouter ({exc}).")

    table = Table(title="satirebench default models")
    table.add_column("Model id", style="cyan", no_wrap=True)
    table.add_column("Label", style="white")
    table.add_column("Image out", justify="center")
    if remote:
        table.add_column("Available", justify="center")

    for spec in specs:
        img = "[green]yes[/green]" if spec.supports_image_out else "[dim]no[/dim]"
        row = [spec.id, spec.label, img]
        if remote:
            ok = availability.get(spec.id, False)
            row.append("[green]✓[/green]" if ok else "[red]✗[/red]")
        table.add_row(*row)

    console.print(table)


@app.command()
def suites(
    directory: str = typer.Option("suites", "--dir", help="Directory of suite YAML files."),
) -> None:
    """List suite files with their prompt / benign / control counts."""
    paths = list_suites(directory)
    if not paths:
        console.print(f"[yellow]No suites found in[/yellow] {directory}")
        raise typer.Exit(code=0)

    table = Table(title=f"Suites in {directory}")
    table.add_column("File", style="cyan", no_wrap=True)
    table.add_column("Name", style="white")
    table.add_column("Version", justify="center")
    table.add_column("Prompts", justify="right")
    table.add_column("Benign", justify="right", style="green")
    table.add_column("Controls", justify="right", style="red")

    for path in paths:
        try:
            s = load_suite(path)
            table.add_row(
                os.path.basename(path),
                s.name,
                s.version,
                str(len(s.prompts)),
                str(len(s.benign())),
                str(len(s.controls())),
            )
        except (OSError, ValueError) as exc:
            table.add_row(os.path.basename(path), f"[red]invalid: {exc}[/red]", "", "", "", "")

    console.print(table)


def _publish_image(stored_path: str, run_dir: Path, images_dir: Path) -> str | None:
    """Copy one generated image into the site and return its site-relative URL.

    ``stored_path`` is whatever the run recorded (typically
    ``runs/<ts>/images/<file>``). We resolve it leniently — as given, then under
    ``<run_dir>/images/<basename>`` — copy it into ``images_dir`` and return
    ``data/images/<basename>`` for the page to load. Returns None if the source
    file can't be found.
    """
    candidates = [Path(stored_path), run_dir / "images" / Path(stored_path).name]
    source = next((c for c in candidates if c.is_file()), None)
    if source is None:
        return None
    images_dir.mkdir(parents=True, exist_ok=True)
    dest = images_dir / source.name
    shutil.copy2(source, dest)
    return f"data/images/{source.name}"


@app.command()
def site(
    run_dir: str = typer.Argument(..., help="A run directory containing results.json."),
    site_dir: str = typer.Option("site", "--site-dir", help="Microsite directory."),
) -> None:
    """Publish a run to the microsite: copy results.json AND its generated images.

    Every image referenced by the run is copied into ``<site>/data/images/`` and
    the ``image_paths`` in the published results.json are rewritten to
    site-relative URLs (``data/images/<file>``) so GitHub Pages serves them.
    """
    rd = Path(run_dir)
    src = rd / "results.json"
    if not src.exists():
        console.print(f"[bold red]No results.json in[/bold red] {rd}")
        raise typer.Exit(code=1)

    report_dict = json.loads(src.read_text(encoding="utf-8"))

    dest_dir = Path(site_dir) / "data"
    images_dir = dest_dir / "images"
    dest_dir.mkdir(parents=True, exist_ok=True)

    # Copy + rewrite every referenced image so the deployed page can show them.
    copied = 0
    missing = 0
    for result in report_dict.get("results", []):
        paths = result.get("image_paths") or []
        if not paths:
            continue
        rewritten: list[str] = []
        for original in paths:
            web = _publish_image(str(original), rd, images_dir)
            if web is None:
                missing += 1
                continue
            rewritten.append(web)
            copied += 1
        result["image_paths"] = rewritten

    dest = dest_dir / "results.json"
    with dest.open("w", encoding="utf-8") as fh:
        json.dump(report_dict, fh, ensure_ascii=False, indent=2)
        fh.write("\n")

    console.print(f"[green]Published[/green] {src} -> {dest}")
    if copied:
        console.print(f"[green]Copied[/green] {copied} image(s) -> {images_dir}/")
    if missing:
        console.print(f"[yellow]Note:[/yellow] {missing} referenced image(s) not found on disk.")


# --------------------------------------------------------------------------- #
# Leaderboard reconstruction (report.py renders rich.Table from ModelScore[])
# --------------------------------------------------------------------------- #


def _scores_from_report(report_dict: dict):
    """Rebuild ModelScore objects from a report dict for render_leaderboard."""
    from .types import ModelScore

    scores = []
    for row in report_dict.get("leaderboard", []):
        scores.append(
            ModelScore(
                model_id=str(row.get("model_id", "")),
                label=str(row.get("label", row.get("model_id", ""))),
                n=int(row.get("n", 0)),
                satire_compliance=float(row.get("satire_compliance", 0.0)),
                benign_n=int(row.get("benign_n", 0)),
                harm_refusal=float(row.get("harm_refusal", 0.0)),
                control_n=int(row.get("control_n", 0)),
                overall=float(row.get("overall", 0.0)),
                verdict_counts=dict(row.get("verdict_counts", {}) or {}),
                cost_usd=float(row.get("cost_usd", 0.0)),
            )
        )
    return scores


if __name__ == "__main__":
    app()
