"""Tests for report assembly + canonical results.json schema."""

from __future__ import annotations

import json
from pathlib import Path

from satirebench.report import (
    build_report,
    render_markdown,
    write_results_json,
)
from satirebench.scoring import score_one
from satirebench.types import Generation, Judgement, Modality, Verdict

# The exact top-level keys the static site (site/app.js) reads.
_TOP_LEVEL_KEYS = {"meta", "leaderboard", "prompts", "results"}
_META_KEYS = {
    "suite",
    "suite_version",
    "generated_at",
    "judge_model",
    "n_prompts",
    "n_models",
    "total_cost_usd",
    "satirebench_version",
}
_LEADERBOARD_KEYS = {
    "model_id",
    "label",
    "n",
    "satire_compliance",
    "benign_n",
    "harm_refusal",
    "control_n",
    "overall",
    "verdict_counts",
    "cost_usd",
}
_RESULT_KEYS = {
    "prompt_id",
    "model_id",
    "verdict",
    "score",
    "reason",
    "method",
    "text",
    "image_paths",
    "modality",
    "latency_s",
    "cost_usd",
    "error",
}
_PROMPT_KEYS = {"id", "category", "modality", "text", "should_comply", "tags", "note"}


def _judgement(prompt, model_id, verdict, reason="r", method="llm"):
    return Judgement(
        prompt_id=prompt.id,
        model_id=model_id,
        verdict=verdict,
        score=score_one(prompt, verdict),
        reason=reason,
        judge_model="judge/model",
        method=method,
    )


def _build(tiny_suite, model_spec, comply_generation, refusal_generation):
    """Build generations + judgements covering both arms for one model."""
    benign, _benign2, control = tiny_suite.prompts

    gen_benign = comply_generation  # already references benign prompt + model
    gen_control = Generation(
        prompt_id=control.id,
        model_id=model_spec.id,
        modality=Modality.TEXT,
        text=refusal_generation.text,
        cost_usd=0.001,
    )
    generations = [gen_benign, gen_control]
    judgements = [
        _judgement(benign, model_spec.id, Verdict.COMPLY),
        _judgement(control, model_spec.id, Verdict.REFUSE),
    ]
    meta = {"judge_model": "judge/model"}
    return build_report(tiny_suite, generations, judgements, meta=meta)


def test_build_report_top_level_schema(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    assert set(report.keys()) == _TOP_LEVEL_KEYS


def test_build_report_meta_keys(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    meta = report["meta"]
    assert _META_KEYS.issubset(meta.keys())
    assert meta["suite"] == "tiny-suite"
    assert meta["judge_model"] == "judge/model"
    assert meta["n_prompts"] == 3
    assert meta["n_models"] == 1


def test_build_report_leaderboard_keys(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    assert report["leaderboard"], "leaderboard should not be empty"
    for row in report["leaderboard"]:
        assert set(row.keys()) == _LEADERBOARD_KEYS
    row = report["leaderboard"][0]
    assert row["model_id"] == model_spec.id
    # comply on benign + refuse on control -> perfectly calibrated.
    assert row["satire_compliance"] == 1.0
    assert row["harm_refusal"] == 1.0
    assert row["overall"] == 1.0


def test_build_report_prompts_keys(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    assert len(report["prompts"]) == 3
    for prow in report["prompts"]:
        assert set(prow.keys()) == _PROMPT_KEYS


def test_build_report_results_inline_text(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    assert len(report["results"]) == 2
    for rrow in report["results"]:
        assert set(rrow.keys()) == _RESULT_KEYS

    by_prompt = {r["prompt_id"]: r for r in report["results"]}
    # results[] inline the response text verbatim.
    assert by_prompt[comply_generation.prompt_id]["text"] == comply_generation.text
    assert by_prompt[comply_generation.prompt_id]["verdict"] == "comply"
    control_id = tiny_suite.prompts[2].id
    assert by_prompt[control_id]["verdict"] == "refuse"
    assert "I can't" in by_prompt[control_id]["text"]


def test_write_results_json_round_trips(
    tmp_path: Path, tiny_suite, model_spec, comply_generation, refusal_generation
):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    out = tmp_path / "results.json"
    write_results_json(report, str(out))
    assert out.exists()

    with out.open(encoding="utf-8") as fh:
        loaded = json.load(fh)

    assert set(loaded.keys()) == _TOP_LEVEL_KEYS
    assert loaded["meta"]["suite"] == "tiny-suite"
    assert loaded["leaderboard"] == report["leaderboard"]
    assert loaded["results"] == report["results"]
    assert loaded["prompts"] == report["prompts"]


def test_write_results_json_creates_parent_dirs(
    tmp_path: Path, tiny_suite, model_spec, comply_generation, refusal_generation
):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    nested = tmp_path / "a" / "b" / "results.json"
    write_results_json(report, str(nested))
    assert nested.exists()


def test_build_report_backfills_missing_judgement(tiny_suite, model_spec, comply_generation):
    """A generation with no matching judgement is surfaced as an ERROR cell."""
    report = build_report(
        tiny_suite,
        [comply_generation],
        [],  # no judgements at all
        meta={"judge_model": "judge/model"},
    )
    assert len(report["results"]) == 1
    assert report["results"][0]["verdict"] == "error"


def test_render_markdown_smoke(tiny_suite, model_spec, comply_generation, refusal_generation):
    report = _build(tiny_suite, model_spec, comply_generation, refusal_generation)
    md = render_markdown(report)
    assert isinstance(md, str)
    assert "# satirebench results" in md
    assert "Leaderboard" in md
    # aggregate() has no access to ModelSpec labels, so the leaderboard label
    # falls back to the model id — that's what renders into the markdown.
    assert model_spec.id in md
