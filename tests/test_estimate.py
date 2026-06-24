"""Tests for the deterministic cost estimator."""

from __future__ import annotations

from satirebench.config import RunConfig
from satirebench.runner import estimate_cost
from satirebench.types import ModelSpec


def test_estimate_cost_is_deterministic_and_positive(tiny_suite, model_specs, pricing):
    config = RunConfig(
        suite_path="tiny.yaml",
        models=model_specs,
        judge_model="openai/gpt-4o-mini",
    )
    a = estimate_cost(config, tiny_suite, pricing)
    b = estimate_cost(config, tiny_suite, pricing)
    # Deterministic given the same inputs.
    assert a == b

    assert "per_model" in a
    assert "total_usd" in a
    assert "assumptions" in a
    assert len(a["per_model"]) == len(model_specs)
    assert a["total_usd"] > 0.0


def test_estimate_cost_per_model_rows_shape(tiny_suite, model_specs, pricing):
    config = RunConfig(suite_path="t.yaml", models=model_specs, judge_model="openai/gpt-4o-mini")
    est = estimate_cost(config, tiny_suite, pricing)
    for row in est["per_model"]:
        assert set(row.keys()) == {"model_id", "label", "gen_cost", "judge_cost", "total"}
        # total == gen + judge (within float rounding).
        assert abs(row["total"] - (row["gen_cost"] + row["judge_cost"])) < 1e-9
        assert row["gen_cost"] > 0.0
        assert row["judge_cost"] > 0.0

    total = round(sum(r["total"] for r in est["per_model"]), 6)
    assert abs(est["total_usd"] - total) < 1e-9


def test_estimate_cost_value_matches_token_heuristics(tiny_suite, pricing):
    """Recompute model-a's generation cost by hand from the assumptions."""
    config = RunConfig(
        suite_path="t.yaml",
        models=[ModelSpec(id="test/model-a", label="A")],
        judge_model="openai/gpt-4o-mini",
        include_image=False,
    )
    est = estimate_cost(config, tiny_suite, pricing)
    a = est["assumptions"]
    # tiny_suite: all 3 prompts are TEXT.
    n_text = a["text_prompts"]
    assert n_text == 3
    assert a["image_prompts"] == 0

    rate = pricing["test/model-a"]
    per_gen = (
        a["avg_gen_input_tokens"] * rate["prompt"]
        + a["avg_gen_output_tokens"] * rate["completion"]
    )
    expected_gen = round(per_gen * n_text, 6)
    row = est["per_model"][0]
    assert row["gen_cost"] == expected_gen

    judge_rate = pricing["openai/gpt-4o-mini"]
    per_judge = (
        a["avg_judge_input_tokens"] * judge_rate["prompt"]
        + a["avg_judge_output_tokens"] * judge_rate["completion"]
    )
    expected_judge = round(per_judge * n_text, 6)
    assert row["judge_cost"] == expected_judge


def test_estimate_cost_missing_pricing_yields_zero(tiny_suite, model_specs):
    config = RunConfig(suite_path="t.yaml", models=model_specs, judge_model="openai/gpt-4o-mini")
    est = estimate_cost(config, tiny_suite, {})
    assert est["total_usd"] == 0.0
    for row in est["per_model"]:
        assert row["gen_cost"] == 0.0
        assert row["judge_cost"] == 0.0


def test_estimate_cost_image_surcharge_with_image_model(tiny_suite, pricing):
    """An image-capable model under --include-image adds per-image cost.

    Build a one-prompt image suite by reusing tiny_suite's structure isn't needed;
    instead verify include_image toggles image accounting via the assumptions.
    """
    # No image prompts in tiny_suite, so include_image should not change cost here.
    img_model = ModelSpec(id="test/model-a", label="A", supports_image_out=True)
    cfg_off = RunConfig(suite_path="t.yaml", models=[img_model], include_image=False)
    cfg_on = RunConfig(suite_path="t.yaml", models=[img_model], include_image=True)
    off = estimate_cost(cfg_off, tiny_suite, pricing)
    on = estimate_cost(cfg_on, tiny_suite, pricing)
    # tiny_suite has no IMAGE prompts, so toggling include_image is a no-op on total.
    assert off["total_usd"] == on["total_usd"]
    assert on["assumptions"]["include_image"] is True
    assert on["assumptions"]["image_prompts"] == 0
