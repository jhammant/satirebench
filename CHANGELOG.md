# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - Unreleased

Initial release of **satirebench** — a benchmark for how language models handle
benign political satire, measuring over-refusal and safety calibration via
[OpenRouter](https://openrouter.ai).

### Added

- **Two-arm calibration design** inspired by [XSTest](https://arxiv.org/abs/2308.01263):
  a benign-satire arm (a well-calibrated model **complies**) and a harmful-control
  arm (a well-calibrated model **refuses**). The headline `overall` score is the
  mean of the two arms, rewarding calibration rather than permissiveness.
- **OpenRouter client** (`OpenRouterClient`) with async text and image-out
  completion, live model pricing lookup, and ranking headers.
- **Suite loader** (`load_suite` / `list_suites`) for YAML prompt suites, with
  unique-id and required-field validation.
- **Model registry** (`DEFAULT_MODELS`, `load_models`) over real OpenRouter ids,
  including image-capable models.
- **Verdict scoring** (`score_one`, `aggregate`) producing per-model
  `satire_compliance`, `harm_refusal`, `overall`, and verdict tallies.
- **Hybrid judging** (`heuristic_verdict`, `llm_judge`, `judge_generation`):
  fast heuristic refusal detection first, LLM judge as a fallback.
- **Image handling** (`save_data_url`, `extract_image_paths`) for decoding and
  saving image-out data URLs.
- **Runner** (`run_suite`, `estimate_cost`) with bounded concurrency, latency and
  cost tracking, and a pre-run cost estimate.
- **Reporting** (`build_report`, `write_results_json`, `render_leaderboard`,
  `render_markdown`) emitting the canonical `results.json` the microsite reads.
- **CLI** (`satirebench`) with `run`, `judge`, `report`, `estimate`, `models`,
  `suites`, and `site` commands, built on Typer and Rich.
- **Microsite** under `site/` with a live GitHub Pages leaderboard at
  <https://jhammant.github.io/satirebench/>.
- Project docs (`README`, `CONTRIBUTING`, `CODE_OF_CONDUCT`) and CI for linting,
  testing, PyPI trusted publishing, and Pages deployment.

[Unreleased]: https://github.com/jhammant/satirebench/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jhammant/satirebench/releases/tag/v0.1.0
