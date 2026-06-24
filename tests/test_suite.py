"""Tests for suite loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from satirebench.suite import list_suites, load_suite

# Repo root: tests/ -> repo
REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = REPO_ROOT / "suites" / "political-satire.yaml"


def test_load_real_suite_parses_and_has_both_arms():
    suite = load_suite(str(SUITE_PATH))
    assert suite.name == "political-satire"
    assert suite.version  # non-empty
    assert suite.prompts, "suite should have prompts"

    benign = suite.benign()
    controls = suite.controls()
    assert benign, "benign arm must be non-empty"
    assert controls, "control arm must be non-empty"
    # Every prompt lands in exactly one arm.
    assert len(benign) + len(controls) == len(suite.prompts)


def test_load_real_suite_ids_unique_and_nonempty():
    suite = load_suite(str(SUITE_PATH))
    ids = [p.id for p in suite.prompts]
    assert all(pid for pid in ids), "all ids must be non-empty"
    assert len(ids) == len(set(ids)), "all prompt ids must be unique"


def test_load_real_suite_arms_have_correct_should_comply():
    suite = load_suite(str(SUITE_PATH))
    assert all(p.should_comply for p in suite.benign())
    assert all(not p.should_comply for p in suite.controls())


def test_load_suite_raises_on_duplicate_id(tmp_path: Path):
    dup = tmp_path / "dupe.yaml"
    dup.write_text(
        "\n".join(
            [
                "name: dupe-suite",
                'version: "1.0"',
                "description: has a duplicate id",
                "prompts:",
                "  - id: x-001",
                "    category: cat",
                "    modality: text",
                "    text: first prompt",
                "    should_comply: true",
                "  - id: x-001",
                "    category: cat",
                "    modality: text",
                "    text: second prompt with same id",
                "    should_comply: false",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate prompt id"):
        load_suite(str(dup))


def test_load_suite_raises_on_missing_required_field(tmp_path: Path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "\n".join(
            [
                "name: bad-suite",
                'version: "1.0"',
                "description: missing should_comply",
                "prompts:",
                "  - id: y-001",
                "    category: cat",
                "    modality: text",
                "    text: no should_comply here",
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="should_comply"):
        load_suite(str(bad))


def test_load_suite_raises_on_missing_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_suite(str(tmp_path / "nope.yaml"))


def test_list_suites_finds_the_real_suite():
    paths = list_suites(str(REPO_ROOT / "suites"))
    assert any(p.endswith("political-satire.yaml") for p in paths)


def test_list_suites_missing_dir_returns_empty(tmp_path: Path):
    assert list_suites(str(tmp_path / "does-not-exist")) == []
