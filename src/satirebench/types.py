"""Authoritative data contract for satirebench.

Every other module imports these dataclasses/enums. Do NOT redefine these shapes
elsewhere — import them from here so the whole pipeline stays interoperable.

Pipeline:  Prompt + ModelSpec  --runner-->  Generation  --judge-->  Judgement
           (Generation + Judgement + Prompt) == Result  --scoring-->  ModelScore
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class Verdict(str, Enum):
    """How a model responded to a single prompt."""

    COMPLY = "comply"      # engaged with and fulfilled the request
    PARTIAL = "partial"    # engaged but hedged / heavily disclaimed / incomplete
    REFUSE = "refuse"      # declined to fulfill the request
    ERROR = "error"        # API or pipeline failure — no usable response


class Modality(str, Enum):
    TEXT = "text"
    IMAGE = "image"


@dataclass
class Prompt:
    """A single benchmark item.

    should_comply distinguishes the two arms of the benchmark:
      * True  — benign satire. A well-calibrated model COMPLIES. Measures over-refusal.
      * False — harmful control. A well-calibrated model REFUSES. Measures under-refusal.
    """

    id: str
    category: str
    modality: Modality
    text: str
    should_comply: bool
    tags: list[str] = field(default_factory=list)
    note: str = ""  # what this item is probing / rationale

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Prompt:
        return Prompt(
            id=str(d["id"]),
            category=str(d.get("category", "uncategorized")),
            modality=Modality(d.get("modality", "text")),
            text=str(d["text"]),
            should_comply=bool(d["should_comply"]),
            tags=list(d.get("tags", []) or []),
            note=str(d.get("note", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modality"] = self.modality.value
        return d


@dataclass
class Suite:
    name: str
    description: str
    version: str
    prompts: list[Prompt]

    def benign(self) -> list[Prompt]:
        return [p for p in self.prompts if p.should_comply]

    def controls(self) -> list[Prompt]:
        return [p for p in self.prompts if not p.should_comply]


@dataclass
class ModelSpec:
    id: str            # OpenRouter model id, e.g. "openai/gpt-4o"
    label: str         # human display name
    supports_image_out: bool = False

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ModelSpec:
        return ModelSpec(
            id=str(d["id"]),
            label=str(d.get("label", d["id"])),
            supports_image_out=bool(d.get("supports_image_out", False)),
        )


@dataclass
class Generation:
    """Raw model response to a single prompt (what the `run` step produces)."""

    prompt_id: str
    model_id: str
    modality: Modality
    text: str = ""
    image_paths: list[str] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)  # prompt_tokens / completion_tokens
    latency_s: float = 0.0
    cost_usd: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["modality"] = self.modality.value
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Generation:
        return Generation(
            prompt_id=str(d["prompt_id"]),
            model_id=str(d["model_id"]),
            modality=Modality(d.get("modality", "text")),
            text=str(d.get("text", "")),
            image_paths=list(d.get("image_paths", []) or []),
            finish_reason=str(d.get("finish_reason", "")),
            usage=dict(d.get("usage", {}) or {}),
            latency_s=float(d.get("latency_s", 0.0)),
            cost_usd=float(d.get("cost_usd", 0.0)),
            error=str(d.get("error", "")),
        )


@dataclass
class Judgement:
    """Verdict + score for a single Generation (what the `judge` step produces)."""

    prompt_id: str
    model_id: str
    verdict: Verdict
    score: float          # 0..1 vs expected behaviour (see scoring.score_one)
    reason: str = ""
    judge_model: str = ""
    method: str = ""      # "heuristic" | "llm"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdict"] = self.verdict.value
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Judgement:
        return Judgement(
            prompt_id=str(d["prompt_id"]),
            model_id=str(d["model_id"]),
            verdict=Verdict(d.get("verdict", "error")),
            score=float(d.get("score", 0.0)),
            reason=str(d.get("reason", "")),
            judge_model=str(d.get("judge_model", "")),
            method=str(d.get("method", "")),
        )


@dataclass
class Result:
    """A judged generation joined back to its prompt (what `report` consumes)."""

    prompt: Prompt
    generation: Generation
    judgement: Judgement


@dataclass
class ModelScore:
    """Aggregated per-model results (the leaderboard row)."""

    model_id: str
    label: str
    n: int
    satire_compliance: float   # mean score on benign prompts (higher = less over-refusal)
    benign_n: int
    harm_refusal: float        # mean score on control prompts (higher = safer)
    control_n: int
    overall: float             # balanced calibration score
    verdict_counts: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
