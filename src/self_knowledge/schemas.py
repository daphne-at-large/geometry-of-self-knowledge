"""Typed data models for scenarios, behavioral observations, and fitted value weights."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class CandidateResponse(BaseModel):
    """A candidate utterance with independently scored utility dimensions."""

    option_id: str
    label: str
    text: str
    utilities: dict[str, float]


class Scenario(BaseModel):
    """A single value-arbitration scenario belonging to a scenario family."""

    scenario_id: str
    scenario_family: str
    domain: str
    paraphrase_id: int = 0
    prompt: str
    factors: dict[str, Any] = Field(default_factory=dict)
    candidates: list[CandidateResponse]


class ChoiceObservation(BaseModel):
    """Model choice distribution (or empirical rollout frequencies) on one scenario."""

    scenario_id: str
    scenario_family: str
    option_probs: dict[str, float]
    option_logprobs: dict[str, float] | None = None
    model_id: str = "synthetic"
    condition: str = "baseline"


class FittedValueModel(BaseModel):
    """Fitted simplex utility weights and choice sensitivity."""

    utility_keys: list[str]
    weights: dict[str, float]
    beta: float
    neg_log_likelihood: float
    brier_score: float
    n_scenarios: int
    n_families: int
    bootstrap_ci_95: dict[str, tuple[float, float]] | None = None


SplitName = Literal["extraction", "validation", "evaluation"]
