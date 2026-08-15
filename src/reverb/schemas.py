from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class SeedTask(BaseModel):
    seed_id: str
    instruction: str
    input: str = ""
    output: str = ""
    split: Literal["train", "dev", "test"] = "train"


class AtomicConstraint(BaseModel):
    constraint_id: str
    seed_id: str
    category: str
    text: str
    position: int


class ConstrainedPrompt(BaseModel):
    prompt_id: str
    seed_id: str
    text: str
    constraints: list[AtomicConstraint]
    split: Literal["train", "dev", "test"]


class FlipRecord(BaseModel):
    flip_id: str
    prompt_id: str
    seed_id: str
    flipped_constraint_id: str
    original_constraint: str
    flipped_constraint: str
    original_prompt: str
    counterfactual_prompt: str
    flip_valid: bool = True
    flip_check_note: str = ""
    split: Literal["train", "dev", "test"]


class GenResponse(BaseModel):
    response_id: str
    flip_id: str
    side: Literal["original", "counterfactual"]
    sample_index: int
    model: str
    temperature: float
    text: str
    truncated: bool = False


class JudgeVerdict(BaseModel):
    description: str
    order: Literal["orig_first", "cf_first"]


class MatchVerdict(BaseModel):
    selected_is_target: bool
    votes_target: int
    votes_total: int
    confidence: float
    confidence_source: Literal["consistency", "none"] = "consistency"


class PairJudgment(BaseModel):
    candidate_id: str
    flip_id: str
    orig_response_id: str
    cf_response_id: str
    judge_forward: Optional[JudgeVerdict] = None
    judge_backward: Optional[JudgeVerdict] = None
    match_forward: Optional[MatchVerdict] = None
    match_backward: Optional[MatchVerdict] = None
    recovered: bool = False
    confidence: float = -1.0
    accepted: bool = False

    @model_validator(mode="after")
    def _confidence_requires_recovery(self):
        if self.accepted and not self.recovered:
            raise ValueError("accepted pair must be recovered")
        return self


class DPOExample(BaseModel):
    id: str
    prompt: str
    chosen: str
    rejected: str
    flip_id: str
    direction: Literal["forward", "backward"]
    confidence: float
    split: Literal["train", "dev", "test"]
