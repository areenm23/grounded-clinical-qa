"""Output contracts. ModelAnswer is what the model must emit; ServiceResponse is what callers receive."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    chunk_id: str
    quote: str = Field(min_length=3)


class ModelAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1)
    citations: list[Citation] = []
    codes: list[str] = []
    missing_information: list[str] = []


class ServiceResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    status: Literal["answered", "insufficient_evidence", "needs_review", "error"]
    answer: str
    citations: list[Citation] = []
    codes: list[str] = []
    missing_information: list[str] = []
    confidence: Literal["high", "medium", "low"]
    requires_human_review: bool
    review_reasons: list[str] = []
    tool_calls: list[dict] = []
    retrieved: list[dict] = []
    retrieval_mode: str = ""
    repaired: bool = False
    rejected_drafts: list[list[str]] = []
    model: str = ""
    prompt_version: str = ""
    usage: dict = {}
    latency_ms: int = 0
