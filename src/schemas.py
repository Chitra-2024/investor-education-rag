from typing import List, Optional

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Citation(BaseModel):
    doc: str
    page: int
    chunk_id: int


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]
    refused: bool
    refusal_reason: Optional[str] = None
    latency_ms: float


class LLMReply(BaseModel):
    """The shape we demand from the model. Note: no doc names or page numbers."""
    can_answer: bool
    answer: str = ""
    used_passages: List[int] = Field(default_factory=list)