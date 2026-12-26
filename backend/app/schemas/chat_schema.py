
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Validate an incoming customer-support question."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Customer's financial question.",
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Maximum number of knowledge-base chunks to retrieve.",
    )

    category: str | None = Field(
        default=None,
        max_length=100,
        description="Optional knowledge-base category filter.",
    )


class SourceReferenceResponse(BaseModel):
    """Represent a verified source citation in the API response."""

    source: str
    page: int | None = None
    category: str | None = None
    section_heading: str | None = None
    policy_reference: str | None = None
    clause_reference: str | None = None

class ChatResponse(BaseModel):
    """Represent the generated answer and its supporting references."""

    answer: str
    sources: list[SourceReferenceResponse] = Field(
        default_factory=list
    )
    abstained: bool
