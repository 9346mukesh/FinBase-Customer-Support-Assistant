
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Validate an incoming customer chat request."""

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
        strict=True,
        description="Maximum number of knowledge-base chunks to retrieve.",
    )

    category: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="Optional knowledge-base category filter.",
    )

    conversation_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description=(
            "Existing conversation ID. Omit to start a new conversation."
        ),
    )


class SourceReferenceResponse(BaseModel):
    """Represent a source reference returned by the API."""

    source: str
    page: int | None = None
    category: str | None = None
    section_heading: str | None = None
    policy_reference: str | None = None
    clause_reference: str | None = None


class ChatResponse(BaseModel):
    """Represent the customer-support API response."""

    answer: str
    sources: list[SourceReferenceResponse] = Field(
        default_factory=list
    )
    abstained: bool
    conversation_id: str
