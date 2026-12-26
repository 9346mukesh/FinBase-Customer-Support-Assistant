
import logging

from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    SourceReferenceResponse,
)
from app.services.llm_service import (
    ABSTENTION_RESPONSE,
    get_llm_service,
)
from app.services.retriever import get_retriever


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post("", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """
    Answer a customer question using the FinBase knowledge base.

    Pipeline:
        Customer Question
        -> Retrieval
        -> Context
        -> LLM
        -> Grounded Answer
    """

    # Step 1: Retrieve relevant knowledge-base chunks.
    retriever = get_retriever()

    retrieved_chunks = retriever.retrieve(
        query=request.question,
        top_k=request.top_k,
        category=request.category,
    )

    # Step 2: Abstain when retrieval returns no context.
    # This avoids initializing or calling Groq unnecessarily.
    if not retrieved_chunks:
        return ChatResponse(
            answer=ABSTENTION_RESPONSE,
            sources=[],
            abstained=True,
        )

    # Step 3: Generate an answer using the retrieved context.
    try:
        llm_service = get_llm_service()

        result = llm_service.generate_answer(
            question=request.question,
            retrieved_chunks=retrieved_chunks,
        )

    except Exception:
        logger.exception("Failed to generate a customer-support answer.")

        raise HTTPException(
            status_code=502,
            detail="Unable to generate an answer at this time. Please try again.",
        ) from None

    # Step 4: Convert service references into API response models.
    sources = [
        SourceReferenceResponse(
            source=source.source,
            page=source.page,
            category=source.category,
            section_heading=source.section_heading,
            policy_reference=source.policy_reference,
            clause_reference=source.clause_reference,
        )
        for source in result.sources
    ]

    return ChatResponse(
        answer=result.answer,
        sources=sources,
        abstained=result.abstained,
    )
