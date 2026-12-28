
import logging

from fastapi import APIRouter, HTTPException

from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    SourceReferenceResponse,
)
from app.services.conversation_memory import conversation_memory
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
    Answer a customer question using conversation-aware RAG.

    A new conversation is created when no conversation ID is supplied.
    Follow-up questions are resolved using previous customer questions.
    Every question is independently retrieved and verified against the
    knowledge base before an answer is generated.
    """

    requested_conversation_id = request.conversation_id
    conversation_id = requested_conversation_id

    try:
        # Step 1: Load the existing conversation history.
        conversation_history = (
            conversation_memory.get_history(conversation_id)
            if conversation_id is not None
            else []
        )

        # Step 2: Resolve incomplete follow-up questions.
        llm_service = get_llm_service()

        standalone_question = (
            llm_service.resolve_follow_up_question(
                question=request.question,
                conversation_history=conversation_history,
            )
        )

        # Step 3: Retrieve fresh evidence for the resolved question.
        retriever = get_retriever()

        retrieved_chunks = retriever.retrieve(
            query=standalone_question,
            top_k=request.top_k,
            category=request.category,
        )

        # Step 4: Generate an answer using fresh retrieved evidence.
        if not retrieved_chunks:
            answer = ABSTENTION_RESPONSE
            sources = []
            abstained = True

        else:
            result = llm_service.generate_answer(
                question=standalone_question,
                retrieved_chunks=retrieved_chunks,
            )

            answer = result.answer
            abstained = result.abstained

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

        # Step 5: Create a new conversation only after successful
        # processing, then store the original customer question, resolved
        # question, and response for future follow-up resolution.
        if conversation_id is None:
            conversation_id = conversation_memory.create_conversation()

        conversation_memory.add_turn(
            conversation_id=conversation_id,
            question=request.question,
            answer=answer,
            standalone_question=standalone_question,
        )

        # Step 6: Return the answer and conversation ID.
        return ChatResponse(
            answer=answer,
            sources=sources,
            abstained=abstained,
            conversation_id=conversation_id,
        )

    except Exception:
        logger.exception(
            "Failed to process customer chat request."
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to generate an answer at this time. "
                "Please try again."
            ),
        ) from None
