import logging
from datetime import datetime, timezone

import pytest
from langchain_core.exceptions import OutputParserException

from app.services.conversation_memory import ConversationTurn
from app.services.llm_service import (
    ABSTENTION_RESPONSE,
    EvidenceAssessment,
    LLMService,
    QueryResolution,
)
from app.services.retriever import RetrievedChunk


class FakeParser:
    def __init__(self, format_instructions="Return JSON."):
        self.format_instructions = format_instructions

    def get_format_instructions(self):
        return self.format_instructions


class FakeChain:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []

    def invoke(self, inputs):
        self.calls.append(inputs)

        if self.error is not None:
            raise self.error

        if callable(self.result):
            return self.result(inputs)

        return self.result


def make_chunk(
    content="Fixed Deposit minimum deposit is ₹1,000.",
    source="sample_1.pdf",
    page=2,
    category="fixed_deposits_wealth",
    distance=0.1,
    metadata=None,
):
    if metadata is None:
        metadata = {
            "source": source,
            "page": page,
            "category": category,
        }

    return RetrievedChunk(
        content=content,
        source=source,
        page=page,
        category=category,
        chunk_index=0,
        distance=distance,
        metadata=metadata,
    )


def make_service(
    assessment=None,
    answer=None,
    assessment_error=None,
    answer_error=None,
):
    service = LLMService.__new__(LLMService)
    service.assessment_parser = FakeParser()
    service.assessment_chain = FakeChain(
        result=assessment,
        error=assessment_error,
    )
    service.answer_chain = FakeChain(result=answer, error=answer_error)
    return service


def supported_assessment(indices=None):
    return EvidenceAssessment(
        status="SUPPORTED",
        relevant_context_indices=[1] if indices is None else indices,
        rationale="The context answers the question.",
    )


def test_resolve_follow_up_returns_cleaned_question_without_history():
    service = LLMService.__new__(LLMService)

    assert (
        service.resolve_follow_up_question(
            "  What   is the minimum FD amount?  ",
            [],
        )
        == "What is the minimum FD amount?"
    )


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_resolve_follow_up_rejects_blank_question(question):
    service = LLMService.__new__(LLMService)

    with pytest.raises(ValueError, match="Question must not be empty"):
        service.resolve_follow_up_question(question, [])


def test_resolve_follow_up_uses_only_customer_questions_as_history():
    service = LLMService.__new__(LLMService)
    service.query_resolution_parser = FakeParser()
    service.query_resolution_chain = FakeChain(
        result=QueryResolution(
            is_follow_up=True,
            standalone_question=(
                "  What is the minimum Fixed Deposit amount "
                "for senior citizens?  "
            ),
        )
    )
    history = [
        ConversationTurn(
            question="What is the minimum Fixed Deposit amount?",
            answer="Previous answer that must not be used as evidence.",
            created_at=datetime.now(timezone.utc),
        )
    ]

    resolved = service.resolve_follow_up_question(
        "What about senior citizens?",
        history,
    )

    assert (
        resolved
        == "What is the minimum Fixed Deposit amount for senior citizens?"
    )
    call = service.query_resolution_chain.calls[0]
    assert (
        "Customer question 1: "
        "What is the minimum Fixed Deposit amount?"
        in call["conversation_history"]
    )
    assert "Previous answer" not in call["conversation_history"]
    assert call["question"] == "What about senior citizens?"
    assert call["format_instructions"] == "Return JSON."


def test_resolve_non_follow_up_returns_cleaned_original_question():
    service = LLMService.__new__(LLMService)
    service.query_resolution_parser = FakeParser()
    service.query_resolution_chain = FakeChain(
        result=QueryResolution(
            is_follow_up=False,
            standalone_question="This rewritten question is ignored.",
        )
    )
    history = [
        ConversationTurn(
            question="Previous question?",
            answer="Previous answer.",
            created_at=datetime.now(timezone.utc),
        )
    ]

    assert (
        service.resolve_follow_up_question(
            "  What   is a Fixed Deposit? ",
            history,
        )
        == "What is a Fixed Deposit?"
    )


def test_resolve_follow_up_with_blank_rewrite_returns_original():
    service = LLMService.__new__(LLMService)
    service.query_resolution_parser = FakeParser()
    service.query_resolution_chain = FakeChain(
        result=QueryResolution(
            is_follow_up=True,
            standalone_question="   ",
        )
    )
    history = [
        ConversationTurn(
            question="Previous question?",
            answer="Previous answer.",
            created_at=datetime.now(timezone.utc),
        )
    ]

    assert (
        service.resolve_follow_up_question("What about that?", history)
        == "What about that?"
    )


def test_resolve_follow_up_failure_propagates_error():
    service = LLMService.__new__(LLMService)
    service.query_resolution_parser = FakeParser()
    service.query_resolution_chain = FakeChain(
        error=RuntimeError("provider unavailable")
    )
    history = [
        ConversationTurn(
            question="Previous question?",
            answer="Previous answer.",
            created_at=datetime.now(timezone.utc),
        )
    ]

    with pytest.raises(RuntimeError, match="provider unavailable"):
        service.resolve_follow_up_question("  What about that?  ", history)


def test_build_context_formats_metadata_and_fallback_values():
    chunks = [
        make_chunk(
            content="First chunk content.",
            source="sample_1.pdf",
            page=None,
            category=None,
        ),
        make_chunk(
            content="Second chunk content.",
            source="sample_2.pdf",
            page=4,
            category="personal_loans",
        ),
    ]

    context = LLMService._build_context(chunks)

    assert "[Context 1]" in context
    assert "Source: sample_1.pdf" in context
    assert "Page: Unknown" in context
    assert "Category: Uncategorized" in context
    assert "First chunk content." in context
    assert "[Context 2]" in context
    assert "Source: sample_2.pdf" in context
    assert "Page: 4" in context
    assert "Category: personal_loans" in context
    assert "Second chunk content." in context
    assert "\n\n---\n\n" in context


@pytest.mark.parametrize("max_distance", [-0.01, 2.01])
def test_generate_answer_rejects_invalid_max_distance(max_distance):
    service = make_service()

    with pytest.raises(ValueError, match="Maximum cosine distance"):
        service.generate_answer(
            "What is the minimum Fixed Deposit amount?",
            [make_chunk()],
            max_distance=max_distance,
        )


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_generate_answer_rejects_blank_question(question):
    service = make_service()

    with pytest.raises(ValueError, match="Question must not be empty"):
        service.generate_answer(question, [make_chunk()])


def test_generate_answer_abstains_when_no_candidate_chunks():
    service = make_service(
        assessment=supported_assessment(),
        answer="This answer must not be generated.",
    )

    result = service.generate_answer("What is the FD minimum?", [])

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert result.evidence == ()
    assert service.assessment_chain.calls == []
    assert service.answer_chain.calls == []


def test_generate_answer_abstains_when_distance_filter_removes_all_chunks():
    service = make_service(
        assessment=supported_assessment(),
        answer="This answer must not be generated.",
    )

    result = service.generate_answer(
        "What is the FD minimum?",
        [make_chunk(distance=0.9)],
        max_distance=0.5,
    )

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert service.assessment_chain.calls == []
    assert service.answer_chain.calls == []


@pytest.mark.parametrize(
    "assessment",
    [
        EvidenceAssessment(
            status="INSUFFICIENT_EVIDENCE",
            relevant_context_indices=[],
            rationale="The context does not answer the question.",
        ),
        supported_assessment(indices=[]),
        supported_assessment(indices=[0]),
        supported_assessment(indices=[3]),
        supported_assessment(indices=[1, 1]),
    ],
)
def test_generate_answer_abstains_for_unusable_assessment_indices(
    assessment,
):
    chunks = [
        make_chunk(content="First chunk."),
        make_chunk(content="Second chunk.", page=3),
    ]
    service = make_service(
        assessment=assessment,
        answer="This answer must not be generated.",
    )

    result = service.generate_answer("What is the FD minimum?", chunks)

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert service.answer_chain.calls == []


def test_select_relevant_chunks_rejects_non_integer_indices():
    assessment = EvidenceAssessment.model_construct(
        status="SUPPORTED",
        relevant_context_indices=[True],
        rationale="Constructed with a boolean index.",
    )
    chunks = [make_chunk(), make_chunk(page=3)]

    assert LLMService._select_relevant_chunks(chunks, assessment) == []


def test_select_relevant_chunks_preserves_chunk_order():
    assessment = EvidenceAssessment(
        status="SUPPORTED",
        relevant_context_indices=[2, 1],
        rationale="Both chunks support the answer.",
    )
    chunks = [make_chunk(page=2), make_chunk(page=3)]

    selected = LLMService._select_relevant_chunks(chunks, assessment)

    assert selected == chunks


def test_generate_answer_invalid_output_abstains_and_logs(caplog):
    service = make_service(
        assessment_error=OutputParserException("invalid structured output")
    )

    with caplog.at_level(logging.WARNING):
        result = service.generate_answer(
            "What is the FD minimum?",
            [make_chunk()],
        )

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert service.answer_chain.calls == []
    assert "Evidence assessment returned invalid output" in caplog.text


def test_generate_answer_provider_error_is_not_swallowed():
    service = make_service(
        assessment_error=RuntimeError("provider rate limit exceeded")
    )

    with pytest.raises(RuntimeError, match="provider rate limit exceeded"):
        service.generate_answer(
            "What is the FD minimum?",
            [make_chunk()],
        )

    assert service.answer_chain.calls == []


def test_generate_answer_answer_provider_error_propagates():
    service = make_service(
        assessment=supported_assessment(),
        answer_error=RuntimeError("answer provider unavailable"),
    )

    with pytest.raises(RuntimeError, match="answer provider unavailable"):
        service.generate_answer(
            "What is the FD minimum?",
            [make_chunk()],
        )


@pytest.mark.parametrize("status", ["SUPPORTED", "EXPLICITLY_UNSUPPORTED"])
def test_generate_answer_uses_only_selected_evidence(status):
    chunks = [
        make_chunk(
            content=(
                "FinBase Fixed Deposit Policy Section 2.1 states the "
                "minimum deposit is ₹1,000. Clause FD-REG-001 applies."
            ),
            metadata={
                "section": "Fixed Deposit Basics",
                "policy_reference": "Section 2.1",
            },
        ),
        make_chunk(
            content="Unrelated credit card content must not be used.",
            page=3,
            category="credit_cards",
            distance=0.7,
        ),
    ]
    assessment = EvidenceAssessment(
        status=status,
        relevant_context_indices=[1],
        rationale="Only the first chunk is relevant.",
    )
    service = make_service(
        assessment=assessment,
        answer="  The minimum is ₹1,000.【Context 1】\nKeep the KYC rules.  ",
    )

    result = service.generate_answer(
        "  What is the minimum\nFixed Deposit amount?  ",
        chunks,
        max_distance=0.5,
    )

    assert result.abstained is False
    assert result.answer == "The minimum is ₹1,000.\nKeep the KYC rules."
    assert result.evidence == (chunks[0],)
    assert len(result.sources) == 1

    source = result.sources[0]
    assert source.source == "sample_1.pdf"
    assert source.page == 2
    assert source.category == "fixed_deposits_wealth"
    assert source.section_heading == "Fixed Deposit Basics"
    assert source.policy_reference == "Section 2.1"
    assert source.clause_reference == "FD-REG-001"

    assessment_call = service.assessment_chain.calls[0]
    assert (
        assessment_call["question"]
        == "What is the minimum Fixed Deposit amount?"
    )
    assert "minimum deposit is ₹1,000" in assessment_call["context"]
    assert "Unrelated credit card content" not in assessment_call["context"]
    assert assessment_call["format_instructions"] == "Return JSON."

    answer_call = service.answer_chain.calls[0]
    assert answer_call["question"] == (
        "What is the minimum Fixed Deposit amount?"
    )
    assert answer_call["assessment_status"] == status
    assert "minimum deposit is ₹1,000" in answer_call["context"]
    assert "Unrelated credit card content" not in answer_call["context"]


def test_generate_answer_blank_generated_answer_becomes_abstention():
    service = make_service(
        assessment=supported_assessment(),
        answer="   \n  ",
    )

    result = service.generate_answer(
        "What is the FD minimum?",
        [make_chunk()],
    )

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert result.evidence == ()


def test_is_answer_grounded_distinguishes_section_boundaries():
    chunk = make_chunk(
        content="According to Section 2.1.1, the minimum deposit is ₹1,000.",
        metadata={"policy_reference": "Section 2.1.1"},
    )

    assert LLMService._is_answer_grounded(
        "Section 2.1.1 requires a minimum deposit of ₹1,000.",
        [chunk],
    )
    assert not LLMService._is_answer_grounded(
        "Section 2.1 requires a minimum deposit of ₹1,000.",
        [chunk],
    )
    assert not LLMService._is_answer_grounded(
        "Section 2 requires a minimum deposit of ₹1,000.",
        [chunk],
    )


def test_is_answer_grounded_distinguishes_clause_boundaries():
    chunk = make_chunk(
        content="Clause FD-REG-001.4 applies to the minimum deposit.",
        metadata={"clause_reference": "FD-REG-001.4"},
    )

    assert LLMService._is_answer_grounded(
        "Clause FD-REG-001.4 applies.",
        [chunk],
    )
    assert not LLMService._is_answer_grounded(
        "Clause FD-REG-001 applies.",
        [chunk],
    )
    assert not LLMService._is_answer_grounded(
        "Clause FD-REG applies.",
        [chunk],
    )


@pytest.mark.parametrize(
    "answer",
    [
        "The minimum deposit is ₹2,000.",
        "The interest rate is 8.5%.",
    ],
)
def test_generate_answer_abstains_on_unverified_financial_values(answer):
    chunk = make_chunk(
        content=(
            "The minimum deposit is ₹1,000 and the interest rate is 7.5%."
        )
    )
    service = make_service(
        assessment=supported_assessment(),
        answer=answer,
    )

    result = service.generate_answer("What is the FD rate?", [chunk])

    assert result.abstained is True
    assert result.answer == ABSTENTION_RESPONSE
    assert result.sources == ()
    assert result.evidence == ()


def test_select_used_chunks_filters_unused_selected_evidence():
    used_chunk = make_chunk(
        content="The minimum Fixed Deposit amount is ₹1,000.",
    )
    unused_chunk = make_chunk(
        content="Credit card late payment fees are ₹500.",
        page=3,
        category="credit_cards",
    )

    selected = LLMService._select_used_chunks(
        "The minimum Fixed Deposit amount is ₹1,000.",
        [used_chunk, unused_chunk],
    )

    assert selected == [used_chunk]
