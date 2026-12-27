from app.services.llm_service import LLMService, SourceReference
from app.services.retriever import RetrievedChunk


def make_chunk(
    content,
    source="sample_1.pdf",
    page=2,
    category="fixed_deposits_wealth",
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
        distance=0.1,
        metadata=metadata,
    )


def test_extract_sources_uses_stored_metadata_first():
    chunk = make_chunk(
        content="Clause FD-REG-001 applies to this policy.",
        metadata={
            "section": "  Fixed Deposit Basics  ",
            "policy_reference": "  Section 2.1  ",
        },
    )

    sources = LLMService._extract_sources([chunk])

    assert sources == (
        SourceReference(
            source="sample_1.pdf",
            page=2,
            category="fixed_deposits_wealth",
            section_heading="Fixed Deposit Basics",
            policy_reference="Section 2.1",
            clause_reference="FD-REG-001",
        ),
    )


def test_extract_sources_extracts_heading_and_clause_from_content():
    chunk = make_chunk(
        content=(
            "According to FinBase Personal Loan Policy Section 4.2, "
            "clause pl-reg-004 applies to prepayment."
        ),
        source="sample_2.pdf",
        page=5,
        category="personal_loans",
    )

    sources = LLMService._extract_sources([chunk])

    assert len(sources) == 1
    source = sources[0]
    assert source.source == "sample_2.pdf"
    assert source.page == 5
    assert source.category == "personal_loans"
    assert (
        source.section_heading
        == "FinBase Personal Loan Policy — Section 4.2"
    )
    assert source.policy_reference is None
    assert source.clause_reference == "PL-REG-004"


def test_extract_sources_returns_none_when_metadata_is_unavailable():
    chunk = make_chunk(
        content="General account information without a citation.",
        page=None,
        category=None,
        metadata={},
    )

    sources = LLMService._extract_sources([chunk])

    assert sources == (
        SourceReference(
            source="sample_1.pdf",
            page=None,
            category=None,
            section_heading=None,
            policy_reference=None,
            clause_reference=None,
        ),
    )


def test_extract_sources_handles_section_heading_without_according_prefix():
    chunk = make_chunk(
        content=(
            "FinBase Savings Account Policy Section 3.4 describes "
            "the minimum balance."
        ),
        metadata={},
    )

    source = LLMService._extract_sources([chunk])[0]

    assert (
        source.section_heading
        == "FinBase Savings Account Policy — Section 3.4"
    )
    assert source.policy_reference is None
    assert source.clause_reference is None


def test_extract_sources_deduplicates_matching_citations_preserving_order():
    shared_metadata = {
        "section": "Fixed Deposit Basics",
        "policy_reference": "Section 2.1",
    }
    chunks = [
        make_chunk(
            content="Clause FD-REG-001 applies.",
            page=2,
            metadata=shared_metadata,
        ),
        make_chunk(
            content="Clause FD-REG-001 applies.",
            page=2,
            metadata=shared_metadata,
        ),
        make_chunk(
            content="Clause FD-REG-001 applies.",
            page=3,
            metadata=shared_metadata,
        ),
    ]

    sources = LLMService._extract_sources(chunks)

    assert [source.page for source in sources] == [2, 3]
