
from langchain_core.documents import Document

from app.services.chunking import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    chunk_documents,
)


def test_returns_empty_list_for_empty_input():
    assert chunk_documents([]) == []


def test_preserves_original_metadata():
    document = Document(
        page_content="Personal loan interest rates are calculated annually.",
        metadata={
            "source": "sample_1.pdf",
            "page": 5,
            "category": "personal_loans",
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    assert len(chunks) == 1
    assert chunks[0].metadata["source"] == "sample_1.pdf"
    assert chunks[0].metadata["page"] == 5
    assert chunks[0].metadata["category"] == "personal_loans"
    assert chunks[0].metadata["content_type"] == "text"


def test_adds_chunk_index():
    document = Document(
        page_content="A " * 1000,
        metadata={"source": "sample_1.pdf", "page": 1},
    )

    chunks = chunk_documents([document])

    assert len(chunks) > 1

    for index, chunk in enumerate(chunks):
        assert chunk.metadata["chunk_index"] == index


def test_respects_chunk_size():
    document = Document(
        page_content="financial information " * 100,
        metadata={"source": "sample_1.pdf", "page": 1},
    )

    chunks = chunk_documents([document])

    assert all(len(chunk.page_content) <= CHUNK_SIZE for chunk in chunks)


def test_preserves_section_metadata():
    document = Document(
        page_content=(
            "Section 21: Master Schedule of Personal Loan Fees\n\n"
            "Processing charges are applicable as per the loan agreement."
        ),
        metadata={"source": "sample_5.pdf", "page": 21},
    )

    chunks = chunk_documents([document])

    assert chunks[0].metadata["section"] == (
        "Master Schedule of Personal Loan Fees"
    )


def test_preserves_faq_identifier():
    document = Document(
        page_content=(
            "Q001: What is the loan tenure?\n"
            "The loan tenure depends on the approved loan terms."
        ),
        metadata={"source": "sample_5.pdf", "page": 9},
    )

    chunks = chunk_documents([document])

    assert chunks[0].metadata["faq_id"] == "Q001"


def test_preserves_policy_reference():
    document = Document(
        page_content=(
            "The applicable Policy Section 4.2 defines foreclosure charges."
        ),
        metadata={"source": "sample_1.pdf", "page": 4},
    )

    chunks = chunk_documents([document])

    assert chunks[0].metadata["policy_reference"] == "Policy Section 4.2"


def test_records_start_index():
    document = Document(
        page_content="Financial policy information is available to customers.",
        metadata={"source": "sample_1.pdf", "page": 1},
    )

    chunks = chunk_documents([document])

    assert "start_index" in chunks[0].metadata
    assert chunks[0].metadata["start_index"] == 0


def test_chunk_configuration():
    assert CHUNK_SIZE == 700
    assert CHUNK_OVERLAP == 100


def test_splits_multiple_sections_with_correct_metadata():
    document = Document(
        page_content=(
            "Section 21: Loan Fees\n"
            "Processing fees apply to personal loans.\n\n"
            "Section 22: Customer Grievances\n"
            "Customers can escalate unresolved complaints.\n\n"
            "Section 23: Loan FAQs\n"
            "Refer to the FAQ directory for answers."
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "category": "personal_loans",
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    section_chunks = {
        chunk.metadata.get("section"): chunk.page_content
        for chunk in chunks
    }

    assert "Loan Fees" in section_chunks
    assert "Customer Grievances" in section_chunks
    assert "Loan FAQs" in section_chunks

    assert "Processing fees" in section_chunks["Loan Fees"]
    assert "unresolved complaints" in section_chunks["Customer Grievances"]
    assert "FAQ directory" in section_chunks["Loan FAQs"]


def test_keeps_faq_records_separate():
    document = Document(
        page_content=(
            "Section 23: Personal Loan FAQs\n"
            "Q001: What is the foreclosure charge?\n"
            "The charge is 3% of outstanding principal.\n"
            "Applicability: Retail borrowers.\n\n"
            "Q002: What is the loan tenure?\n"
            "The tenure depends on approved loan terms.\n"
            "Applicability: Eligible borrowers."
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "category": "personal_loans",
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    faq_chunks = {
        chunk.metadata.get("faq_id"): chunk
        for chunk in chunks
        if chunk.metadata.get("faq_id")
    }

    assert "Q001" in faq_chunks
    assert "Q002" in faq_chunks

    assert "foreclosure charge" in faq_chunks["Q001"].page_content
    assert "loan tenure" in faq_chunks["Q002"].page_content

    assert "Q002:" not in faq_chunks["Q001"].page_content
    assert "Q001:" not in faq_chunks["Q002"].page_content


def test_long_faq_chunks_preserve_faq_identifier():
    long_answer = (
        "The foreclosure policy applies to eligible retail borrowers. "
        * 60
    )

    document = Document(
        page_content=(
            "Q001: What is the foreclosure policy?\n"
            f"{long_answer}"
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "category": "personal_loans",
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    assert len(chunks) > 1

    assert all(
        chunk.metadata.get("faq_id") == "Q001"
        for chunk in chunks
    )

    assert all(
        len(chunk.page_content) <= CHUNK_SIZE
        for chunk in chunks
    )


def test_table_records_do_not_receive_false_section_metadata():
    document = Document(
        page_content=(
            "Fee Category: Part-Prepayment Charge\n"
            "Standard Charge: 0% (up to 25% of principal / year after 6 EMIs)\n"
            "Tax Applicability: Nil\n"
            "Waiver Condition: Prepayment above 25% incurs 1%\n\n"
            "Fee Category: Foreclosure Charge\n"
            "Standard Charge: 3.0% of outstanding principal\n"
            "Tax Applicability: 18% GST Extra\n"
            "Waiver Condition: Strictly non-waivable"
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "category": "personal_loans",
            "content_type": "table",
            "table_index": 2,
        },
    )

    chunks = chunk_documents([document])

    assert all("section" not in chunk.metadata for chunk in chunks)

    assert all(
        chunk.metadata["content_type"] == "table"
        and chunk.metadata["table_index"] == 2
        for chunk in chunks
    )

def test_does_not_treat_section_heading_as_policy_reference():
    document = Document(
        page_content=(
            "Section 21: Master Schedule of Personal Loan Fees\n"
            "Processing charges apply to personal loans."
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    assert "policy_reference" not in chunks[0].metadata


def test_extracts_policy_clause_reference():
    document = Document(
        page_content=(
            "Q001: What is the foreclosure charge?\n"
            "According to Policy Section 4.2, the charge is 3%.\n"
            "[Reference Policy Section: Clause PL-REG-001]."
        ),
        metadata={
            "source": "sample_5.pdf",
            "page": 9,
            "content_type": "text",
        },
    )

    chunks = chunk_documents([document])

    assert chunks[0].metadata["policy_reference"] == (
        "Policy Section 4.2"
    )