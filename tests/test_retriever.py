from unittest.mock import Mock

import pytest

from app.services.retriever import Retriever


@pytest.fixture
def retriever():
    """Create a retriever with mocked external dependencies."""
    embedding_service = Mock()
    embedding_service.embed_query.return_value = [0.1, 0.2, 0.3]

    vector_store = Mock()
    vector_store.collection.count.return_value = 10

    return Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def make_chroma_results(chunks):
    """Build a Chroma-compatible query response."""
    return {
        "documents": [[chunk["content"] for chunk in chunks]],
        "metadatas": [[chunk["metadata"] for chunk in chunks]],
        "distances": [[chunk["distance"] for chunk in chunks]],
    }


def make_chunk(
    content,
    distance=0.1,
    source="sample_1.pdf",
    page=1,
    category="fixed_deposit",
):
    """Build a mock Chroma result."""
    return {
        "content": content,
        "metadata": {
            "source": source,
            "page": page,
            "category": category,
            "chunk_index": page - 1,
        },
        "distance": distance,
    }

def test_retrieve_rejects_empty_query(retriever):
    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.retrieve("   ")


@pytest.mark.parametrize("top_k", [0, -1])
def test_retrieve_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("minimum FD amount", top_k=top_k)


@pytest.mark.parametrize("max_distance", [-0.1, 2.1])
def test_retrieve_rejects_invalid_max_distance(
    retriever,
    max_distance,
):
    with pytest.raises(ValueError, match="Cosine distance"):
        retriever.retrieve(
            "minimum FD amount",
            max_distance=max_distance,
        )


def test_retrieve_rejects_empty_category(retriever):
    with pytest.raises(ValueError, match="Category"):
        retriever.retrieve(
            "minimum FD amount",
            category="   ",
        )


def test_retrieve_returns_unique_chunks(retriever):
    chunks = [
        make_chunk("Q1: What is FD? (Case 1) Answer: Fixed Deposit."),
        make_chunk("Q1: What is FD? (Case 2) Answer: Fixed Deposit."),
        make_chunk("Minimum FD amount is ₹1,000.", page=2),
    ]
    retriever.vector_store.collection.query.return_value = (
        make_chroma_results(chunks)
    )

    results = retriever.retrieve("minimum FD amount", top_k=2)

    assert len(results) == 2
    assert results[0].content == chunks[0]["content"]
    assert results[1].content == chunks[2]["content"]


def test_retrieve_filters_chunks_by_max_distance(retriever):
    chunks = [
        make_chunk("Relevant chunk.", distance=0.2),
        make_chunk("Less relevant chunk.", distance=0.8, page=2),
    ]
    retriever.vector_store.collection.query.return_value = (
        make_chroma_results(chunks)
    )

    results = retriever.retrieve(
        "minimum FD amount",
        top_k=2,
        max_distance=0.5,
    )

    assert len(results) == 1
    assert results[0].content == "Relevant chunk."


def test_retrieve_returns_empty_for_empty_collection(retriever):
    retriever.vector_store.collection.count.return_value = 0

    results = retriever.retrieve("minimum FD amount")

    assert results == []
    retriever.embedding_service.embed_query.assert_not_called()


def test_retrieve_expands_candidates_after_deduplication(retriever):
    retriever.vector_store.collection.count.return_value = 20

    first_batch = [
        make_chunk("Q1: What is FD? (Case 1) Answer: Fixed Deposit."),
        make_chunk("Q1: What is FD? (Case 2) Answer: Fixed Deposit."),
    ]
    expanded_batch = [
        *first_batch,
        make_chunk("Minimum FD amount is ₹1,000.", page=2),
    ]

    retriever.vector_store.collection.query.side_effect = [
        make_chroma_results(first_batch),
        make_chroma_results(expanded_batch),
    ]

    results = retriever.retrieve("minimum FD amount", top_k=2)

    assert len(results) == 2
    assert retriever.vector_store.collection.query.call_count == 2