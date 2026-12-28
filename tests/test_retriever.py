from unittest.mock import Mock

import pytest

from app.services.retriever import Retriever
from app.services.vector_store import VectorMatch


@pytest.fixture
def retriever():
    """Create a retriever with mocked external dependencies."""
    embedding_service = Mock()
    embedding_service.embed_query.return_value = [0.1, 0.2, 0.3]

    vector_store = Mock()
    vector_store.count.return_value = 10

    return Retriever(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )


def make_match(
    content,
    distance=0.1,
    source="sample_1.pdf",
    page=1,
    category="fixed_deposit",
):
    """Build a Pinecone-style match."""
    metadata = {
        "source": source,
        "page": page,
        "category": category,
        "chunk_index": page - 1,
    }

    return VectorMatch(
        id=f"{source}:{page}",
        content=content,
        metadata=metadata,
        score=1.0 - distance,
        distance=distance,
    )


def test_retrieve_rejects_empty_query(retriever):
    with pytest.raises(ValueError, match="Query must not be empty"):
        retriever.retrieve("   ")


@pytest.mark.parametrize("top_k", [0, -1, True, False, 1.5, "5"])
def test_retrieve_rejects_invalid_top_k(retriever, top_k):
    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("minimum FD amount", top_k=top_k)


@pytest.mark.parametrize("max_distance", [-0.1, 2.1, True, "0.5", float("nan")])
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


def test_retrieve_rejects_non_string_category(retriever):
    with pytest.raises(ValueError, match="Category"):
        retriever.retrieve(
            "minimum FD amount",
            category=123,
        )


def test_retrieve_returns_unique_chunks(retriever):
    chunks = [
        make_match("Q1: What is FD? (Case 1) Answer: Fixed Deposit."),
        make_match("Q1: What is FD? (Case 2) Answer: Fixed Deposit."),
        make_match("Minimum FD amount is ₹1,000.", page=2),
    ]
    retriever.vector_store.query.return_value = chunks

    results = retriever.retrieve("minimum FD amount", top_k=2)

    assert len(results) == 2
    assert results[0].content == chunks[0].content
    assert results[1].content == chunks[2].content


def test_retrieve_filters_chunks_by_max_distance(retriever):
    chunks = [
        make_match("Relevant chunk.", distance=0.2),
        make_match("Less relevant chunk.", distance=0.8, page=2),
    ]
    retriever.vector_store.query.return_value = chunks

    results = retriever.retrieve(
        "minimum FD amount",
        top_k=2,
        max_distance=0.5,
    )

    assert len(results) == 1
    assert results[0].content == "Relevant chunk."


def test_retrieve_returns_empty_for_empty_collection(retriever):
    retriever.vector_store.count.return_value = 0

    results = retriever.retrieve("minimum FD amount")

    assert results == []
    retriever.embedding_service.embed_query.assert_not_called()


def test_retrieve_passes_category_filter(retriever):
    retriever.vector_store.query.return_value = [make_match("Filtered chunk.")]

    results = retriever.retrieve(
        "minimum FD amount",
        category="  fixed_deposits_wealth  ",
    )

    assert len(results) == 1
    retriever.vector_store.query.assert_called_once_with(
        query_embedding=[0.1, 0.2, 0.3],
        top_k=10,
        category="fixed_deposits_wealth",
    )


def test_retrieve_expands_candidates_after_deduplication(retriever):
    retriever.vector_store.count.return_value = 20

    first_batch = [
        make_match(
            "Q1: What is FD? (Case 1) Answer: Fixed Deposit."
        )
        for _ in range(10)
    ]
    expanded_batch = [
        *first_batch,
        make_match("Minimum FD amount is ₹1,000.", page=2),
    ]

    retriever.vector_store.query.side_effect = [
        first_batch,
        expanded_batch,
    ]

    results = retriever.retrieve("minimum FD amount", top_k=2)

    assert len(results) == 2
    assert retriever.vector_store.query.call_count == 2
    second_call = retriever.vector_store.query.call_args_list[1]
    assert second_call.kwargs["top_k"] == 20


def test_retrieve_does_not_expand_after_distance_limit(retriever):
    retriever.vector_store.count.return_value = 20

    first_batch = [
        make_match("Relevant chunk.", distance=0.2),
        make_match("Too distant chunk.", distance=0.8, page=2),
        *[
            make_match(f"Routine chunk {index}.", distance=0.9, page=index + 2)
            for index in range(8)
        ],
    ]
    retriever.vector_store.query.return_value = first_batch

    results = retriever.retrieve(
        "minimum FD amount",
        top_k=2,
        max_distance=0.5,
    )

    assert len(results) == 1
    assert retriever.vector_store.query.call_count == 1


def test_retrieve_stops_expanding_when_filter_has_fewer_matches(retriever):
    retriever.vector_store.count.return_value = 100

    retriever.vector_store.query.return_value = [
        make_match("Filtered chunk 1."),
        make_match("Filtered chunk 2.", page=2),
    ]

    results = retriever.retrieve(
        "minimum FD amount",
        top_k=5,
        category="fixed_deposits_wealth",
    )

    assert len(results) == 2
    assert retriever.vector_store.query.call_count == 1
