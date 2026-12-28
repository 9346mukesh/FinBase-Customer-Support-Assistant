import math
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.services.embeddings import EmbeddedChunk
from app.services.vector_store import VectorStore


class FakeIndex:
    def __init__(self, dimension, metric="cosine"):
        self.dimension = dimension
        self.metric = metric
        self.records = {}
        self.upsert_batches = []
        self.deleted_batches = []

    def upsert(self, vectors, namespace=""):
        self.upsert_batches.append((list(vectors), namespace))

        for vector in vectors:
            self.records[vector["id"]] = {
                "values": list(vector["values"]),
                "metadata": dict(vector["metadata"]),
            }

    def delete(self, ids=None, namespace="", **kwargs):
        batch = list(ids or [])
        self.deleted_batches.append((batch, namespace))

        for vector_id in batch:
            self.records.pop(vector_id, None)

    def list(self, prefix=None, namespace="", **kwargs):
        ids = sorted(self.records)

        if prefix is not None:
            ids = [vector_id for vector_id in ids if vector_id.startswith(prefix)]

        if ids:
            yield SimpleNamespace(
                vectors=[SimpleNamespace(id=vector_id) for vector_id in ids]
            )

    def fetch(self, ids, namespace="", **kwargs):
        return SimpleNamespace(
            vectors={
                vector_id: SimpleNamespace(
                    id=vector_id,
                    values=self.records[vector_id]["values"],
                    metadata=self.records[vector_id]["metadata"],
                )
                for vector_id in ids
                if vector_id in self.records
            }
        )

    def describe_index_stats(self):
        return SimpleNamespace(
            total_vector_count=len(self.records),
            namespaces={
                "__default__": SimpleNamespace(vector_count=len(self.records))
            },
        )

    def query(
        self,
        vector,
        top_k,
        include_metadata=True,
        include_values=False,
        namespace="",
        filter=None,
    ):
        query_norm = math.sqrt(sum(value * value for value in vector))
        matches = []

        for vector_id, record in self.records.items():
            metadata = record["metadata"]

            if filter and metadata.get("category") != filter["category"]["$eq"]:
                continue

            values = record["values"]
            norm = math.sqrt(sum(value * value for value in values))
            score = sum(a * b for a, b in zip(vector, values))
            score = score / (query_norm * norm) if query_norm and norm else 0.0
            matches.append(
                SimpleNamespace(
                    id=vector_id,
                    score=score,
                    metadata=dict(metadata),
                )
            )

        matches.sort(key=lambda match: match.score, reverse=True)

        return SimpleNamespace(matches=matches[:top_k])


class FakeClient:
    def __init__(self, indexes=None):
        self.indexes = {} if indexes is None else indexes
        self.created = []

    def has_index(self, name):
        return name in self.indexes

    def create_index(self, name, dimension, metric="cosine", spec=None):
        self.created.append(
            {
                "name": name,
                "dimension": dimension,
                "metric": metric,
                "spec": spec,
            }
        )
        self.indexes[name] = FakeIndex(dimension=dimension, metric=metric)
        return SimpleNamespace(name=name)

    def describe_index(self, name):
        index = self.indexes[name]
        return SimpleNamespace(
            dimension=index.dimension,
            metric=index.metric,
            status=SimpleNamespace(ready=True),
        )

    def index(self, name):
        return self.indexes[name]


def make_settings(**overrides):
    values = {
        "vector_store_batch_size": 2,
        "pinecone_index_name": "test-index",
        "pinecone_namespace": "",
        "pinecone_cloud": "aws",
        "pinecone_region": "us-east-1",
        "pinecone_api_key": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def make_embedded_chunk(
    content,
    source="sample_1.pdf",
    embedding=None,
    metadata=None,
):
    base_metadata = {
        "source": source,
        "page": 1,
        "category": "fixed_deposits_wealth",
        "content_type": "text",
    }
    if metadata:
        base_metadata.update(metadata)

    return EmbeddedChunk(
        document=Document(page_content=content, metadata=base_metadata),
        embedding=embedding or [1.0, 0.0, 0.0],
    )


def make_store(client=None, index=None, **settings_overrides):
    client = client or FakeClient({"test-index": FakeIndex(dimension=3)})
    return VectorStore(
        settings=make_settings(**settings_overrides),
        embedding_dimension=3,
        embedding_metadata={
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "model_revision": "main",
            "embedding_dimension": 3,
        },
        client=client,
        index=index,
    )


def test_creates_missing_index_with_expected_schema():
    client = FakeClient()
    settings = make_settings(
        pinecone_api_key=SimpleNamespace(get_secret_value=lambda: "secret")
    )
    store = VectorStore(
        settings=settings,
        embedding_dimension=3,
        client=client,
    )

    assert store.index is client.indexes["test-index"]
    assert client.created[0]["name"] == "test-index"
    assert client.created[0]["dimension"] == 3
    assert client.created[0]["metric"] == "cosine"


def test_rejects_index_with_incompatible_dimension():
    client = FakeClient({"test-index": FakeIndex(dimension=8)})
    settings = make_settings(
        pinecone_api_key=SimpleNamespace(get_secret_value=lambda: "secret")
    )

    with pytest.raises(RuntimeError, match="dimension 8"):
        VectorStore(
            settings=settings,
            embedding_dimension=3,
            client=client,
        )


def test_index_documents_upserts_batches_with_content_metadata():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    chunks = [
        make_embedded_chunk("Chunk one.", embedding=[1.0, 0.0, 0.0]),
        make_embedded_chunk("Chunk two.", embedding=[0.0, 1.0, 0.0]),
        make_embedded_chunk("Chunk three.", embedding=[0.0, 0.0, 1.0]),
    ]

    summary = store.index_documents(chunks)

    assert summary == {
        "indexed_documents": 1,
        "skipped_documents": 0,
        "total_documents": 1,
        "total_chunks": 3,
    }
    assert [len(batch) for batch, _ in index.upsert_batches] == [2, 1]

    record = next(iter(index.records.values()))
    assert record["metadata"]["content"]
    assert record["metadata"]["source"] == "sample_1.pdf"
    assert record["metadata"]["embedding_model"] == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert all(vector_id.startswith("sample_1.pdf:") for vector_id in index.records)


def test_index_documents_skips_unchanged_source():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    chunks = [make_embedded_chunk("Chunk one.")]

    first = store.index_documents(chunks)
    second = store.index_documents(chunks)

    assert first["indexed_documents"] == 1
    assert second["indexed_documents"] == 0
    assert second["skipped_documents"] == 1
    assert len(index.upsert_batches) == 1


def test_index_documents_deletes_obsolete_chunks():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    store.index_documents(
        [
            make_embedded_chunk("Chunk one."),
            make_embedded_chunk("Chunk two."),
        ]
    )
    old_ids = set(index.records)

    summary = store.index_documents([make_embedded_chunk("Chunk one.")])

    assert summary["total_chunks"] == 1
    assert len(index.records) == 1
    assert set(index.records) < old_ids
    assert len(index.deleted_batches) == 1


def test_index_documents_reindexes_when_embedding_metadata_changes():
    index = FakeIndex(dimension=3)
    settings = make_settings()
    chunks = [make_embedded_chunk("Chunk one.")]

    first_store = VectorStore(
        settings=settings,
        embedding_dimension=3,
        embedding_metadata={"model_name": "model-a", "model_revision": "1"},
        index=index,
    )
    second_store = VectorStore(
        settings=settings,
        embedding_dimension=3,
        embedding_metadata={"model_name": "model-a", "model_revision": "2"},
        index=index,
    )

    first_store.index_documents(chunks)
    summary = second_store.index_documents(chunks)

    assert summary["indexed_documents"] == 1
    assert summary["skipped_documents"] == 0
    assert all(
        record["metadata"]["embedding_model_revision"] == "2"
        for record in index.records.values()
    )


def test_index_documents_removes_stale_sources():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    store.index_documents(
        [
            make_embedded_chunk("Chunk one.", source="sample_1.pdf"),
            make_embedded_chunk("Chunk two.", source="sample_2.pdf"),
        ]
    )

    summary = store.index_documents(
        [make_embedded_chunk("Chunk one.", source="sample_1.pdf")]
    )

    assert summary["total_chunks"] == 1
    assert all(
        record["metadata"]["source"] == "sample_1.pdf"
        for record in index.records.values()
    )


def test_query_maps_cosine_similarity_to_distance_and_filters_category():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    store.index_documents(
        [
            make_embedded_chunk(
                "Fixed deposit chunk.",
                embedding=[1.0, 0.0, 0.0],
                metadata={"category": "fixed_deposits_wealth"},
            ),
            make_embedded_chunk(
                "Credit card chunk.",
                source="sample_3.pdf",
                embedding=[1.0, 0.0, 0.0],
                metadata={"category": "credit_cards"},
            ),
        ]
    )

    matches = store.query(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=5,
        category="fixed_deposits_wealth",
    )

    assert len(matches) == 1
    match = matches[0]
    assert match.content == "Fixed deposit chunk."
    assert match.metadata["source"] == "sample_1.pdf"
    assert "content" not in match.metadata
    assert match.score == pytest.approx(1.0)
    assert match.distance == pytest.approx(0.0)


def test_get_records_by_source_returns_documents_and_metadata():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)
    store.index_documents(
        [
            make_embedded_chunk("Chunk one.", source="sample_1.pdf"),
            make_embedded_chunk("Chunk two.", source="sample_2.pdf"),
        ]
    )

    records = store.get_records_by_source("sample_1.pdf")

    assert records["documents"] == ["Chunk one."]
    assert records["metadatas"][0]["source"] == "sample_1.pdf"
    assert len(records["embeddings"][0]) == 3


def test_rejects_invalid_embeddings_and_missing_metadata():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)

    with pytest.raises(ValueError, match="Invalid embedding dimension"):
        store.index_documents(
            [make_embedded_chunk("Chunk one.", embedding=[1.0, 0.0])]
        )

    with pytest.raises(ValueError, match="finite"):
        store.index_documents(
            [make_embedded_chunk("Chunk one.", embedding=[1.0, float("nan"), 0.0])]
        )

    with pytest.raises(ValueError, match="source filename"):
        chunk = make_embedded_chunk("Chunk one.")
        chunk.document.metadata.pop("source")
        store.index_documents([chunk])


def test_count_uses_configured_namespace_only():
    index = SimpleNamespace(
        describe_index_stats=lambda: SimpleNamespace(
            total_vector_count=10,
            namespaces={
                "__default__": SimpleNamespace(vector_count=4),
                "other": SimpleNamespace(vector_count=6),
            },
        )
    )
    store = make_store(index=index)

    assert store.count() == 4

    namespaced_store = make_store(
        index=index,
        pinecone_namespace="other",
    )

    assert namespaced_store.count() == 6


def test_injected_index_does_not_require_cloud_and_region():
    index = FakeIndex(dimension=3)
    store = make_store(
        index=index,
        pinecone_cloud="",
        pinecone_region="",
    )

    assert store.index is index


def test_query_rejects_invalid_top_k_and_non_finite_embeddings():
    index = FakeIndex(dimension=3)
    store = make_store(index=index)

    for top_k in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="top_k"):
            store.query(query_embedding=[1.0, 0.0, 0.0], top_k=top_k)

    with pytest.raises(ValueError, match="finite"):
        store.query(
            query_embedding=[1.0, float("nan"), 0.0],
            top_k=1,
        )
