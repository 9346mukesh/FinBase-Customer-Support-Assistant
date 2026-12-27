from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.services import embeddings as embeddings_module
from app.services.embeddings import EmbeddedChunk, EmbeddingService


class FakeVector:
    """Minimal numpy-like vector wrapper used by the embedding service."""

    def __init__(self, values):
        self.values = list(values)

    def tolist(self):
        return list(self.values)


class FakeSentenceTransformer:
    """Offline stand-in for SentenceTransformer."""

    instances = []

    def __init__(self, model_name, revision):
        self.model_name = model_name
        self.revision = revision
        self.max_seq_length = 256
        self.dimension = 3
        self.document_vectors = None
        self.query_vector = None
        self.document_call = None
        self.query_call = None
        FakeSentenceTransformer.instances.append(self)

    def get_embedding_dimension(self):
        return self.dimension

    def encode_document(self, texts, **kwargs):
        self.document_call = {"texts": list(texts), **kwargs}
        if self.document_vectors is not None:
            return self.document_vectors
        return [FakeVector([0.1, 0.2, 0.3]) for _ in texts]

    def encode_query(self, query, **kwargs):
        self.query_call = {"query": query, **kwargs}
        if self.query_vector is not None:
            return self.query_vector
        return FakeVector([0.4, 0.5, 0.6])


@pytest.fixture
def settings():
    return SimpleNamespace(
        embedding_model_name="test-model",
        embedding_model_revision="test-revision",
        embedding_batch_size=16,
    )


@pytest.fixture
def embedding_service(monkeypatch, settings):
    FakeSentenceTransformer.instances.clear()
    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        FakeSentenceTransformer,
    )
    monkeypatch.setattr(
        embeddings_module,
        "version",
        lambda package_name: "test-version",
    )
    return EmbeddingService(settings=settings)


def test_initializes_model_and_exposes_metadata(embedding_service):
    assert embedding_service.model_name == "test-model"
    assert embedding_service.model_revision == "test-revision"
    assert embedding_service.batch_size == 16
    assert embedding_service.embedding_dimension == 3
    assert embedding_service.max_sequence_length == 256

    model = FakeSentenceTransformer.instances[0]
    assert model.model_name == "test-model"
    assert model.revision == "test-revision"
    assert embedding_service.model_metadata == {
        "model_name": "test-model",
        "model_revision": "test-revision",
        "library_version": "test-version",
        "embedding_dimension": 3,
        "max_sequence_length": 256,
    }


def test_initialization_fails_without_embedding_dimension(
    monkeypatch,
    settings,
):
    class MissingDimensionModel(FakeSentenceTransformer):
        def get_embedding_dimension(self):
            return None

    monkeypatch.setattr(
        embeddings_module,
        "SentenceTransformer",
        MissingDimensionModel,
    )
    monkeypatch.setattr(
        embeddings_module,
        "version",
        lambda package_name: "test-version",
    )

    with pytest.raises(RuntimeError, match="embedding dimension"):
        EmbeddingService(settings=settings)


def test_embed_documents_returns_chunks_and_uses_batch_settings(
    embedding_service,
):
    documents = [
        Document(
            page_content="Minimum FD amount is ₹1,000.",
            metadata={"source": "sample_1.pdf", "page": 2},
        ),
        Document(
            page_content="Fixed deposits earn interest.",
            metadata={"source": "sample_1.pdf", "page": 3},
        ),
    ]

    embedded = embedding_service.embed_documents(documents)

    assert len(embedded) == 2
    assert all(isinstance(item, EmbeddedChunk) for item in embedded)
    assert [item.document for item in embedded] == documents
    assert all(item.embedding == [0.1, 0.2, 0.3] for item in embedded)

    model = FakeSentenceTransformer.instances[0]
    assert model.document_call == {
        "texts": [document.page_content for document in documents],
        "batch_size": 16,
        "show_progress_bar": True,
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }


def test_embed_documents_returns_empty_without_calling_model(
    embedding_service,
):
    assert embedding_service.embed_documents([]) == []
    assert FakeSentenceTransformer.instances[0].document_call is None


def test_embed_documents_rejects_empty_chunk(embedding_service):
    documents = [
        Document(page_content="Valid content.", metadata={}),
        Document(page_content="   ", metadata={}),
    ]

    with pytest.raises(ValueError, match="must not be empty"):
        embedding_service.embed_documents(documents)


def test_embed_documents_rejects_count_mismatch(embedding_service):
    embedding_service.model.document_vectors = [FakeVector([0.1, 0.2, 0.3])]
    documents = [
        Document(page_content="First.", metadata={}),
        Document(page_content="Second.", metadata={}),
    ]

    with pytest.raises(RuntimeError, match="count does not match"):
        embedding_service.embed_documents(documents)


def test_embed_documents_rejects_wrong_dimension(embedding_service):
    embedding_service.model.document_vectors = [FakeVector([0.1, 0.2])]
    documents = [Document(page_content="Content.", metadata={})]

    with pytest.raises(RuntimeError, match="unexpected dimension"):
        embedding_service.embed_documents(documents)


def test_embed_query_returns_embedding_and_uses_normalization(
    embedding_service,
):
    embedding = embedding_service.embed_query("What is the FD minimum?")

    assert embedding == [0.4, 0.5, 0.6]
    assert FakeSentenceTransformer.instances[0].query_call == {
        "query": "What is the FD minimum?",
        "convert_to_numpy": True,
        "normalize_embeddings": True,
    }


def test_embed_query_rejects_empty_query(embedding_service):
    with pytest.raises(ValueError, match="must not be empty"):
        embedding_service.embed_query("   ")
    assert FakeSentenceTransformer.instances[0].query_call is None


def test_embed_query_rejects_wrong_dimension(embedding_service):
    embedding_service.model.query_vector = FakeVector([0.1])

    with pytest.raises(RuntimeError, match="unexpected dimension"):
        embedding_service.embed_query("What is the FD minimum?")
