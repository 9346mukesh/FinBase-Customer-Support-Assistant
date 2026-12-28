
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from typing import Any, Sequence

from langchain_core.documents import Document

from app.config import Settings, get_settings


SentenceTransformer: Any = None


def _get_sentence_transformer_class() -> Any:
    """Import sentence-transformers only when embeddings are needed."""
    global SentenceTransformer

    if SentenceTransformer is None:
        from sentence_transformers import SentenceTransformer as _SentenceTransformer

        SentenceTransformer = _SentenceTransformer

    return SentenceTransformer


@dataclass(frozen=True)
class EmbeddedChunk:
    """Associate a document chunk with its numerical embedding."""

    document: Document
    embedding: list[float]


class EmbeddingService:
    """Generate document and query embeddings using Sentence Transformers."""

    def __init__(self, settings: Settings) -> None:
        """Load the configured embedding model."""
        self.model_name = settings.embedding_model_name
        self.model_revision = settings.embedding_model_revision
        self.batch_size = settings.embedding_batch_size

        transformer_class = _get_sentence_transformer_class()
        self.model = transformer_class(
            self.model_name,
            revision=self.model_revision,
        )

        dimension = self.model.get_embedding_dimension()

        if dimension is None:
            raise RuntimeError(
                "Could not determine the embedding dimension."
            )

        self.embedding_dimension = dimension
        self.max_sequence_length = self.model.max_seq_length
        self.library_version = version("sentence-transformers")

    @property
    def model_metadata(self) -> dict[str, str | int]:
        """Return metadata describing the embedding configuration."""
        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "library_version": self.library_version,
            "embedding_dimension": self.embedding_dimension,
            "max_sequence_length": self.max_sequence_length,
        }

    def embed_documents(
        self,
        documents: Sequence[Document],
    ) -> list[EmbeddedChunk]:
        """Generate one embedding for each document chunk."""
        if not documents:
            return []

        texts = [document.page_content for document in documents]

        if any(not text.strip() for text in texts):
            raise ValueError("Document chunks must not be empty.")

        vectors = self.model.encode_document(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        if len(vectors) != len(documents):
            raise RuntimeError(
                "Embedding count does not match document count."
            )

        embedded_chunks = []

        for document, vector in zip(documents, vectors, strict=True):
            embedding = vector.tolist()

            if len(embedding) != self.embedding_dimension:
                raise RuntimeError(
                    "Generated embedding has an unexpected dimension."
                )

            embedded_chunks.append(
                EmbeddedChunk(
                    document=document,
                    embedding=embedding,
                )
            )

        return embedded_chunks

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a user query."""
        if not query.strip():
            raise ValueError("Query must not be empty.")

        vector = self.model.encode_query(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        embedding = vector.tolist()

        if len(embedding) != self.embedding_dimension:
            raise RuntimeError(
                "Query embedding has an unexpected dimension."
            )

        return embedding


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    """Return a shared embedding service instance."""
    return EmbeddingService(settings=get_settings())
