
import re
from dataclasses import dataclass
from typing import Any

from app.services.embeddings import (
    EmbeddingService,
    get_embedding_service,
)
from app.services.vector_store import (
    VectorStore,
    get_vector_store,
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Represent a retrieved document chunk and its source metadata."""

    content: str
    source: str
    page: int | None
    category: str | None
    chunk_index: int | None
    distance: float
    metadata: dict[str, Any]


class Retriever:
    """Retrieve relevant, non-duplicate document chunks from ChromaDB."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ) -> None:
        self.embedding_service = embedding_service
        self.vector_store = vector_store

    @staticmethod
    def _get_deduplication_key(content: str) -> str:
        """Generate a stable key for FAQ and non-FAQ chunks."""

        normalized_content = " ".join(content.split())

        # Match the actual FAQ identifier, not other parentheses
        # appearing inside the question (for example, "(OVD)").
        faq_match = re.search(
            r"^\s*Q\d+\s*:\s*(.*?)\s*"
            r"\([^)]*(?:case|inquiry|query)\s+\d+[^)]*\)\s*"
            r"(.*?)\s*\[Reference\b",
            normalized_content,
            flags=re.IGNORECASE,
        )

        if faq_match:
            question = faq_match.group(1).strip().casefold()
            answer = faq_match.group(2).strip().casefold()
            return f"faq:{question}|{answer}"

        # Conservative fallback for non-FAQ chunks.
        normalized_content = re.sub(
            r"\[Reference\b.*$",
            "",
            normalized_content,
            flags=re.IGNORECASE,
        )

        normalized_content = re.sub(
            r"\bQ\d+\s*:\s*",
            "",
            normalized_content,
            flags=re.IGNORECASE,
        )

        normalized_content = re.sub(
            r"\([^)]*\bcase\s+\d+[^)]*\)",
            "",
            normalized_content,
            flags=re.IGNORECASE,
        )

        return " ".join(normalized_content.split()).casefold()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        category: str | None = None,
        max_distance: float | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant, unique chunks ordered by cosine distance.

        Candidate retrieval expands progressively when deduplication
        produces fewer than the requested number of unique chunks.
        """

        cleaned_query = " ".join(query.split())

        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if max_distance is not None and not 0 <= max_distance <= 2:
            raise ValueError(
                "Cosine distance threshold must be between 0 and 2."
            )

        if category is not None and not category.strip():
            raise ValueError("Category must not be empty.")

        collection_count = self.vector_store.collection.count()

        if collection_count == 0:
            return []

        query_embedding = self.embedding_service.embed_query(
            cleaned_query
        )

        where = None

        if category is not None:
            where = {"category": category.strip()}

        # Begin with five times the requested result count.
        candidate_k = min(top_k * 5, collection_count)

        while True:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding],
                n_results=candidate_k,
                where=where,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

            retrieved_chunks: list[RetrievedChunk] = []
            seen_keys: set[str] = set()

            documents = results["documents"][0] or []
            metadatas = results["metadatas"][0] or []
            distances = results["distances"][0] or []

            for content, metadata, distance in zip(
                documents,
                metadatas,
                distances,
                strict=True,
            ):
                if (
                    max_distance is not None
                    and distance > max_distance
                ):
                    continue

                deduplication_key = self._get_deduplication_key(
                    content
                )

                if deduplication_key in seen_keys:
                    continue

                seen_keys.add(deduplication_key)

                retrieved_chunks.append(
                    RetrievedChunk(
                        content=content,
                        source=metadata["source"],
                        page=metadata.get("page"),
                        category=metadata.get("category"),
                        chunk_index=metadata.get("chunk_index"),
                        distance=float(distance),
                        metadata=metadata,
                    )
                )

                if len(retrieved_chunks) >= top_k:
                    break

            # Return when enough unique chunks are available,
            # or when the entire collection has been searched.
            if (
                len(retrieved_chunks) >= top_k
                or candidate_k >= collection_count
            ):
                return retrieved_chunks

            # Expand the candidate pool and retry.
            candidate_k = min(
                candidate_k * 2,
                collection_count,
            )


def get_retriever() -> Retriever:
    """Return a retriever using the shared application services."""

    return Retriever(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
    )
