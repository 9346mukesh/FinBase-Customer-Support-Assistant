
import math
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
    """Retrieve relevant, non-duplicate document chunks from Pinecone."""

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

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be an integer greater than zero.")

        if max_distance is not None:
            if (
                isinstance(max_distance, bool)
                or not isinstance(max_distance, (int, float))
                or not math.isfinite(max_distance)
                or not 0 <= max_distance <= 2
            ):
                raise ValueError(
                    "Cosine distance threshold must be between 0 and 2."
                )

        if category is not None:
            if not isinstance(category, str) or not category.strip():
                raise ValueError("Category must not be empty.")

        total_count = self.vector_store.count()

        if total_count == 0:
            return []

        query_embedding = self.embedding_service.embed_query(
            cleaned_query
        )

        cleaned_category = (
            category.strip() if category is not None else None
        )

        # Begin with five times the requested result count.
        candidate_k = min(top_k * 5, total_count)
        previous_match_ids: tuple[str, ...] | None = None
        retrieved_chunks: list[RetrievedChunk] = []

        while True:
            matches = self.vector_store.query(
                query_embedding=query_embedding,
                top_k=candidate_k,
                category=cleaned_category,
            )
            match_ids = tuple(match.id for match in matches)

            # Pinecone returns the nearest matches. Repeating the same
            # ids means a larger candidate window cannot add evidence.
            if (
                previous_match_ids is not None
                and match_ids == previous_match_ids
            ):
                return retrieved_chunks

            previous_match_ids = match_ids
            retrieved_chunks = []
            seen_keys: set[str] = set()
            reached_distance_limit = False

            for match in matches:
                distance = float(match.distance)

                if (
                    max_distance is not None
                    and distance > max_distance
                ):
                    reached_distance_limit = True
                    break

                if str(match.metadata.get("document_role", "")) in {
                    "title",
                    "toc",
                }:
                    continue

                deduplication_key = self._get_deduplication_key(
                    match.content
                )

                if deduplication_key in seen_keys:
                    continue

                seen_keys.add(deduplication_key)
                metadata = dict(match.metadata or {})
                source = metadata.get("source")

                if not source:
                    raise ValueError(
                        "Retrieved chunk metadata must contain "
                        "a source filename."
                    )

                retrieved_chunks.append(
                    RetrievedChunk(
                        content=match.content,
                        source=str(source),
                        page=metadata.get("page"),
                        category=metadata.get("category"),
                        chunk_index=metadata.get("chunk_index"),
                        distance=distance,
                        metadata=metadata,
                    )
                )

                if len(retrieved_chunks) >= top_k:
                    break

            # Return when enough unique chunks are available,
            # when no further matches exist, or when the distance
            # threshold rules out all remaining matches.
            if (
                len(retrieved_chunks) >= top_k
                or reached_distance_limit
                or len(matches) < candidate_k
                or candidate_k >= total_count
            ):
                return retrieved_chunks

            # Expand the candidate pool and retry.
            candidate_k = min(
                candidate_k * 2,
                total_count,
            )


def get_retriever() -> Retriever:
    """Return a retriever using the shared application services."""

    return Retriever(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
    )
