
import hashlib
import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import chromadb

from app.config import Settings, get_settings
from app.services.embeddings import (
    EmbeddedChunk,
    get_embedding_service,
)


class VectorStore:
    """Manage persistent document embeddings using ChromaDB."""

    def __init__(
        self,
        settings: Settings,
        embedding_dimension: int,
    ) -> None:
        
        """Initialize the persistent ChromaDB collection."""
        self.batch_size = settings.vector_store_batch_size
        if self.batch_size <= 0:
            raise ValueError(
        "Vector store batch size must be greater than zero.")

        self.embedding_dimension = embedding_dimension

        self.persist_directory = settings.chroma_persist_directory
        self.persist_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )

        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )

    @staticmethod
    def _get_source(metadata: dict) -> str:
        """Extract the source filename from document metadata."""
        source = metadata.get("source")

        if not source:
            raise ValueError(
                "Document metadata must contain a source filename."
            )

        return Path(str(source)).name

    @staticmethod
    def _create_document_hash(
        chunks: Sequence[EmbeddedChunk],
    ) -> str:
        """Generate a hash representing the indexed document content."""
        document_data = [
            {
                "content": chunk.document.page_content,
                "metadata": chunk.document.metadata,
            }
            for chunk in chunks
        ]

        serialized = json.dumps(
            document_data,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _create_chunk_id(
        source: str,
        index: int,
        content: str,
    ) -> str:
        """Generate a deterministic ID for each document chunk."""
        unique_content = f"{source}:{index}:{content}"

        return hashlib.sha256(
            unique_content.encode("utf-8")
        ).hexdigest()

    @staticmethod
    def _prepare_metadata(
        document_metadata: dict,
        source: str,
        document_hash: str,
        chunk_index: int,
    ) -> dict:
        """Convert document metadata into ChromaDB-compatible values."""
        metadata = {}

        for key, value in document_metadata.items():
            if value is None:
                continue

            if isinstance(value, Path):
                value = str(value)

            if isinstance(value, (str, int, float, bool)):
                metadata[key] = value

        metadata.update(
            {
                "source": source,
                "document_hash": document_hash,
                "chunk_index": chunk_index,
            }
        )

        return metadata

    def _index_source(
        self,
        source: str,
        chunks: Sequence[EmbeddedChunk],
    ) -> bool:
        """
        Index or update chunks belonging to one source document.

        Returns False when the document is already indexed
        with identical content.
        """
        document_hash = self._create_document_hash(chunks)

        existing_records = self.collection.get(
            where={"source": source},
            include=["metadatas"],
        )

        existing_ids = existing_records["ids"]
        existing_metadata = existing_records["metadatas"] or []

        # Skip unchanged documents.
        if (
            existing_ids
            and len(existing_ids) == len(chunks)
            and all(
                metadata.get("document_hash") == document_hash
                for metadata in existing_metadata
            )
        ):
            return False

        new_ids = []
        new_documents = []
        new_embeddings = []
        new_metadatas = []

        # Validate and prepare all chunks before inserting.
        for index, chunk in enumerate(chunks):
            content = chunk.document.page_content

            if not content.strip():
                raise ValueError(
                    f"Empty document chunk found in {source}."
                )

            embedding = chunk.embedding

            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    f"Invalid embedding dimension for {source}, "
                    f"chunk {index}. Expected "
                    f"{self.embedding_dimension}, got {len(embedding)}."
                )

            if not all(math.isfinite(value) for value in embedding):
                raise ValueError(
                    f"Non-finite embedding value found in {source}."
                )

            chunk_id = self._create_chunk_id(
                source=source,
                index=index,
                content=content,
            )

            metadata = self._prepare_metadata(
                document_metadata=chunk.document.metadata,
                source=source,
                document_hash=document_hash,
                chunk_index=index,
            )

            new_ids.append(chunk_id)
            new_documents.append(content)
            new_embeddings.append(embedding)
            new_metadatas.append(metadata)

        # Insert or update records in batches.
        for start in range(0, len(new_ids), self.batch_size):
            end = start + self.batch_size

            self.collection.upsert(
                ids=new_ids[start:end],
                documents=new_documents[start:end],
                embeddings=new_embeddings[start:end],
                metadatas=new_metadatas[start:end],
            )

        # Delete obsolete chunks after successful insertion.
        obsolete_ids = list(
            set(existing_ids) - set(new_ids)
        )

        if obsolete_ids:
            self.collection.delete(ids=obsolete_ids)

        return True

    def index_documents(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> dict[str, int]:
        """Index embedded chunks grouped by source document."""
        if not embedded_chunks:
            return {
                "indexed_documents": 0,
                "skipped_documents": 0,
                "total_documents": 0,
                "total_chunks": self.collection.count(),
            }

        grouped_chunks = defaultdict(list)

        for chunk in embedded_chunks:
            source = self._get_source(
                chunk.document.metadata
            )

            grouped_chunks[source].append(chunk)

        indexed_documents = 0
        skipped_documents = 0

        for source, chunks in grouped_chunks.items():
            was_indexed = self._index_source(
                source=source,
                chunks=chunks,
            )

            if was_indexed:
                indexed_documents += 1
            else:
                skipped_documents += 1

        return {
            "indexed_documents": indexed_documents,
            "skipped_documents": skipped_documents,
            "total_documents": len(grouped_chunks),
            "total_chunks": self.collection.count(),
        }

    def get_collection_count(self) -> int:
        """Return the total number of stored chunks."""
        return self.collection.count()

    def get_sample_record(self) -> dict:
        """Retrieve a sample record for storage verification."""
        records = self.collection.peek(limit=1)

        if not records["ids"]:
            raise RuntimeError(
                "ChromaDB collection is empty."
            )

        return records

    def get_records_by_source(self, source: str) -> dict:
        """Retrieve stored chunks belonging to a source document."""
        return self.collection.get(
            where={"source": Path(source).name},
            include=[
                "documents",
                "metadatas",
                "embeddings",
            ],
        )


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return a shared persistent vector store instance."""
    embedding_service = get_embedding_service()

    return VectorStore(
        settings=get_settings(),
        embedding_dimension=embedding_service.embedding_dimension,
    )
