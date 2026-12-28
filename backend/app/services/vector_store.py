
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from pinecone import Pinecone, ServerlessSpec

from app.config import Settings, get_settings
from app.services.embeddings import (
    EmbeddedChunk,
    get_embedding_service,
)


@dataclass(frozen=True)
class VectorMatch:
    """Represent one vector search match returned by the index."""

    id: str
    content: str
    metadata: dict[str, Any]
    score: float
    distance: float


def _get_field(
    value: Any,
    field_name: str,
    default: Any = None,
) -> Any:
    """Read a field from a mapping or an SDK response object."""
    if isinstance(value, Mapping):
        return value.get(field_name, default)

    return getattr(value, field_name, default)


def _get_client_indexes(client: Any) -> Any | None:
    """Return the modern Pinecone indexes resource when available."""
    indexes = getattr(client, "indexes", None)

    if indexes is not None and hasattr(indexes, "describe"):
        return indexes

    return None


def _index_exists(client: Any, name: str) -> bool:
    """Check whether an index exists using modern or legacy client APIs."""
    indexes = _get_client_indexes(client)

    if indexes is not None and hasattr(indexes, "exists"):
        return bool(indexes.exists(name))

    return bool(client.has_index(name))


def _describe_index(client: Any, name: str) -> Any:
    """Describe an index using modern or legacy client APIs."""
    indexes = _get_client_indexes(client)

    if indexes is not None and hasattr(indexes, "describe"):
        return indexes.describe(name)

    return client.describe_index(name)


def _create_index(
    client: Any,
    name: str,
    dimension: int,
    metric: str,
    cloud: str,
    region: str,
) -> Any:
    """Create a managed dense index using modern or legacy client APIs."""
    indexes = _get_client_indexes(client)

    if indexes is not None and hasattr(indexes, "create"):
        return indexes.create(
            name=name,
            schema={
                "fields": {
                    # Pinecone reserves this field name for the native
                    # vectors API (upsert/query/fetch/list). Arbitrary
                    # field names create a documents-only schema index.
                    "_values": {
                        "type": "dense_vector",
                        "dimension": dimension,
                        "metric": metric,
                    }
                }
            },
            deployment={
                "deployment_type": "managed",
                "cloud": cloud,
                "region": region,
            },
            timeout=60,
        )

    return client.create_index(
        name=name,
        dimension=dimension,
        metric=metric,
        spec=ServerlessSpec(
            cloud=cloud,
            region=region,
        ),
    )


def _get_index_dimension_and_metric(
    description: Any,
) -> tuple[Any, Any]:
    """Read dimension and metric from a schema-aware or legacy response."""
    schema = _get_field(description, "schema")
    fields = (
        _get_field(schema, "fields")
        if schema is not None
        else None
    )

    if isinstance(fields, Mapping) and fields:
        dense_fields = []
        embedded_fields = []

        for field in fields.values():
            field_type = _get_field(field, "type")
            type_name = type(field).__name__
            field_dimension = _get_field(field, "dimension")
            field_metric = _get_field(field, "metric")

            if field_type == "dense_vector" or type_name == "DenseVectorField":
                dense_fields.append((field_dimension, field_metric))
                continue

            embed = _get_field(field, "embed")

            if embed is not None and type_name != "LegacyMetadataField":
                embedded_fields.append(
                    (
                        _get_field(embed, "dimension"),
                        _get_field(embed, "metric"),
                    )
                )
                continue

            if field_type == "semantic_text" or type_name == "SemanticTextField":
                embedded_fields.append((field_dimension, field_metric))

        if len(dense_fields) > 1:
            raise RuntimeError(
                "Pinecone index schema contains multiple dense vector "
                "fields; a single dense vector field is required."
            )

        if len(dense_fields) == 1:
            dimension, metric = dense_fields[0]
            return dimension, metric

        if len(embedded_fields) == 1:
            dimension, metric = embedded_fields[0]
            return dimension, metric

    return (
        _get_field(description, "dimension"),
        _get_field(description, "metric"),
    )


def _extract_namespace_count(stats: Any, namespace: str) -> int:
    """Read a namespace vector count from Pinecone index stats."""
    namespaces = _get_field(stats, "namespaces", {}) or {}
    namespace_key = namespace or "__default__"
    summary = namespaces.get(namespace_key)

    if summary is not None:
        return int(_get_field(summary, "vector_count", 0) or 0)

    if namespace:
        return 0

    return int(_get_field(stats, "total_vector_count", 0) or 0)


def get_vector_count() -> int:
    """Return the configured index vector count without loading embeddings."""
    settings = get_settings()
    index_name = settings.pinecone_index_name.strip()

    if not index_name:
        raise RuntimeError(
            "PINECONE_INDEX_NAME is not configured. "
            "Add it to the backend .env file."
        )

    api_key = (
        settings.pinecone_api_key.get_secret_value()
        if settings.pinecone_api_key is not None
        else ""
    ).strip()

    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not configured. "
            "Add it to the backend .env file."
        )

    client = Pinecone(api_key=api_key)

    if not _index_exists(client, index_name):
        return 0

    index = client.index(index_name)
    stats = index.describe_index_stats()
    return _extract_namespace_count(
        stats,
        settings.pinecone_namespace.strip(),
    )


class VectorStore:
    """Manage document embeddings using a Pinecone dense index."""

    def __init__(
        self,
        settings: Settings,
        embedding_dimension: int,
        embedding_metadata: Mapping[str, Any] | None = None,
        client: Any | None = None,
        index: Any | None = None,
    ) -> None:
        """Initialize the Pinecone index connection."""

        self.batch_size = settings.vector_store_batch_size

        if self.batch_size <= 0:
            raise ValueError(
                "Vector store batch size must be greater than zero."
            )

        if embedding_dimension <= 0:
            raise ValueError(
                "Embedding dimension must be greater than zero."
            )

        self.embedding_dimension = embedding_dimension
        self.embedding_metadata = dict(embedding_metadata or {})
        self.index_name = settings.pinecone_index_name.strip()

        if not self.index_name:
            raise RuntimeError(
                "PINECONE_INDEX_NAME is not configured. "
                "Add it to the backend .env file."
            )

        self.namespace = settings.pinecone_namespace.strip()
        self.cloud = settings.pinecone_cloud.strip()
        self.region = settings.pinecone_region.strip()

        if index is not None:
            self.client = client
            self.index = index
            return

        if not self.cloud or not self.region:
            raise RuntimeError(
                "PINECONE_CLOUD and PINECONE_REGION must be configured."
            )

        api_key = (
            settings.pinecone_api_key.get_secret_value()
            if settings.pinecone_api_key is not None
            else ""
        ).strip()

        if not api_key:
            raise RuntimeError(
                "PINECONE_API_KEY is not configured. "
                "Add it to the backend .env file."
            )

        self.client = client or Pinecone(api_key=api_key)
        self.index = self._get_or_create_index()

    def _get_or_create_index(self) -> Any:
        """Get the configured index, creating it when absent."""

        if not _index_exists(self.client, self.index_name):
            _create_index(
                client=self.client,
                name=self.index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                cloud=self.cloud,
                region=self.region,
            )

        description = _describe_index(self.client, self.index_name)
        deadline = time.monotonic() + 60

        while True:
            status = _get_field(description, "status")
            ready = _get_field(status, "ready", True)

            if ready or time.monotonic() >= deadline:
                break

            time.sleep(1)
            description = _describe_index(self.client, self.index_name)

        dimension, metric = _get_index_dimension_and_metric(description)

        if (
            dimension is not None
            and int(dimension) != self.embedding_dimension
        ):
            raise RuntimeError(
                f"Pinecone index '{self.index_name}' has dimension "
                f"{dimension}, but the active embedding model produces "
                f"{self.embedding_dimension}-dimensional vectors. "
                "Use a compatible index or re-index with a matching index."
            )

        if metric is not None and str(metric).casefold() != "cosine":
            raise RuntimeError(
                f"Pinecone index '{self.index_name}' uses metric "
                f"'{metric}', but cosine similarity is required."
            )

        return self.client.index(self.index_name)

    @staticmethod
    def _get_source(metadata: dict) -> str:
        """Extract the source filename from document metadata."""
        source = metadata.get("source")

        if not source:
            raise ValueError(
                "Document metadata must contain a source filename."
            )

        source_name = Path(str(source)).name

        if not source_name:
            raise ValueError(
                "Document metadata must contain a source filename."
            )

        return source_name

    @staticmethod
    def _create_document_hash(
        chunks: Sequence[EmbeddedChunk],
        embedding_metadata: Mapping[str, Any] | None = None,
    ) -> str:
        """Generate a hash representing content and embedding configuration."""
        document_data = {
            "embedding": dict(embedding_metadata or {}),
            "chunks": [
                {
                    "content": chunk.document.page_content,
                    "metadata": chunk.document.metadata,
                }
                for chunk in chunks
            ],
        }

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
        """Generate a deterministic, source-prefixed ID for each chunk."""
        unique_content = f"{source}:{index}:{content}"
        digest = hashlib.sha256(
            unique_content.encode("utf-8")
        ).hexdigest()

        return f"{source}:{index}:{digest}"

    @staticmethod
    def _id_source(vector_id: str) -> str:
        """Extract the source filename prefix from a stored vector ID."""
        return str(vector_id).split(":", 1)[0]

    @classmethod
    def _prepare_metadata(
        cls,
        document_metadata: dict,
        source: str,
        document_hash: str,
        chunk_index: int,
        content: str | None = None,
        embedding_metadata: Mapping[str, Any] | None = None,
    ) -> dict:
        """Convert document metadata into Pinecone-compatible values."""
        metadata = {}

        for key, value in document_metadata.items():
            if value is None:
                continue

            if isinstance(value, Path):
                value = str(value)

            if isinstance(value, bool):
                metadata[key] = value
            elif isinstance(value, int):
                metadata[key] = value
            elif isinstance(value, float):
                if not math.isfinite(value):
                    raise ValueError(
                        f"Non-finite metadata value found for '{key}'."
                    )

                metadata[key] = value
            elif isinstance(value, str):
                metadata[key] = value
            elif isinstance(value, list) and all(
                isinstance(item, str) for item in value
            ):
                metadata[key] = value

        metadata.update(
            {
                "source": source,
                "document_hash": document_hash,
                "chunk_index": chunk_index,
            }
        )

        if content is not None:
            metadata["content"] = content

        if embedding_metadata:
            model_name = embedding_metadata.get("model_name")
            model_revision = embedding_metadata.get("model_revision")
            dimension = embedding_metadata.get("embedding_dimension")

            if model_name is not None:
                metadata["embedding_model"] = str(model_name)

            if model_revision is not None:
                metadata["embedding_model_revision"] = str(model_revision)

            if dimension is not None:
                metadata["embedding_dimension"] = int(dimension)

        return metadata

    def _list_ids(self, prefix: str | None = None) -> list[str]:
        """List stored vector IDs, optionally restricted to a prefix."""
        kwargs: dict[str, Any] = {"namespace": self.namespace}

        if prefix is not None:
            kwargs["prefix"] = prefix

        ids: list[str] = []

        for page in self.index.list(**kwargs):
            for item in _get_field(page, "vectors", []) or []:
                vector_id = _get_field(item, "id")

                if vector_id is not None:
                    ids.append(str(vector_id))

        return ids

    def _fetch_records(
        self,
        ids: Sequence[str],
    ) -> dict[str, dict[str, Any]]:
        """Fetch stored vectors and metadata for the supplied IDs."""
        records: dict[str, dict[str, Any]] = {}

        for start in range(0, len(ids), self.batch_size):
            batch = list(ids[start:start + self.batch_size])
            response = self.index.fetch(
                ids=batch,
                namespace=self.namespace,
            )
            vectors = _get_field(response, "vectors", {}) or {}

            if isinstance(vectors, Mapping):
                items = vectors.items()
            else:
                items = (
                    (_get_field(vector, "id"), vector)
                    for vector in vectors
                )

            for vector_id, vector in items:
                if vector_id is None:
                    continue

                records[str(vector_id)] = {
                    "id": str(vector_id),
                    "metadata": dict(
                        _get_field(vector, "metadata", {}) or {}
                    ),
                    "values": list(
                        _get_field(vector, "values", []) or []
                    ),
                }

        return records

    def _delete_ids(self, ids: Sequence[str]) -> None:
        """Delete stored vectors in bounded batches."""
        for start in range(0, len(ids), self.batch_size):
            batch = list(ids[start:start + self.batch_size])

            if batch:
                self.index.delete(
                    ids=batch,
                    namespace=self.namespace,
                )

    def _index_source(
        self,
        source: str,
        chunks: Sequence[EmbeddedChunk],
    ) -> bool:
        """
        Index or update chunks belonging to one source document.

        Returns False when the document is already indexed
        with identical content and embedding configuration.
        """
        document_hash = self._create_document_hash(
            chunks,
            self.embedding_metadata,
        )

        existing_ids = self._list_ids(prefix=f"{source}:")
        existing_records = (
            self._fetch_records(existing_ids)
            if existing_ids
            else {}
        )

        # Skip unchanged documents.
        if (
            existing_ids
            and len(existing_ids) == len(chunks)
            and all(
                existing_records.get(vector_id, {})
                .get("metadata", {})
                .get("document_hash") == document_hash
                for vector_id in existing_ids
            )
        ):
            return False

        records = []
        new_ids = []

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
                content=content,
                embedding_metadata=self.embedding_metadata,
            )

            records.append(
                {
                    "id": chunk_id,
                    "values": [float(value) for value in embedding],
                    "metadata": metadata,
                }
            )
            new_ids.append(chunk_id)

        # Insert or update records in batches.
        for start in range(0, len(records), self.batch_size):
            self.index.upsert(
                vectors=records[start:start + self.batch_size],
                namespace=self.namespace,
            )

        # Delete obsolete chunks after successful insertion.
        obsolete_ids = sorted(
            set(existing_ids) - set(new_ids)
        )

        if obsolete_ids:
            self._delete_ids(obsolete_ids)

        return True

    def index_documents(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> dict[str, int]:
        """Index embedded chunks grouped by source document."""
        if not embedded_chunks:
            stale_ids = self._list_ids()

            if stale_ids:
                self._delete_ids(stale_ids)

            return {
                "indexed_documents": 0,
                "skipped_documents": 0,
                "total_documents": 0,
                "total_chunks": self.count(),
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

        # Remove records from sources no longer present in the corpus.
        current_sources = set(grouped_chunks)

        stale_ids = [
            vector_id
            for vector_id in self._list_ids()
            if self._id_source(vector_id) not in current_sources
        ]

        if stale_ids:
            self._delete_ids(stale_ids)

        return {
            "indexed_documents": indexed_documents,
            "skipped_documents": skipped_documents,
            "total_documents": len(grouped_chunks),
            "total_chunks": self.count(),
        }

    def count(self) -> int:
        """Return the total number of stored chunks."""
        stats = self.index.describe_index_stats()
        return _extract_namespace_count(stats, self.namespace)

    def get_collection_count(self) -> int:
        """Return the total number of stored chunks."""
        return self.count()

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        category: str | None = None,
    ) -> list[VectorMatch]:
        """Search the index for the nearest stored chunks."""
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise ValueError("top_k must be an integer greater than zero.")

        if len(query_embedding) != self.embedding_dimension:
            raise ValueError(
                "Invalid query embedding dimension. Expected "
                f"{self.embedding_dimension}, got "
                f"{len(query_embedding)}."
            )

        if not all(math.isfinite(float(value)) for value in query_embedding):
            raise ValueError(
                "Query embedding must contain only finite values."
            )

        kwargs: dict[str, Any] = {
            "vector": [float(value) for value in query_embedding],
            "top_k": top_k,
            "include_metadata": True,
            "include_values": False,
            "namespace": self.namespace,
        }

        if category is not None:
            kwargs["filter"] = {"category": {"$eq": category}}

        response = self.index.query(**kwargs)
        matches = _get_field(response, "matches", []) or []

        results: list[VectorMatch] = []

        for match in matches:
            metadata = dict(
                _get_field(match, "metadata", {}) or {}
            )
            content = metadata.pop("content", None)

            if not content:
                continue

            score = float(_get_field(match, "score", 0.0) or 0.0)
            distance = max(0.0, min(2.0, 1.0 - score))

            results.append(
                VectorMatch(
                    id=str(_get_field(match, "id", "")),
                    content=str(content),
                    metadata=metadata,
                    score=score,
                    distance=distance,
                )
            )

        return results

    def get_sample_record(self) -> dict:
        """Retrieve a sample record for storage verification."""
        ids = self._list_ids()

        if not ids:
            raise RuntimeError(
                "Pinecone index is empty."
            )

        sample_id = ids[0]
        records = self._fetch_records([sample_id])
        record = records.get(sample_id, {})
        metadata = dict(record.get("metadata", {}))
        content = metadata.pop("content", "")

        return {
            "ids": [sample_id],
            "documents": [content],
            "metadatas": [metadata],
            "embeddings": [record.get("values", [])],
        }

    def get_records_by_source(self, source: str) -> dict:
        """Retrieve stored chunks belonging to a source document."""
        source_name = Path(source).name
        ids = self._list_ids(prefix=f"{source_name}:")
        records = self._fetch_records(ids)
        ordered_ids = sorted(
            (
                vector_id
                for vector_id in ids
                if vector_id in records
            ),
            key=lambda vector_id: (
                int(
                    records[vector_id].get("metadata", {}).get(
                        "chunk_index", 0
                    )
                    or 0
                ),
                vector_id,
            ),
        )
        documents = []
        metadatas = []
        embeddings = []

        for vector_id in ordered_ids:
            metadata = dict(
                records[vector_id].get("metadata", {})
            )
            content = metadata.pop("content", "")
            documents.append(content)
            metadatas.append(metadata)
            embeddings.append(records[vector_id].get("values", []))

        return {
            "ids": ordered_ids,
            "documents": documents,
            "metadatas": metadatas,
            "embeddings": embeddings,
        }


@lru_cache(maxsize=1)
def get_vector_store() -> VectorStore:
    """Return a shared vector store instance."""
    embedding_service = get_embedding_service()

    return VectorStore(
        settings=get_settings(),
        embedding_dimension=embedding_service.embedding_dimension,
        embedding_metadata=embedding_service.model_metadata,
    )
