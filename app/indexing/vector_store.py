from __future__ import annotations

import hashlib
from array import array
import importlib
import re
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from app.chunking.models import CodeChunk
from app.indexing.embeddings import cosine_similarity
from app.indexing.models import VectorRecord, VectorSearchHit, VectorStoreError


_NON_ALNUM_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def sanitize_collection_name(repository_id: str) -> str:
    """
    Convert any `repository_id` into a deterministic, collision-resistant
    ChromaDB collection name (3-63 chars, starts/ends alphanumeric, no `..`).
    """
    if not isinstance(repository_id, str) or not repository_id.strip():
        raise VectorStoreError("repository_id must be a non-empty string.")

    raw = repository_id.strip()
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    slug = _NON_ALNUM_RE.sub("-", raw.lower()).strip("-_")
    slug = re.sub(r"-+", "-", slug)
    if not slug:
        slug = "repo"

    prefix = "repolytix-"
    suffix = f"-{digest}"
    max_slug_len = 63 - len(prefix) - len(suffix)
    truncated = slug[:max_slug_len].strip("-_") or "repo"
    return f"{prefix}{truncated}{suffix}"


def flatten_chunk_metadata(
    repository_id: str,
    chunk: CodeChunk,
) -> dict[str, str | int | float | bool]:
    """
    Convert a `CodeChunk` into ChromaDB-compatible scalar metadata.

    Omits `None` values because ChromaDB metadata filters require concrete
    scalar types (`str`, `int`, `float`, `bool`).
    """
    metadata: dict[str, str | int | float | bool] = {
        "repository_id": repository_id,
        "chunk_id": chunk.chunk_id,
        "content_hash": chunk.content_hash,
        "file_path": chunk.file_path,
        "language": chunk.language,
        "kind": chunk.kind.value,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "start_byte": chunk.start_byte,
        "end_byte": chunk.end_byte,
        "part_index": chunk.part_index,
        "total_parts": chunk.total_parts,
        "is_partial": chunk.is_partial,
    }

    optional_strings = {
        "module_name": chunk.module_name,
        "symbol_name": chunk.symbol_name,
        "qualified_name": chunk.qualified_name,
        "symbol_kind": chunk.symbol_kind,
        "parent_symbol": chunk.parent_symbol,
        "parent_chunk_id": chunk.parent_chunk_id,
        "signature": chunk.signature,
        "duplicate_of": chunk.duplicate_of,
    }
    for key, value in optional_strings.items():
        if value is not None:
            metadata[key] = value

    if chunk.decorators:
        metadata["decorators"] = ",".join(chunk.decorators)
    if chunk.child_chunk_ids:
        metadata["child_chunk_ids"] = ",".join(chunk.child_chunk_ids)
    if chunk.internal_dependencies:
        metadata["internal_dependencies"] = ",".join(chunk.internal_dependencies)
    if chunk.external_dependencies:
        metadata["external_dependencies"] = ",".join(chunk.external_dependencies)

    return metadata


@runtime_checkable
class VectorStore(Protocol):
    """Repository-isolated vector storage contract."""

    def upsert(
        self,
        repository_id: str,
        records: Sequence[VectorRecord],
    ) -> None: ...

    def delete_ids(
        self,
        repository_id: str,
        chunk_ids: Sequence[str],
    ) -> None: ...

    def delete_repository(self, repository_id: str) -> None: ...

    def count(self, repository_id: str) -> int: ...

    def list_ids(self, repository_id: str) -> tuple[str, ...]: ...

    def query(
        self,
        repository_id: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Mapping[str, str | int | float | bool] | None = None,
    ) -> tuple[VectorSearchHit, ...]: ...


class InMemoryVectorStore:
    """
    Zero-dependency, deterministic in-memory `VectorStore` using exact cosine
    similarity with strict per-repository isolation.
    """

    def __init__(self) -> None:
        self._collections: dict[str, dict[str, VectorRecord]] = {}

    def _get_collection(self, repository_id: str) -> dict[str, VectorRecord]:
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise VectorStoreError("repository_id must be a non-empty string.")
        return self._collections.setdefault(repository_id, {})

    def upsert(
        self,
        repository_id: str,
        records: Sequence[VectorRecord],
    ) -> None:
        if not records:
            return
        collection = self._get_collection(repository_id)
        for rec in records:
            collection[rec.chunk_id] = VectorRecord(
                chunk_id=rec.chunk_id,
                vector=array("d", rec.vector),
                document=rec.document,
                metadata=dict(rec.metadata),
            )

    def delete_ids(
        self,
        repository_id: str,
        chunk_ids: Sequence[str],
    ) -> None:
        if not chunk_ids:
            return
        collection = self._collections.get(repository_id)
        if not collection:
            return
        for chunk_id in chunk_ids:
            collection.pop(chunk_id, None)

    def delete_repository(self, repository_id: str) -> None:
        self._collections.pop(repository_id, None)

    def count(self, repository_id: str) -> int:
        collection = self._collections.get(repository_id)
        return len(collection) if collection else 0

    def list_ids(self, repository_id: str) -> tuple[str, ...]:
        collection = self._collections.get(repository_id)
        if not collection:
            return ()
        return tuple(sorted(collection.keys()))

    def query(
        self,
        repository_id: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Mapping[str, str | int | float | bool] | None = None,
    ) -> tuple[VectorSearchHit, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        collection = self._collections.get(repository_id)
        if not collection:
            return ()

        scored: list[VectorSearchHit] = []
        for rec in collection.values():
            if filters and not self._matches_filters(rec.metadata, filters):
                continue
            score = cosine_similarity(query_vector, rec.vector)
            scored.append(
                VectorSearchHit(
                    chunk_id=rec.chunk_id,
                    score=score,
                    document=rec.document,
                    metadata=dict(rec.metadata),
                )
            )

        scored.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return tuple(scored[:top_k])

    @staticmethod
    def _matches_filters(
        metadata: Mapping[str, str | int | float | bool | None],
        filters: Mapping[str, str | int | float | bool],
    ) -> bool:
        return all(metadata.get(key) == expected for key, expected in filters.items())


class ChromaVectorStore:
    """
    Lazy-loaded ChromaDB adapter with strict per-repository collection isolation.

    Each `repository_id` maps to a dedicated sanitized collection using cosine
    distance space. Requires `chromadb` only when actually instantiated with no
    pre-built client.
    """

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        client: Any = None,
    ) -> None:
        self._persist_directory = (
            Path(persist_directory).expanduser().resolve()
            if persist_directory is not None
            else None
        )
        self._client: Any = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        try:
            chromadb = importlib.import_module("chromadb")
        except ImportError as exc:
            raise VectorStoreError(
                "chromadb is not installed. Install it with: pip install chromadb"
            ) from exc

        try:
            if self._persist_directory is not None:
                self._persist_directory.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(self._persist_directory)
                )
            else:
                self._client = chromadb.EphemeralClient()
        except Exception as exc:
            raise VectorStoreError(f"Failed to initialize ChromaDB client: {exc}") from exc

        return self._client

    def _get_or_create_collection(self, repository_id: str) -> Any:
        client = self._get_client()
        collection_name = sanitize_collection_name(repository_id)
        try:
            return client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to open ChromaDB collection '{collection_name}': {exc}"
            ) from exc

    def _get_existing_collection(self, repository_id: str) -> Any:
        client = self._get_client()
        collection_name = sanitize_collection_name(repository_id)
        try:
            return client.get_collection(name=collection_name)
        except Exception:
            return None

    def upsert(
        self,
        repository_id: str,
        records: Sequence[VectorRecord],
    ) -> None:
        if not records:
            return

        collection = self._get_or_create_collection(repository_id)
        ids = [rec.chunk_id for rec in records]
        embeddings = [list(rec.vector) for rec in records]
        documents = [rec.document for rec in records]
        metadatas = [
            {k: v for k, v in rec.metadata.items() if v is not None}
            for rec in records
        ]

        try:
            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to upsert {len(records)} vectors for '{repository_id}': {exc}"
            ) from exc

    def delete_ids(
        self,
        repository_id: str,
        chunk_ids: Sequence[str],
    ) -> None:
        if not chunk_ids:
            return
        collection = self._get_existing_collection(repository_id)
        if collection is None:
            return
        try:
            collection.delete(ids=list(chunk_ids))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete {len(chunk_ids)} vectors for '{repository_id}': {exc}"
            ) from exc

    def delete_repository(self, repository_id: str) -> None:
        client = self._get_client()
        collection_name = sanitize_collection_name(repository_id)
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            # Deleting a nonexistent repository collection is idempotent.
            return

    def count(self, repository_id: str) -> int:
        collection = self._get_existing_collection(repository_id)
        if collection is None:
            return 0
        try:
            return int(collection.count())
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count vectors for '{repository_id}': {exc}"
            ) from exc

    def list_ids(self, repository_id: str) -> tuple[str, ...]:
        collection = self._get_existing_collection(repository_id)
        if collection is None:
            return ()
        try:
            payload = collection.get(include=[])
            ids = payload.get("ids", []) if isinstance(payload, dict) else []
            return tuple(sorted(str(cid) for cid in ids))
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to list vector IDs for '{repository_id}': {exc}"
            ) from exc

    def query(
        self,
        repository_id: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        filters: Mapping[str, str | int | float | bool] | None = None,
    ) -> tuple[VectorSearchHit, ...]:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        collection = self._get_existing_collection(repository_id)
        if collection is None:
            return ()

        where = self._build_where_clause(filters)
        kwargs: dict[str, object] = {
            "query_embeddings": [list(float(v) for v in query_vector)],
            "n_results": top_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where is not None:
            kwargs["where"] = where

        try:
            raw = collection.query(**kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to query vectors for '{repository_id}': {exc}"
            ) from exc

        ids = (raw.get("ids") or [[]])[0]
        docs = (raw.get("documents") or [[]])[0]
        metas = (raw.get("metadatas") or [[]])[0]
        dists = (raw.get("distances") or [[]])[0]

        hits: list[VectorSearchHit] = []
        for cid, doc, meta, dist in zip(ids, docs, metas, dists):
            score = 1.0 - float(dist)
            hits.append(
                VectorSearchHit(
                    chunk_id=str(cid),
                    score=score,
                    document=doc or "",
                    metadata=dict(meta or {}),
                )
            )

        hits.sort(key=lambda hit: (-hit.score, hit.chunk_id))
        return tuple(hits)

    @staticmethod
    def _build_where_clause(
        filters: Mapping[str, str | int | float | bool] | None,
    ) -> dict[str, object] | None:
        if not filters:
            return None
        items = list(filters.items())
        if len(items) == 1:
            k, v = items[0]
            return {k: v}
        return {"$and": [{k: v} for k, v in sorted(items)]}

