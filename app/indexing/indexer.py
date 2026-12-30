from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from app.analysis.models import DependencyAnalysisResult
from app.chunking.chunker import SemanticCodeChunker
from app.chunking.models import ChunkingResult, CodeChunk
from app.indexing.embeddings import EmbeddingService
from app.indexing.metadata_store import SQLiteMetadataStore
from app.indexing.models import (
    IndexDiff,
    IndexingError,
    IndexingResult,
    IndexingStatistics,
    RepositoryIndexMetadata,
    StoredChunkMetadata,
    VectorRecord,
    VectorSearchHit,
)
from app.indexing.vector_store import VectorStore, flatten_chunk_metadata


_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def derive_repository_id(repository_path: str | Path) -> str:
    """Derive a deterministic, unique repository identifier from its canonical path."""
    resolved = Path(repository_path).expanduser().resolve()
    normalized = str(resolved).replace("\\", "/").casefold()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    raw_name = resolved.name or "repo"
    slug = _SLUG_RE.sub("-", raw_name.lower()).strip("-_") or "repo"
    return f"{slug}-{digest}"


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RepositoryIndexer:
    """
    Coordinate chunk embedding, vector storage, SQLite metadata persistence,
    repository isolation, incremental updates, and deletions.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        metadata_store: SQLiteMetadataStore,
        chunker: SemanticCodeChunker | None = None,
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._metadata_store = metadata_store
        self._chunker = chunker or SemanticCodeChunker()

    # --------------------------------------------------------
    # Indexing Entry Points
    # --------------------------------------------------------

    def index_repository(
        self,
        repository_path: str | Path,
        repository_id: str | None = None,
        dependency_result: DependencyAnalysisResult | None = None,
        full_rebuild: bool = False,
    ) -> IndexingResult:
        """Chunk and incrementally index all Python files in a repository."""
        repo_root = Path(repository_path).expanduser().resolve()
        if not repo_root.is_dir():
            raise IndexingError(f"Repository path is not a directory: {repo_root}")

        repo_id = repository_id or derive_repository_id(repo_root)
        chunking_result = self._chunker.chunk_repository(
            repo_root,
            dependency_result=dependency_result,
        )
        return self.index_chunking_result(
            repository_id=repo_id,
            chunking_result=chunking_result,
            repository_root=repo_root,
            full_rebuild=full_rebuild,
        )

    def index_chunking_result(
        self,
        repository_id: str,
        chunking_result: ChunkingResult,
        repository_root: str | Path | None = None,
        full_rebuild: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> IndexingResult:
        """Incrementally index pre-computed chunks for an isolated repository."""
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise IndexingError("repository_id must be a non-empty string.")

        root_str = str(
            Path(repository_root).expanduser().resolve()
            if repository_root is not None
            else (chunking_result.repository_root or "")
        )
        return self.index_chunks(
            repository_id=repository_id.strip(),
            repository_root=root_str,
            chunks=chunking_result.chunks,
            full_rebuild=full_rebuild,
            progress=progress,
        )

    def index_chunks(
        self,
        repository_id: str,
        repository_root: str,
        chunks: Sequence[CodeChunk],
        full_rebuild: bool = False,
        progress: Callable[[str], None] | None = None,
    ) -> IndexingResult:
        """
        Compute an incremental diff against stored SQLite metadata, embed only
        added/updated chunks (or everything if the model changed / full rebuild),
        and keep vector and metadata stores consistent.
        """
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise IndexingError("repository_id must be a non-empty string.")
        repo_id = repository_id.strip()

        ordered_chunks = sorted(chunks, key=lambda c: c.chunk_id)
        incoming_by_id: dict[str, CodeChunk] = {}
        incoming_embed_hashes: dict[str, str] = {}

        for chunk in ordered_chunks:
            incoming_by_id[chunk.chunk_id] = chunk
            selected_text = self._embedding_service.select_text(chunk)
            incoming_embed_hashes[chunk.chunk_id] = _hash_text(selected_text)

        existing_repo = self._metadata_store.get_repository(repo_id)
        existing_chunks = self._metadata_store.get_chunks(repo_id)
        model_name = self._embedding_service.model_name

        model_changed = (
            existing_repo is not None
            and existing_repo.embedding_model != model_name
        )
        # SQLite can outlive an in-memory vector store after a server restart.
        rebuild = (
            full_rebuild
            or model_changed
            or self._vector_store.count(repo_id) != len(existing_chunks)
        )

        diff = self._compute_diff(
            incoming_by_id=incoming_by_id,
            incoming_embed_hashes=incoming_embed_hashes,
            existing_chunks=existing_chunks,
            model_name=model_name,
            model_changed=model_changed,
            full_rebuild=rebuild,
        )

        to_embed_ids = (*diff.added_chunk_ids, *diff.updated_chunk_ids)
        to_embed_chunks = [incoming_by_id[cid] for cid in to_embed_ids]

        embedding_dimension = (
            existing_repo.embedding_dimension
            if (existing_repo is not None and not rebuild)
            else 0
        )

        # If rebuilding (model changed or explicit full rebuild), clear stale
        # vector collection first so incompatible dimensions are never mixed.
        if rebuild:
            self._vector_store.delete_repository(repo_id)

        # Bound temporary embedding memory even for large monorepos.
        for start in range(0, len(to_embed_chunks), 128):
            vector_records: list[VectorRecord] = []
            batch = to_embed_chunks[start:start + 128]
            embedded = self._embedding_service.embed_chunks(batch)
            embedding_dimension = embedded[0].dimension

            for chunk, emb in zip(batch, embedded):
                vector_records.append(
                    VectorRecord(
                        chunk_id=chunk.chunk_id,
                        vector=emb.vector,
                        document=self._embedding_service.select_text(chunk),
                        metadata=flatten_chunk_metadata(repo_id, chunk),
                    )
                )

            self._vector_store.upsert(repo_id, vector_records)
            if progress:
                progress(f"Indexed {start + len(batch):,} of {len(to_embed_chunks):,} changed passages")

        if not rebuild and diff.deleted_chunk_ids:
            self._vector_store.delete_ids(repo_id, diff.deleted_chunk_ids)

        indexed_at = _utc_now_iso()

        # Persist repository parent row before child chunk rows (foreign key safe).
        repo_meta = RepositoryIndexMetadata(
            repository_id=repo_id,
            repository_root=repository_root,
            embedding_model=model_name,
            embedding_dimension=embedding_dimension,
            chunk_count=len(incoming_by_id),
            last_indexed_at=indexed_at,
        )
        self._metadata_store.upsert_repository(repo_meta)

        if diff.deleted_chunk_ids:
            self._metadata_store.delete_chunk_ids(repo_id, diff.deleted_chunk_ids)

        if to_embed_chunks:
            stored_rows = [
                self._to_stored_metadata(
                    repository_id=repo_id,
                    chunk=chunk,
                    embedding_text_hash=incoming_embed_hashes[chunk.chunk_id],
                    embedding_model=model_name,
                )
                for chunk in to_embed_chunks
            ]
            self._metadata_store.upsert_chunks(repo_id, stored_rows)

        statistics = IndexingStatistics(
            total_incoming_chunks=len(incoming_by_id),
            added_chunks=len(diff.added_chunk_ids),
            updated_chunks=len(diff.updated_chunk_ids),
            unchanged_chunks=len(diff.unchanged_chunk_ids),
            deleted_chunks=len(diff.deleted_chunk_ids),
            embedded_chunks=len(to_embed_chunks),
            total_indexed_chunks=len(incoming_by_id),
            model_changed=model_changed,
            full_rebuild=rebuild,
        )

        return IndexingResult(
            repository_id=repo_id,
            repository_root=repository_root,
            embedding_model=model_name,
            embedding_dimension=embedding_dimension,
            diff=diff,
            statistics=statistics,
            indexed_at=indexed_at,
        )

    # --------------------------------------------------------
    # Deletion & Query Operations
    # --------------------------------------------------------

    def delete_file(self, repository_id: str, file_path: str) -> int:
        """Delete all indexed chunks for a single file inside one repository."""
        chunk_ids = self._metadata_store.get_chunk_ids_for_file(
            repository_id, file_path
        )
        if not chunk_ids:
            return 0

        self._vector_store.delete_ids(repository_id, chunk_ids)
        self._metadata_store.delete_chunk_ids(repository_id, chunk_ids)

        existing_repo = self._metadata_store.get_repository(repository_id)
        if existing_repo is not None:
            new_count = self._metadata_store.count_chunks(repository_id)
            self._metadata_store.upsert_repository(
                RepositoryIndexMetadata(
                    repository_id=existing_repo.repository_id,
                    repository_root=existing_repo.repository_root,
                    embedding_model=existing_repo.embedding_model,
                    embedding_dimension=existing_repo.embedding_dimension,
                    chunk_count=new_count,
                    last_indexed_at=_utc_now_iso(),
                )
            )
        return len(chunk_ids)

    def delete_repository(self, repository_id: str) -> None:
        """Remove a repository's vectors and metadata completely."""
        self._vector_store.delete_repository(repository_id)
        self._metadata_store.delete_repository(repository_id)

    def get_repository_metadata(
        self,
        repository_id: str,
    ) -> RepositoryIndexMetadata | None:
        return self._metadata_store.get_repository(repository_id)

    def search(
        self,
        repository_id: str,
        query: str,
        top_k: int = 5,
        filters: Mapping[str, str | int | float | bool] | None = None,
    ) -> tuple[VectorSearchHit, ...]:
        """Run isolated semantic similarity search within a single repository."""
        query_vector = self._embedding_service.embed_query(query)
        return self._vector_store.query(
            repository_id=repository_id,
            query_vector=query_vector,
            top_k=top_k,
            filters=filters,
        )

    # --------------------------------------------------------
    # Internal Helpers
    # --------------------------------------------------------

    @staticmethod
    def _compute_diff(
        incoming_by_id: Mapping[str, CodeChunk],
        incoming_embed_hashes: Mapping[str, str],
        existing_chunks: Mapping[str, StoredChunkMetadata],
        model_name: str,
        model_changed: bool,
        full_rebuild: bool,
    ) -> IndexDiff:
        added: list[str] = []
        updated: list[str] = []
        unchanged: list[str] = []

        for chunk_id in sorted(incoming_by_id):
            chunk = incoming_by_id[chunk_id]
            prev = existing_chunks.get(chunk_id)

            if prev is None:
                added.append(chunk_id)
            elif (
                full_rebuild
                or prev.content_hash != chunk.content_hash
                or prev.embedding_text_hash != incoming_embed_hashes[chunk_id]
                or prev.embedding_model != model_name
            ):
                updated.append(chunk_id)
            else:
                unchanged.append(chunk_id)

        deleted = sorted(set(existing_chunks) - set(incoming_by_id))

        return IndexDiff(
            added_chunk_ids=tuple(added),
            updated_chunk_ids=tuple(updated),
            unchanged_chunk_ids=tuple(unchanged),
            deleted_chunk_ids=tuple(deleted),
            model_changed=model_changed,
        )

    @staticmethod
    def _to_stored_metadata(
        repository_id: str,
        chunk: CodeChunk,
        embedding_text_hash: str,
        embedding_model: str,
    ) -> StoredChunkMetadata:
        return StoredChunkMetadata(
            repository_id=repository_id,
            chunk_id=chunk.chunk_id,
            file_path=chunk.file_path,
            language=chunk.language,
            module_name=chunk.module_name,
            kind=chunk.kind.value,
            content_hash=chunk.content_hash,
            embedding_text_hash=embedding_text_hash,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            start_byte=chunk.start_byte,
            end_byte=chunk.end_byte,
            symbol_name=chunk.symbol_name,
            qualified_name=chunk.qualified_name,
            parent_symbol=chunk.parent_symbol,
            parent_chunk_id=chunk.parent_chunk_id,
            is_partial=chunk.is_partial,
            embedding_model=embedding_model,
            extra={
                "decorators": ",".join(chunk.decorators),
                "internal_dependencies": ",".join(chunk.internal_dependencies),
                "external_dependencies": ",".join(chunk.external_dependencies),
            },
        )

