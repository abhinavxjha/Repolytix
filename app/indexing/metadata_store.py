from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Sequence

from app.indexing.models import (
    MetadataStoreError,
    RepositoryIndexMetadata,
    StoredChunkMetadata,
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repository_indexes (
    repository_id TEXT PRIMARY KEY,
    repository_root TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    last_indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS indexed_chunks (
    repository_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    file_path TEXT NOT NULL,
    language TEXT NOT NULL,
    module_name TEXT,
    kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding_text_hash TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL,
    start_byte INTEGER NOT NULL,
    end_byte INTEGER NOT NULL,
    symbol_name TEXT,
    qualified_name TEXT,
    parent_symbol TEXT,
    parent_chunk_id TEXT,
    is_partial INTEGER NOT NULL,
    embedding_model TEXT NOT NULL,
    extra_json TEXT NOT NULL,
    PRIMARY KEY (repository_id, chunk_id),
    FOREIGN KEY (repository_id)
        REFERENCES repository_indexes (repository_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_indexed_chunks_repo_file
    ON indexed_chunks (repository_id, file_path);
"""


class SQLiteMetadataStore:
    """
    SQLite-backed metadata store tracking indexed repositories and per-chunk
    hashes for deterministic incremental indexing and strict repo isolation.
    """

    def __init__(self, database_path: str | Path = ":memory:") -> None:
        self._is_memory = str(database_path) == ":memory:"
        if self._is_memory:
            self._db_path = ":memory:"
        else:
            resolved = Path(database_path).expanduser().resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            self._db_path = str(resolved)

        self._lock = threading.RLock()
        try:
            self._connection = sqlite3.connect(
                self._db_path,
                check_same_thread=False,
            )
            self._connection.row_factory = sqlite3.Row
            self._connection.execute("PRAGMA foreign_keys = ON;")
            self._connection.executescript(_SCHEMA_SQL)
            self._connection.commit()
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to initialize SQLite metadata store: {exc}"
            ) from exc

    def __enter__(self) -> SQLiteMetadataStore:
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            try:
                self._connection.close()
            except sqlite3.Error:
                pass

    # --------------------------------------------------------
    # Repository Metadata
    # --------------------------------------------------------

    def get_repository(self, repository_id: str) -> RepositoryIndexMetadata | None:
        try:
            row = self._connection.execute(
                """
                SELECT repository_id, repository_root, embedding_model,
                       embedding_dimension, chunk_count, last_indexed_at
                FROM repository_indexes
                WHERE repository_id = ?
                """,
                (repository_id,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to fetch repository metadata for '{repository_id}': {exc}"
            ) from exc

        if row is None:
            return None

        return RepositoryIndexMetadata(
            repository_id=row["repository_id"],
            repository_root=row["repository_root"],
            embedding_model=row["embedding_model"],
            embedding_dimension=int(row["embedding_dimension"]),
            chunk_count=int(row["chunk_count"]),
            last_indexed_at=row["last_indexed_at"],
        )

    def list_repositories(self) -> tuple[RepositoryIndexMetadata, ...]:
        try:
            rows = self._connection.execute(
                """
                SELECT repository_id, repository_root, embedding_model,
                       embedding_dimension, chunk_count, last_indexed_at
                FROM repository_indexes
                ORDER BY repository_id ASC
                """
            ).fetchall()
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to list indexed repositories: {exc}"
            ) from exc

        return tuple(
            RepositoryIndexMetadata(
                repository_id=row["repository_id"],
                repository_root=row["repository_root"],
                embedding_model=row["embedding_model"],
                embedding_dimension=int(row["embedding_dimension"]),
                chunk_count=int(row["chunk_count"]),
                last_indexed_at=row["last_indexed_at"],
            )
            for row in rows
        )

    def upsert_repository(self, metadata: RepositoryIndexMetadata) -> None:
        try:
            with self._connection:
                self._connection.execute(
                    """
                    INSERT INTO repository_indexes (
                        repository_id, repository_root, embedding_model,
                        embedding_dimension, chunk_count, last_indexed_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(repository_id) DO UPDATE SET
                        repository_root = excluded.repository_root,
                        embedding_model = excluded.embedding_model,
                        embedding_dimension = excluded.embedding_dimension,
                        chunk_count = excluded.chunk_count,
                        last_indexed_at = excluded.last_indexed_at
                    """,
                    (
                        metadata.repository_id,
                        metadata.repository_root,
                        metadata.embedding_model,
                        metadata.embedding_dimension,
                        metadata.chunk_count,
                        metadata.last_indexed_at,
                    ),
                )
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to upsert repository metadata for "
                f"'{metadata.repository_id}': {exc}"
            ) from exc

    def delete_repository(self, repository_id: str) -> None:
        try:
            with self._connection:
                self._connection.execute(
                    "DELETE FROM indexed_chunks WHERE repository_id = ?",
                    (repository_id,),
                )
                self._connection.execute(
                    "DELETE FROM repository_indexes WHERE repository_id = ?",
                    (repository_id,),
                )
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to delete repository '{repository_id}': {exc}"
            ) from exc

    # --------------------------------------------------------
    # Chunk Metadata
    # --------------------------------------------------------

    def get_chunks(self, repository_id: str) -> dict[str, StoredChunkMetadata]:
        try:
            rows = self._connection.execute(
                """
                SELECT *
                FROM indexed_chunks
                WHERE repository_id = ?
                ORDER BY file_path ASC, start_byte ASC, chunk_id ASC
                """,
                (repository_id,),
            ).fetchall()
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to fetch chunks for '{repository_id}': {exc}"
            ) from exc

        return {row["chunk_id"]: self._row_to_chunk(row) for row in rows}

    def get_chunk_ids_for_file(
        self,
        repository_id: str,
        file_path: str,
    ) -> tuple[str, ...]:
        normalized = file_path.replace("\\", "/")
        try:
            rows = self._connection.execute(
                """
                SELECT chunk_id
                FROM indexed_chunks
                WHERE repository_id = ? AND file_path = ?
                ORDER BY chunk_id ASC
                """,
                (repository_id, normalized),
            ).fetchall()
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to query file chunks for '{repository_id}:{normalized}': {exc}"
            ) from exc

        return tuple(row["chunk_id"] for row in rows)

    def upsert_chunks(
        self,
        repository_id: str,
        chunks: Sequence[StoredChunkMetadata],
    ) -> None:
        if not chunks:
            return
        try:
            with self._connection:
                self._connection.executemany(
                    """
                    INSERT INTO indexed_chunks (
                        repository_id, chunk_id, file_path, language, module_name,
                        kind, content_hash, embedding_text_hash, start_line,
                        end_line, start_byte, end_byte, symbol_name,
                        qualified_name, parent_symbol, parent_chunk_id,
                        is_partial, embedding_model, extra_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(repository_id, chunk_id) DO UPDATE SET
                        file_path = excluded.file_path,
                        language = excluded.language,
                        module_name = excluded.module_name,
                        kind = excluded.kind,
                        content_hash = excluded.content_hash,
                        embedding_text_hash = excluded.embedding_text_hash,
                        start_line = excluded.start_line,
                        end_line = excluded.end_line,
                        start_byte = excluded.start_byte,
                        end_byte = excluded.end_byte,
                        symbol_name = excluded.symbol_name,
                        qualified_name = excluded.qualified_name,
                        parent_symbol = excluded.parent_symbol,
                        parent_chunk_id = excluded.parent_chunk_id,
                        is_partial = excluded.is_partial,
                        embedding_model = excluded.embedding_model,
                        extra_json = excluded.extra_json
                    """,
                    [
                        (
                            repository_id,
                            chunk.chunk_id,
                            chunk.file_path,
                            chunk.language,
                            chunk.module_name,
                            chunk.kind,
                            chunk.content_hash,
                            chunk.embedding_text_hash,
                            chunk.start_line,
                            chunk.end_line,
                            chunk.start_byte,
                            chunk.end_byte,
                            chunk.symbol_name,
                            chunk.qualified_name,
                            chunk.parent_symbol,
                            chunk.parent_chunk_id,
                            1 if chunk.is_partial else 0,
                            chunk.embedding_model,
                            json.dumps(chunk.extra, sort_keys=True),
                        )
                        for chunk in chunks
                    ],
                )
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to upsert {len(chunks)} chunk metadata rows for "
                f"'{repository_id}': {exc}"
            ) from exc

    def delete_chunk_ids(
        self,
        repository_id: str,
        chunk_ids: Sequence[str],
    ) -> None:
        if not chunk_ids:
            return
        try:
            with self._connection:
                self._connection.executemany(
                    "DELETE FROM indexed_chunks WHERE repository_id = ? AND chunk_id = ?",
                    [(repository_id, cid) for cid in chunk_ids],
                )
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to delete {len(chunk_ids)} chunk rows for "
                f"'{repository_id}': {exc}"
            ) from exc

    def count_chunks(self, repository_id: str) -> int:
        try:
            row = self._connection.execute(
                "SELECT COUNT(*) AS cnt FROM indexed_chunks WHERE repository_id = ?",
                (repository_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0
        except sqlite3.Error as exc:
            raise MetadataStoreError(
                f"Failed to count chunks for '{repository_id}': {exc}"
            ) from exc

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> StoredChunkMetadata:
        return StoredChunkMetadata(
            repository_id=row["repository_id"],
            chunk_id=row["chunk_id"],
            file_path=row["file_path"],
            language=row["language"],
            module_name=row["module_name"],
            kind=row["kind"],
            content_hash=row["content_hash"],
            embedding_text_hash=row["embedding_text_hash"],
            start_line=int(row["start_line"]),
            end_line=int(row["end_line"]),
            start_byte=int(row["start_byte"]),
            end_byte=int(row["end_byte"]),
            symbol_name=row["symbol_name"],
            qualified_name=row["qualified_name"],
            parent_symbol=row["parent_symbol"],
            parent_chunk_id=row["parent_chunk_id"],
            is_partial=bool(row["is_partial"]),
            embedding_model=row["embedding_model"],
            extra=json.loads(row["extra_json"]) if row["extra_json"] else {},
        )

