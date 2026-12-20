from __future__ import annotations

from dataclasses import dataclass


POSTGRES_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS repository_indexes (
    repository_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    repository_root TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    chunk_count INTEGER NOT NULL,
    last_indexed_at TIMESTAMPTZ NOT NULL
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
    is_partial BOOLEAN NOT NULL DEFAULT FALSE,
    embedding_model TEXT NOT NULL,
    extra_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (repository_id, chunk_id),
    FOREIGN KEY (repository_id)
        REFERENCES repository_indexes (repository_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_pg_indexed_chunks_repo_file
    ON indexed_chunks (repository_id, file_path);

CREATE INDEX IF NOT EXISTS idx_pg_repo_indexes_tenant
    ON repository_indexes (tenant_id);
"""


@dataclass(frozen=True, slots=True)
class DatabaseConfig:
    """Backend metadata database configuration (SQLite initial, Postgres future)."""

    dialect: str = "sqlite"
    dsn: str = "data/repolytix.db"

    def __post_init__(self) -> None:
        if self.dialect not in {"sqlite", "postgresql"}:
            raise ValueError(f"Unsupported database dialect: {self.dialect!r}")
        if not self.dsn.strip():
            raise ValueError("Database DSN/path cannot be empty.")

