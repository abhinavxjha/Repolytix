from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Sequence


# ============================================================
# Exceptions
# ============================================================


class IndexingError(Exception):
    """Base exception for embedding, storage, and indexing failures."""


class EmbeddingError(IndexingError):
    """Raised when embedding generation or model initialization fails."""


class VectorStoreError(IndexingError):
    """Raised when vector storage operations fail."""


class MetadataStoreError(IndexingError):
    """Raised when metadata persistence operations fail."""


# ============================================================
# Embedding Models & Evaluation
# ============================================================


class EmbeddingTarget(str, Enum):
    """Which text field of a CodeChunk is embedded."""

    EMBEDDING_TEXT = "embedding_text"
    CONTENT = "content"


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Configuration for embedding generation."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str | None = None
    target_field: EmbeddingTarget = EmbeddingTarget.EMBEDDING_TEXT

    def __post_init__(self) -> None:
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    """A single chunk embedding vector paired with provenance metadata."""

    chunk_id: str
    vector: tuple[float, ...]
    model_name: str
    dimension: int


@dataclass(frozen=True, slots=True)
class EvaluationCase:
    """A labeled query used to benchmark candidate embedding models."""

    query: str
    relevant_chunk_ids: tuple[str, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("Evaluation query cannot be empty.")
        if not self.relevant_chunk_ids:
            raise ValueError("Evaluation case must specify at least one relevant chunk ID.")


@dataclass(frozen=True, slots=True)
class EvaluationCaseResult:
    """Evaluation outcome for a single query against an embedding model."""

    query: str
    retrieved_ids: tuple[str, ...]
    relevant_ids: tuple[str, ...]
    hit_at_k: bool
    recall_at_k: float
    reciprocal_rank: float


@dataclass(frozen=True, slots=True)
class EmbeddingEvaluationReport:
    """Aggregate benchmark metrics for one embedding model."""

    model_name: str
    dimension: int
    top_k: int
    num_cases: int
    hit_rate_at_k: float
    mean_recall_at_k: float
    mrr: float
    encode_time_seconds: float
    case_results: tuple[EvaluationCaseResult, ...]

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# Storage & Incremental Indexing Models
# ============================================================


@dataclass(frozen=True, slots=True)
class StoredChunkMetadata:
    """Metadata persisted in SQLite for incremental indexing decisions."""

    repository_id: str
    chunk_id: str
    file_path: str
    language: str
    module_name: str | None
    kind: str
    content_hash: str
    embedding_text_hash: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    symbol_name: str | None = None
    qualified_name: str | None = None
    parent_symbol: str | None = None
    parent_chunk_id: str | None = None
    is_partial: bool = False
    embedding_model: str = ""
    extra: dict[str, str | int | float | bool | None] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RepositoryIndexMetadata:
    """Repository-level index state tracked in SQLite."""

    repository_id: str
    repository_root: str
    embedding_model: str
    embedding_dimension: int
    chunk_count: int
    last_indexed_at: str


@dataclass(frozen=True, slots=True)
class IndexDiff:
    """Incremental diff between incoming chunks and previously indexed chunks."""

    added_chunk_ids: tuple[str, ...]
    updated_chunk_ids: tuple[str, ...]
    unchanged_chunk_ids: tuple[str, ...]
    deleted_chunk_ids: tuple[str, ...]
    model_changed: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added_chunk_ids
            or self.updated_chunk_ids
            or self.deleted_chunk_ids
            or self.model_changed
        )


@dataclass(frozen=True, slots=True)
class VectorRecord:
    """Record stored inside a vector store collection."""

    chunk_id: str
    vector: Sequence[float]
    document: str
    metadata: dict[str, str | int | float | bool | None]


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    """A single similarity search result returned by a vector store."""

    chunk_id: str
    score: float
    document: str
    metadata: dict[str, str | int | float | bool | None]


@dataclass(frozen=True, slots=True)
class IndexingStatistics:
    """Summary counts produced by an indexing run."""

    total_incoming_chunks: int
    added_chunks: int
    updated_chunks: int
    unchanged_chunks: int
    deleted_chunks: int
    embedded_chunks: int
    total_indexed_chunks: int
    model_changed: bool
    full_rebuild: bool


@dataclass(frozen=True, slots=True)
class IndexingResult:
    """Complete deterministic outcome of indexing a repository."""

    repository_id: str
    repository_root: str
    embedding_model: str
    embedding_dimension: int
    diff: IndexDiff
    statistics: IndexingStatistics
    indexed_at: str

    def to_dict(self) -> dict:
        return asdict(self)

