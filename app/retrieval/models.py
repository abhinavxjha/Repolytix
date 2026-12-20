from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


# ============================================================
# Exceptions
# ============================================================


class RetrievalError(Exception):
    """Base exception for code retrieval and ranking failures."""


# ============================================================
# Configuration & Filters
# ============================================================


class RetrievalMode(str, Enum):
    """Supported retrieval execution modes."""

    SEMANTIC = "semantic"
    KEYWORD = "keyword"
    HYBRID = "hybrid"


class FusionMethod(str, Enum):
    """Strategy used to combine semantic and keyword rankings."""

    RRF = "rrf"
    WEIGHTED = "weighted"


@dataclass(frozen=True, slots=True)
class RetrievalFilter:
    """Metadata constraints applied during retrieval."""

    file_path: str | None = None
    file_path_prefix: str | None = None
    module_name: str | None = None
    language: str | None = None
    kinds: tuple[str, ...] = ()
    symbol_name: str | None = None
    qualified_name: str | None = None
    exclude_partial: bool = False
    exclude_duplicates: bool = True

    def to_vector_equality_filters(self) -> dict[str, str | int | float | bool]:
        """Extract exact scalar equality filters safe for vector stores."""
        filters: dict[str, str | int | float | bool] = {}
        if self.file_path is not None:
            filters["file_path"] = self.file_path.replace("\\", "/")
        if self.module_name is not None:
            filters["module_name"] = self.module_name
        if self.language is not None:
            filters["language"] = self.language
        if len(self.kinds) == 1:
            filters["kind"] = self.kinds[0]
        if self.symbol_name is not None:
            filters["symbol_name"] = self.symbol_name
        if self.qualified_name is not None:
            filters["qualified_name"] = self.qualified_name
        if self.exclude_partial:
            filters["is_partial"] = False
        return filters


@dataclass(frozen=True, slots=True)
class RetrievalConfig:
    """Configuration controlling retrieval ranking, dedup, and expansion."""

    mode: RetrievalMode = RetrievalMode.HYBRID
    fusion_method: FusionMethod = FusionMethod.RRF
    top_k: int = 10
    candidate_multiplier: int = 3
    min_candidate_pool: int = 20
    rrf_k: int = 60
    semantic_weight: float = 1.0
    keyword_weight: float = 1.0
    exact_symbol_boost: float = 0.05
    enable_query_expansion: bool = True
    expansion_term_weight: float = 0.4
    deduplicate_by_content: bool = True
    deduplicate_overlapping_spans: bool = True
    overlap_threshold: float = 0.8
    enable_related_symbols: bool = True
    max_related_per_seed: int = 2
    max_related_chunks: int = 6
    enable_dependency_expansion: bool = True
    include_reverse_dependencies: bool = True
    max_dependency_chunks: int = 6
    expansion_seed_count: int = 3

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be positive.")
        if self.candidate_multiplier <= 0:
            raise ValueError("candidate_multiplier must be positive.")
        if self.min_candidate_pool <= 0:
            raise ValueError("min_candidate_pool must be positive.")
        if self.rrf_k <= 0:
            raise ValueError("rrf_k must be positive.")
        if self.semantic_weight < 0 or self.keyword_weight < 0:
            raise ValueError("Fusion weights cannot be negative.")
        if self.semantic_weight == 0 and self.keyword_weight == 0:
            raise ValueError("At least one fusion weight must be positive.")
        if self.expansion_term_weight < 0:
            raise ValueError("expansion_term_weight cannot be negative.")
        if not 0.0 < self.overlap_threshold <= 1.0:
            raise ValueError("overlap_threshold must be in (0.0, 1.0].")
        if self.max_related_per_seed < 0 or self.max_related_chunks < 0:
            raise ValueError("Related symbol limits cannot be negative.")
        if self.max_dependency_chunks < 0:
            raise ValueError("max_dependency_chunks cannot be negative.")
        if self.expansion_seed_count < 0:
            raise ValueError("expansion_seed_count cannot be negative.")


# ============================================================
# Retrieval Outputs
# ============================================================


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    """A single ranked code chunk returned by RetrievalEngine."""

    chunk_id: str
    score: float
    file_path: str
    module_name: str | None
    kind: str
    start_line: int
    end_line: int
    content: str
    document: str
    symbol_name: str | None = None
    qualified_name: str | None = None
    parent_symbol: str | None = None
    content_hash: str = ""
    semantic_score: float | None = None
    keyword_score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    retrieval_source: str = "primary"
    relation_reason: str | None = None
    internal_dependencies: tuple[str, ...] = ()
    external_dependencies: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class RetrievalStatistics:
    """Execution telemetry and counts for one retrieval request."""

    mode: RetrievalMode
    fusion_method: FusionMethod
    semantic_candidates: int
    keyword_candidates: int
    fused_candidates: int
    deduplicated_content_count: int
    deduplicated_overlap_count: int
    primary_hits: int
    related_symbol_hits: int
    dependency_hits: int
    elapsed_ms: float


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Complete deterministic output returned by RetrievalEngine.retrieve()."""

    repository_id: str
    query: str
    expanded_terms: tuple[str, ...]
    hits: tuple[RetrievalHit, ...]
    context_hits: tuple[RetrievalHit, ...]
    statistics: RetrievalStatistics

    @property
    def all_hits(self) -> tuple[RetrievalHit, ...]:
        """Return primary hits followed by related-symbol / dependency context."""
        return (*self.hits, *self.context_hits)

    def to_dict(self) -> dict:
        return asdict(self)

