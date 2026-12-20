from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from app.retrieval.models import RetrievalConfig, RetrievalFilter, RetrievalHit


# ============================================================
# Exceptions
# ============================================================


class RAGError(Exception):
    """Base exception for RAG pipeline failures."""


class LLMProviderError(RAGError):
    """Raised when an LLM provider request fails or returns invalid output."""


# ============================================================
# Messages & Conversation Models
# ============================================================


class MessageRole(str, Enum):
    """Standard chat message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


@dataclass(frozen=True, slots=True)
class LLMMessage:
    """A single message sent to an LLM provider."""

    role: MessageRole
    content: str


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Structured response returned by an LLM provider."""

    content: str
    model_name: str
    provider_name: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One persisted user/assistant exchange inside a repository session."""

    role: MessageRole
    content: str
    citations: tuple[str, ...] = ()


# ============================================================
# Context Selection Models
# ============================================================


@dataclass(frozen=True, slots=True)
class ContextSnippet:
    """A retrieval hit selected to fit inside the prompt token budget."""

    source_index: int
    chunk_id: str
    file_path: str
    module_name: str | None
    kind: str
    qualified_name: str | None
    start_line: int
    end_line: int
    content: str
    retrieval_source: str
    relation_reason: str | None
    estimated_tokens: int
    truncated: bool = False


@dataclass(frozen=True, slots=True)
class ContextSelectionResult:
    """Token-budgeted context assembled from retrieval hits."""

    snippets: tuple[ContextSnippet, ...]
    total_tokens: int
    budget_tokens: int
    dropped_hits: int
    truncated_snippets: int


# ============================================================
# Citation & Grounding Validation Models
# ============================================================


@dataclass(frozen=True, slots=True)
class Citation:
    """A parsed inline source citation such as `[app/auth.py:10-25]`."""

    raw_text: str
    file_path: str
    start_line: int | None = None
    end_line: int | None = None
    is_valid: bool = False
    reason: str | None = None
    matched_chunk_id: str | None = None


@dataclass(frozen=True, slots=True)
class GroundingReport:
    """Result of validating citations and checking answer groundedness."""

    citations: tuple[Citation, ...]
    valid_citations: int
    invalid_citations: int
    unverified_file_references: tuple[str, ...]
    unverified_identifiers: tuple[str, ...]
    grounding_score: float
    is_grounded: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        return asdict(self)


# ============================================================
# Pipeline Config & Response
# ============================================================


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Configuration controlling RAG budgeting, generation, and validation."""

    max_context_tokens: int = 3000
    max_history_tokens: int = 600
    max_history_turns: int = 6
    max_snippet_tokens: int = 900
    temperature: float = 0.1
    max_output_tokens: int = 800
    refuse_without_context: bool = True
    min_semantic_score: float = 0.0
    require_citations_when_context_present: bool = True
    include_dependency_context: bool = True
    min_grounding_score: float = 0.6
    retrieval_config: RetrievalConfig | None = None
    retrieval_filter: RetrievalFilter | None = None

    def __post_init__(self) -> None:
        if self.max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive.")
        if self.max_history_tokens < 0:
            raise ValueError("max_history_tokens cannot be negative.")
        if self.max_history_turns < 0:
            raise ValueError("max_history_turns cannot be negative.")
        if self.max_snippet_tokens <= 0:
            raise ValueError("max_snippet_tokens must be positive.")
        if self.temperature < 0.0:
            raise ValueError("temperature cannot be negative.")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be positive.")
        if not 0.0 <= self.min_grounding_score <= 1.0:
            raise ValueError("min_grounding_score must be in [0.0, 1.0].")


@dataclass(frozen=True, slots=True)
class RAGResponse:
    """Complete grounded answer produced by RAGPipeline.ask()."""

    repository_id: str
    session_id: str | None
    question: str
    retrieval_query: str
    answer: str
    model_name: str
    provider_name: str
    context: ContextSelectionResult
    grounding: GroundingReport
    sources: tuple[RetrievalHit, ...]
    refused: bool = False
    elapsed_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)
