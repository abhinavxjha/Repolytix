from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


# ============================================================
# Exceptions
# ============================================================


class ChunkingError(Exception):
    """Base exception for semantic code chunking failures."""


# ============================================================
# Classifications & Configuration
# ============================================================


class ChunkKind(str, Enum):
    """Structural kind of a semantic code chunk."""

    MODULE_HEADER = "module_header"
    MODULE_CODE = "module_code"
    CLASS = "class"
    CLASS_SUMMARY = "class_summary"
    FUNCTION = "function"
    METHOD = "method"


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """
    Configuration controlling semantic chunk boundaries and sizing.

    Defaults are tuned for code retrieval models while preserving complete
    logical symbols whenever practical.
    """

    max_chunk_chars: int = 2000
    min_chunk_chars: int = 1
    overlap_lines: int = 2
    include_module_code: bool = True
    include_nested_symbols_when_split: bool = True
    always_emit_methods: bool = False
    skip_companion_stubs: bool = True
    deduplicate_exact: bool = False

    def __post_init__(self) -> None:
        if self.max_chunk_chars <= 0:
            raise ValueError("max_chunk_chars must be positive.")
        if self.min_chunk_chars < 0:
            raise ValueError("min_chunk_chars cannot be negative.")
        if self.min_chunk_chars > self.max_chunk_chars:
            raise ValueError("min_chunk_chars cannot exceed max_chunk_chars.")
        if self.overlap_lines < 0:
            raise ValueError("overlap_lines cannot be negative.")


# ============================================================
# Core Chunking Models
# ============================================================


@dataclass(frozen=True, slots=True)
class CodeChunk:
    """
    A single structurally grounded, retrieval-ready code chunk.

    `content` stores the exact source slice for faithful display and citations.
    `embedding_text` prepends lightweight structural context (file path, module,
    qualified name, enclosing scope, and relevant imports) for embedding models.
    """

    chunk_id: str
    content_hash: str
    file_path: str
    language: str
    module_name: str | None
    kind: ChunkKind
    content: str
    embedding_text: str
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    symbol_name: str | None = None
    qualified_name: str | None = None
    symbol_kind: str | None = None
    parent_symbol: str | None = None
    parent_chunk_id: str | None = None
    child_chunk_ids: tuple[str, ...] = ()
    enclosing_signature: str | None = None
    signature: str | None = None
    decorators: tuple[str, ...] = ()
    docstring: str | None = None
    part_index: int = 1
    total_parts: int = 1
    is_partial: bool = False
    duplicate_of: str | None = None
    internal_dependencies: tuple[str, ...] = ()
    external_dependencies: tuple[str, ...] = ()

    @property
    def char_count(self) -> int:
        """Character length of the exact source content."""
        return len(self.content)

    @property
    def line_count(self) -> int:
        """Number of lines spanned by this chunk."""
        return max(0, self.end_line - self.start_line + 1)

    def to_dict(self) -> dict:
        """Convert this chunk into a JSON-serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ChunkStatistics:
    """Summary counts produced by semantic code chunking."""

    total_files: int
    chunked_files: int
    skipped_files: int
    total_chunks: int
    module_header_chunks: int
    module_code_chunks: int
    class_chunks: int
    class_summary_chunks: int
    function_chunks: int
    method_chunks: int
    partial_chunks: int
    deduplicated_chunks: int


@dataclass(frozen=True, slots=True)
class ChunkingResult:
    """Complete deterministic output of semantic code chunking."""

    repository_root: str | None
    chunks: tuple[CodeChunk, ...]
    skipped_files: tuple[str, ...]
    statistics: ChunkStatistics

    def chunks_for_file(self, file_path: str) -> tuple[CodeChunk, ...]:
        """Return all chunks belonging to a given normalized relative path."""
        normalized = file_path.replace("\\", "/")
        return tuple(c for c in self.chunks if c.file_path == normalized)

    def chunks_for_symbol(self, qualified_name: str) -> tuple[CodeChunk, ...]:
        """Return all chunks associated with a symbol's qualified name."""
        return tuple(c for c in self.chunks if c.qualified_name == qualified_name)

    def to_dict(self) -> dict:
        """Convert the chunking result into a JSON-serializable dictionary."""
        return asdict(self)

