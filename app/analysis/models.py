from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum


# ============================================================
# Exceptions
# ============================================================


class AnalysisError(Exception):
    """Base exception for code analysis failures."""


class ModuleDiscoveryError(AnalysisError):
    """Raised when Python module discovery encounters invalid input or boundaries."""


class ImportResolutionError(AnalysisError):
    """Raised when import resolution encounters an unexpected internal error."""


class DependencyAnalysisError(AnalysisError):
    """Raised when repository dependency analysis fails."""


# ============================================================
# Classifications
# ============================================================


class DependencyKind(str, Enum):
    """Classification of a resolved or attempted dependency."""

    INTERNAL = "internal"
    STANDARD_LIBRARY = "standard_library"
    EXTERNAL = "external"
    UNRESOLVED = "unresolved"
    DYNAMIC = "dynamic"


class ResolutionStatus(str, Enum):
    """Outcome status of resolving an import statement."""

    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"
    DYNAMIC = "dynamic"


class ModuleKind(str, Enum):
    """Structural kind of a discovered Python module or package."""

    MODULE = "module"
    PACKAGE = "package"
    NAMESPACE_PACKAGE = "namespace_package"


# ============================================================
# Module Discovery Models
# ============================================================


@dataclass(frozen=True, slots=True)
class DiscoveredModule:
    """Represents a Python module or package discovered in a repository."""

    module_name: str
    file_path: str | None
    import_root: str
    package_name: str
    kind: ModuleKind
    is_stub: bool = False
    stub_path: str | None = None
    shadowed_paths: tuple[str, ...] = ()
    is_ambiguous: bool = False
    candidate_paths: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ModuleShadowing:
    """Records Python import precedence shadowing within an import root."""

    module_name: str
    selected_path: str
    shadowed_paths: tuple[str, ...]
    import_root: str
    reason: str


@dataclass(frozen=True, slots=True)
class ModuleAmbiguity:
    """Records genuinely ambiguous module mappings across candidate targets."""

    module_name: str
    candidate_paths: tuple[str, ...]
    candidate_roots: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class ModuleDiscoveryResult:
    """Structured index of Python modules and packages in a repository."""

    repository_root: str
    import_roots: tuple[str, ...]
    modules: tuple[DiscoveredModule, ...]
    by_name: dict[str, DiscoveredModule]
    by_path: dict[str, DiscoveredModule]
    by_stub_path: dict[str, DiscoveredModule] = field(default_factory=dict)
    shadowed_modules: dict[str, ModuleShadowing] = field(default_factory=dict)
    ambiguous_modules: dict[str, ModuleAmbiguity] = field(default_factory=dict)
    skipped_paths: tuple[str, ...] = ()

    def get_by_name(self, module_name: str) -> DiscoveredModule | None:
        """Return the discovered module for a dotted module name, if indexed."""
        return self.by_name.get(module_name)

    def get_by_path(self, relative_path: str) -> DiscoveredModule | None:
        """Return the discovered module for a primary or stub relative path."""
        normalized = relative_path.replace("\\", "/").strip("/")
        return self.by_path.get(normalized) or self.by_stub_path.get(normalized)

    def to_dict(self) -> dict:
        """Convert the discovery result into a serializable dictionary."""
        return asdict(self)


# ============================================================
# Import Parsing & Resolution Models
# ============================================================


@dataclass(frozen=True, slots=True)
class ImportedSymbol:
    """A single symbol or module binding within an import statement."""

    name: str
    alias: str | None = None


@dataclass(frozen=True, slots=True)
class ParsedImport:
    """Structured representation of a parsed import statement."""

    statement: str
    is_from: bool
    module: str | None
    level: int
    symbols: tuple[ImportedSymbol, ...]
    is_star: bool
    is_dynamic: bool
    start_line: int
    end_line: int
    start_byte: int
    end_byte: int
    parse_error: str | None = None


@dataclass(frozen=True, slots=True)
class ExternalPackageDependency:
    """Static package dependency declared in repository packaging metadata."""

    distribution_name: str
    raw_name: str
    specifier: str | None
    source_manifest: str


@dataclass(frozen=True, slots=True)
class ResolvedImport:
    """A resolved or classified import dependency record."""

    source_file: str
    source_module: str
    target_module: str
    target_file: str | None
    dependency_kind: DependencyKind
    status: ResolutionStatus
    statement: str
    imported_symbols: tuple[ImportedSymbol, ...]
    relative_level: int
    matched_distribution: str | None = None
    candidate_files: tuple[str, ...] = ()
    start_line: int = 0
    end_line: int = 0
    start_byte: int = 0
    end_byte: int = 0
    note: str | None = None


@dataclass(frozen=True, slots=True)
class UnresolvedImport:
    """An import statement that could not be confidently resolved."""

    source_file: str
    source_module: str
    target_module: str
    statement: str
    relative_level: int
    reason: str
    status: ResolutionStatus
    candidate_files: tuple[str, ...] = ()
    start_line: int = 0
    end_line: int = 0
    start_byte: int = 0
    end_byte: int = 0


# ============================================================
# Language-Independent Dependency Graph Models
# ============================================================


@dataclass(frozen=True, slots=True)
class DependencyNode:
    """A node in a directed repository dependency graph."""

    node_id: str
    name: str
    file_path: str | None
    dependency_kind: DependencyKind
    language: str | None = None
    is_internal: bool = False
    metadata: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DependencyEdge:
    """A directed dependency edge aggregating one or more import records."""

    source_id: str
    target_id: str
    source_file: str
    source_module: str
    target_file: str | None
    target_module: str
    dependency_kind: DependencyKind
    resolution_status: ResolutionStatus
    imports: tuple[ResolvedImport, ...]
    is_self_import: bool = False
    language: str | None = None


@dataclass(frozen=True, slots=True)
class DependencyGraph:
    """Language-independent directed dependency graph."""

    nodes: tuple[DependencyNode, ...]
    edges: tuple[DependencyEdge, ...]
    adjacency: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict:
        """Convert the dependency graph into a serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CyclicDependencyComponent:
    """A strongly connected component (2+ nodes) in the internal dependency graph."""

    nodes: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class DependencyStatistics:
    """
    Aggregated counts summarizing repository dependency analysis.

    Edge counts reflect deduplicated directed edges stored in `DependencyGraph`.
    Import-record counts reflect individual import occurrences without
    double-counting AMBIGUOUS or DYNAMIC records emitted in both
    `resolved_imports` and `unresolved_imports`. Statically resolved dynamic
    imports are counted under their resolved kind (internal, stdlib, or
    external); `dynamic_imports` counts unresolvable DYNAMIC records.
    """

    analyzed_files: int
    skipped_files: int
    discovered_modules: int
    graph_nodes: int
    graph_edges: int
    internal_edges: int
    external_edges: int
    stdlib_edges: int
    total_import_records: int
    internal_imports: int
    external_imports: int
    stdlib_imports: int
    unresolved_imports: int
    ambiguous_imports: int
    dynamic_imports: int
    cyclic_components: int
    self_imports: int


@dataclass(frozen=True, slots=True)
class DependencyAnalysisResult:
    """Complete result produced by dependency analysis for a repository."""

    repository_root: str
    module_discovery: ModuleDiscoveryResult
    resolved_imports: tuple[ResolvedImport, ...]
    unresolved_imports: tuple[UnresolvedImport, ...]
    external_packages: tuple[ExternalPackageDependency, ...]
    graph: DependencyGraph
    analyzed_files: tuple[str, ...]
    skipped_files: tuple[str, ...]
    total_symbols: int
    cyclic_components: tuple[CyclicDependencyComponent, ...] = ()
    self_imports: tuple[str, ...] = ()
    statistics: DependencyStatistics | None = None

    def to_dict(self) -> dict:
        """Convert the analysis result into a serializable dictionary."""
        return asdict(self)

