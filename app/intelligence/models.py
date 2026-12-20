from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum


class RiskLevel(str, Enum):
    """Severity or blast-radius risk tier."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass(frozen=True, slots=True)
class ModuleMetrics:
    """Coupling and dependency metrics for one internal module."""

    node_id: str
    file_path: str | None
    fan_in: int
    fan_out: int
    total_degree: int
    layer: str
    in_cycle: bool
    has_self_import: bool


@dataclass(frozen=True, slots=True)
class ArchitectureReport:
    """High-level structural summary inferred from the dependency graph."""

    repository_root: str
    layers: dict[str, tuple[str, ...]]
    entry_points: tuple[str, ...]
    leaf_modules: tuple[str, ...]
    hub_modules: tuple[ModuleMetrics, ...]
    isolated_modules: tuple[str, ...]
    module_metrics: tuple[ModuleMetrics, ...]
    external_dependencies: tuple[str, ...]
    cyclic_components: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class ImpactedModule:
    """A module affected transitively by a change to one or more target modules."""

    node_id: str
    file_path: str | None
    distance: int
    via_path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ImpactReport:
    """Blast radius of modifying one or more modules or files."""

    changed_targets: tuple[str, ...]
    direct_dependents: tuple[ImpactedModule, ...]
    indirect_dependents: tuple[ImpactedModule, ...]
    total_impacted_modules: int
    impact_ratio: float
    risk_level: RiskLevel
    affected_cycles: tuple[tuple[str, ...], ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class HealthFinding:
    """Actionable repository quality or architecture finding."""

    code: str
    severity: RiskLevel
    message: str
    target: str | None = None


@dataclass(frozen=True, slots=True)
class RepositoryHealthReport:
    """Composite repository quality and maintainability score (0-100)."""

    score: float
    grade: str
    docstring_coverage: float
    unresolved_import_ratio: float
    ambiguous_import_count: int
    cyclic_component_count: int
    self_import_count: int
    oversized_chunk_count: int
    findings: tuple[HealthFinding, ...]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PRReviewReport:
    """Combined static impact + optional LLM review summary for changed files."""

    changed_files: tuple[str, ...]
    impact: ImpactReport
    health_findings: tuple[HealthFinding, ...]
    ai_summary: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)

