from __future__ import annotations

from collections import defaultdict, deque
from typing import Sequence

from app.analysis.models import (
    DependencyAnalysisResult,
    DependencyKind,
    ResolutionStatus,
)
from app.chunking.models import ChunkingResult
from app.intelligence.models import (
    ArchitectureReport,
    HealthFinding,
    ImpactReport,
    ImpactedModule,
    ModuleMetrics,
    PRReviewReport,
    RepositoryHealthReport,
    RiskLevel,
)
from app.rag.models import LLMMessage, MessageRole
from app.rag.providers import LLMProvider


def _build_internal_adj(
    dep_result: DependencyAnalysisResult,
) -> tuple[dict[str, str | None], dict[str, set[str]], dict[str, set[str]]]:
    node_files: dict[str, str | None] = {}
    outgoing: dict[str, set[str]] = {}
    incoming: dict[str, set[str]] = {}

    for node in dep_result.graph.nodes:
        if node.is_internal and node.dependency_kind == DependencyKind.INTERNAL:
            node_files[node.node_id] = node.file_path
            outgoing[node.node_id] = set()
            incoming[node.node_id] = set()

    for edge in dep_result.graph.edges:
        if (
            edge.dependency_kind != DependencyKind.INTERNAL
            or edge.resolution_status != ResolutionStatus.RESOLVED
            or edge.source_id == edge.target_id
        ):
            continue
        if edge.source_id in outgoing and edge.target_id in incoming:
            outgoing[edge.source_id].add(edge.target_id)
            incoming[edge.target_id].add(edge.source_id)

    return node_files, outgoing, incoming


def _infer_layer(node_id: str, fan_in: int, fan_out: int) -> str:
    lower = node_id.lower()
    if any(tok in lower for tok in ("api", "route", "endpoint", "cli", "main", "view", "controller")):
        return "interface"
    if any(tok in lower for tok in ("service", "handler", "manager", "pipeline", "engine", "usecase")):
        return "service"
    if any(tok in lower for tok in ("model", "schema", "entity", "domain")):
        return "domain"
    if any(tok in lower for tok in ("db", "database", "storage", "store", "repo", "infra", "client")):
        return "infrastructure"
    if any(tok in lower for tok in ("util", "helper", "common", "shared")):
        return "utility"
    if fan_in == 0 and fan_out > 0:
        return "entry"
    if fan_out == 0 and fan_in > 0:
        return "foundation"
    return "core"


class ArchitectureMapper:
    """Infer layered architecture, hubs, entry points, and coupling metrics."""

    def analyze(self, dep_result: DependencyAnalysisResult) -> ArchitectureReport:
        node_files, outgoing, incoming = _build_internal_adj(dep_result)
        cycle_nodes = {
            nid for comp in dep_result.cyclic_components for nid in comp.nodes
        }
        self_import_nodes = set(dep_result.self_imports)

        metrics: list[ModuleMetrics] = []
        layers: dict[str, list[str]] = defaultdict(list)
        entry_points: list[str] = []
        leaf_modules: list[str] = []
        isolated: list[str] = []

        for node_id in sorted(node_files):
            fan_in = len(incoming[node_id])
            fan_out = len(outgoing[node_id])
            layer = _infer_layer(node_id, fan_in, fan_out)
            layers[layer].append(node_id)

            if fan_in == 0 and fan_out == 0:
                isolated.append(node_id)
            elif fan_in == 0:
                entry_points.append(node_id)
            elif fan_out == 0:
                leaf_modules.append(node_id)

            metrics.append(
                ModuleMetrics(
                    node_id=node_id,
                    file_path=node_files[node_id],
                    fan_in=fan_in,
                    fan_out=fan_out,
                    total_degree=fan_in + fan_out,
                    layer=layer,
                    in_cycle=node_id in cycle_nodes,
                    has_self_import=node_id in self_import_nodes,
                )
            )

        hubs = tuple(
            sorted(
                (m for m in metrics if m.total_degree > 0),
                key=lambda m: (-m.fan_in, -m.total_degree, m.node_id),
            )[:10]
        )
        external_deps = tuple(
            sorted(
                {
                    node.name
                    for node in dep_result.graph.nodes
                    if node.dependency_kind == DependencyKind.EXTERNAL
                }
            )
        )

        return ArchitectureReport(
            repository_root=dep_result.repository_root,
            layers={k: tuple(sorted(v)) for k, v in sorted(layers.items())},
            entry_points=tuple(entry_points),
            leaf_modules=tuple(leaf_modules),
            hub_modules=hubs,
            isolated_modules=tuple(isolated),
            module_metrics=tuple(metrics),
            external_dependencies=external_deps,
            cyclic_components=tuple(c.nodes for c in dep_result.cyclic_components),
        )


class ImpactAnalyzer:
    """Compute transitive blast radius via reverse BFS over the dependency graph."""

    def analyze(
        self,
        dep_result: DependencyAnalysisResult,
        targets: Sequence[str],
    ) -> ImpactReport:
        node_files, _outgoing, incoming = _build_internal_adj(dep_result)
        file_to_nodes: dict[str, list[str]] = defaultdict(list)
        for nid, fpath in node_files.items():
            if fpath:
                file_to_nodes[fpath.replace("\\", "/")].append(nid)

        seed_nodes: set[str] = set()
        for raw in targets:
            norm = raw.replace("\\", "/")
            if norm in node_files:
                seed_nodes.add(norm)
            elif norm in file_to_nodes:
                seed_nodes.update(file_to_nodes[norm])

        ordered_seeds = tuple(sorted(seed_nodes))
        visited: dict[str, tuple[int, tuple[str, ...]]] = {
            seed: (0, (seed,)) for seed in ordered_seeds
        }
        queue: deque[str] = deque(ordered_seeds)

        while queue:
            current = queue.popleft()
            dist, path = visited[current]
            for dependent in sorted(incoming.get(current, ())):
                if dependent not in visited:
                    visited[dependent] = (dist + 1, (*path, dependent))
                    queue.append(dependent)

        direct: list[ImpactedModule] = []
        indirect: list[ImpactedModule] = []
        for nid, (dist, path) in sorted(visited.items()):
            if dist == 0:
                continue
            item = ImpactedModule(
                node_id=nid,
                file_path=node_files.get(nid),
                distance=dist,
                via_path=path,
            )
            if dist == 1:
                direct.append(item)
            else:
                indirect.append(item)

        total_internal = len(node_files)
        total_impacted = len(direct) + len(indirect)
        ratio = (total_impacted / total_internal) if total_internal else 0.0

        affected_cycles = tuple(
            comp.nodes
            for comp in dep_result.cyclic_components
            if set(comp.nodes) & (seed_nodes | set(visited))
        )

        if ratio >= 0.5 or total_impacted >= 15:
            risk = RiskLevel.CRITICAL
        elif ratio >= 0.25 or total_impacted >= 5:
            risk = RiskLevel.HIGH
        elif total_impacted >= 1:
            risk = RiskLevel.MEDIUM
        else:
            risk = RiskLevel.LOW

        return ImpactReport(
            changed_targets=ordered_seeds,
            direct_dependents=tuple(direct),
            indirect_dependents=tuple(indirect),
            total_impacted_modules=total_impacted,
            impact_ratio=round(ratio, 4),
            risk_level=risk,
            affected_cycles=affected_cycles,
        )


class RepositoryHealthAnalyzer:
    """Compute a deterministic 0-100 maintainability and structural health report."""

    def analyze(
        self,
        dep_result: DependencyAnalysisResult,
        chunk_result: ChunkingResult | None = None,
    ) -> RepositoryHealthReport:
        findings: list[HealthFinding] = []
        score = 100.0

        stats = dep_result.statistics
        total_records = stats.total_import_records if stats else 0
        unresolved_count = stats.unresolved_imports if stats else 0
        ambiguous_count = stats.ambiguous_imports if stats else 0
        cycle_count = len(dep_result.cyclic_components)
        self_import_count = len(dep_result.self_imports)

        unresolved_ratio = (
            unresolved_count / total_records if total_records > 0 else 0.0
        )

        if cycle_count:
            penalty = min(30.0, cycle_count * 10.0)
            score -= penalty
            for comp in dep_result.cyclic_components:
                findings.append(
                    HealthFinding(
                        code="CIRCULAR_DEPENDENCY",
                        severity=RiskLevel.HIGH if len(comp.nodes) >= 3 else RiskLevel.MEDIUM,
                        message=f"Circular dependency component: {' <-> '.join(comp.nodes)}",
                        target=comp.nodes[0],
                    )
                )

        if self_import_count:
            score -= min(10.0, self_import_count * 5.0)
            for nid in dep_result.self_imports:
                findings.append(
                    HealthFinding(
                        code="SELF_IMPORT",
                        severity=RiskLevel.MEDIUM,
                        message=f"Module '{nid}' imports itself directly.",
                        target=nid,
                    )
                )

        if unresolved_ratio > 0.0:
            score -= min(25.0, unresolved_ratio * 40.0)
            if unresolved_ratio >= 0.2:
                findings.append(
                    HealthFinding(
                        code="HIGH_UNRESOLVED_IMPORTS",
                        severity=RiskLevel.MEDIUM,
                        message=(
                            f"{unresolved_count}/{total_records} imports "
                            f"({unresolved_ratio:.0%}) could not be resolved."
                        ),
                    )
                )

        if ambiguous_count:
            score -= min(15.0, ambiguous_count * 5.0)
            findings.append(
                HealthFinding(
                    code="AMBIGUOUS_IMPORTS",
                    severity=RiskLevel.MEDIUM,
                    message=f"{ambiguous_count} ambiguous cross-root import(s) detected.",
                )
            )

        docstring_coverage = 0.0
        oversized_count = 0
        if chunk_result is not None:
            symbols = [
                c
                for c in chunk_result.chunks
                if c.symbol_name and c.part_index == 1
            ]
            if symbols:
                with_docs = sum(1 for c in symbols if c.docstring)
                docstring_coverage = with_docs / len(symbols)
                if docstring_coverage < 0.5:
                    score -= (0.5 - docstring_coverage) * 20.0
                    findings.append(
                        HealthFinding(
                            code="LOW_DOCSTRING_COVERAGE",
                            severity=RiskLevel.LOW,
                            message=(
                                f"Docstring coverage is {docstring_coverage:.0%} "
                                f"({with_docs}/{len(symbols)} symbols)."
                            ),
                        )
                    )

            partial_symbols = {
                (c.file_path, c.qualified_name)
                for c in chunk_result.chunks
                if c.is_partial and c.qualified_name
            }
            oversized_count = len(partial_symbols)
            if oversized_count:
                score -= min(15.0, oversized_count * 3.0)
                findings.append(
                    HealthFinding(
                        code="OVERSIZED_SYMBOLS",
                        severity=RiskLevel.LOW,
                        message=(
                            f"{oversized_count} symbol(s) exceeded chunk size limit "
                            "and required splitting."
                        ),
                    )
                )

        clamped = round(max(0.0, min(100.0, score)), 2)
        grade = (
            "A" if clamped >= 90
            else "B" if clamped >= 80
            else "C" if clamped >= 70
            else "D" if clamped >= 60
            else "F"
        )

        return RepositoryHealthReport(
            score=clamped,
            grade=grade,
            docstring_coverage=round(docstring_coverage, 4),
            unresolved_import_ratio=round(unresolved_ratio, 4),
            ambiguous_import_count=ambiguous_count,
            cyclic_component_count=cycle_count,
            self_import_count=self_import_count,
            oversized_chunk_count=oversized_count,
            findings=tuple(findings),
        )


class CodeIntelligenceAssistant:
    """
    Code explanation, documentation generation, bug investigation, and PR
    review built on top of Repolytix structural analysis and optional LLM calls.
    """

    def __init__(
        self,
        llm_provider: LLMProvider | None = None,
        impact_analyzer: ImpactAnalyzer | None = None,
        health_analyzer: RepositoryHealthAnalyzer | None = None,
    ) -> None:
        self._llm = llm_provider
        self._impact = impact_analyzer or ImpactAnalyzer()
        self._health = health_analyzer or RepositoryHealthAnalyzer()

    def review_pull_request(
        self,
        dep_result: DependencyAnalysisResult,
        changed_files: Sequence[str],
        *,
        diff_text: str = "",
        chunk_result: ChunkingResult | None = None,
    ) -> PRReviewReport:
        normalized = tuple(sorted({f.replace("\\", "/") for f in changed_files}))
        impact = self._impact.analyze(dep_result, normalized)
        health = self._health.analyze(dep_result, chunk_result=chunk_result)

        changed_set = set(normalized)
        targeted_findings = tuple(
            f
            for f in health.findings
            if f.target is None
            or f.target in changed_set
            or f.target in impact.changed_targets
        )

        ai_summary: str | None = None
        if self._llm is not None:
            prompt = (
                f"Changed files: {', '.join(normalized)}\n"
                f"Blast radius: {impact.total_impacted_modules} impacted modules "
                f"(risk={impact.risk_level.value}).\n"
                f"Affected cycles: {impact.affected_cycles}\n"
                f"Diff:\n{diff_text[:4000]}\n\n"
                "Provide a concise code review focusing on risks, regressions, and test gaps."
            )
            ai_summary = self._llm.generate(
                [
                    LLMMessage(
                        role=MessageRole.SYSTEM,
                        content="You are Repolytix PR Reviewer. Be concise and grounded.",
                    ),
                    LLMMessage(role=MessageRole.USER, content=prompt),
                ]
            ).content

        return PRReviewReport(
            changed_files=normalized,
            impact=impact,
            health_findings=targeted_findings,
            ai_summary=ai_summary,
        )

    def explain_code(self, code: str, *, context: str = "") -> str:
        if self._llm is None:
            raise RuntimeError("explain_code requires a configured LLMProvider.")
        return self._llm.generate(
            [
                LLMMessage(
                    role=MessageRole.SYSTEM,
                    content="Explain the following code clearly and accurately using only provided context.",
                ),
                LLMMessage(
                    role=MessageRole.USER,
                    content=f"Context:\n{context}\n\nCode:\n{code}",
                ),
            ]
        ).content

    def generate_documentation(self, code: str, *, symbol_name: str = "") -> str:
        if self._llm is None:
            raise RuntimeError("generate_documentation requires a configured LLMProvider.")
        return self._llm.generate(
            [
                LLMMessage(
                    role=MessageRole.SYSTEM,
                    content="Generate concise, accurate developer documentation with parameters and return behavior.",
                ),
                LLMMessage(
                    role=MessageRole.USER,
                    content=f"Symbol: {symbol_name}\n\nCode:\n{code}",
                ),
            ]
        ).content

