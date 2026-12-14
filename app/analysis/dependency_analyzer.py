from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from app.analysis.import_resolver import PythonImportResolver, StaticManifestLoader
from app.analysis.models import (
    DependencyAnalysisError,
    DependencyAnalysisResult,
    DependencyEdge,
    DependencyGraph,
    DependencyKind,
    DependencyNode,
    DiscoveredModule,
    ModuleDiscoveryError,
    ModuleDiscoveryResult,
    ResolutionStatus,
    ResolvedImport,
    UnresolvedImport,
)
from app.analysis.module_discovery import PythonModuleDiscovery
from app.ingestion.inspector import (
    RepositoryInspectionError,
    RepositoryInspector,
    RepositoryReport,
)
from app.parsing.parser import ParserError, ParserService
from app.parsing.symbol_extractor import SymbolExtractor


class DependencyAnalyzer:
    """
    Coordinate repository inspection, parsing, symbol extraction, module
    discovery, import resolution, and dependency graph construction.

    Each Python source file is read and parsed once; extracted syntax trees and
    import statements are reused without redundant parsing.
    """

    def __init__(
        self,
        inspector: RepositoryInspector | None = None,
        parser: ParserService | None = None,
        symbol_extractor: SymbolExtractor | None = None,
        module_discovery: PythonModuleDiscovery | None = None,
        manifest_loader: StaticManifestLoader | None = None,
        import_roots: Sequence[str | Path] | None = None,
        use_installed_metadata: bool = True,
        include_stdlib_in_graph: bool = True,
        include_external_in_graph: bool = True,
        analyze_unindexed_files: bool = False,
    ) -> None:
        self._inspector = inspector or RepositoryInspector()
        self._parser = parser or ParserService()
        self._symbol_extractor = symbol_extractor or SymbolExtractor()
        self._module_discovery = module_discovery or PythonModuleDiscovery(
            import_roots=import_roots,
            inspector=self._inspector,
        )
        self._manifest_loader = manifest_loader or StaticManifestLoader()
        self._use_installed_metadata = use_installed_metadata
        self._include_stdlib_in_graph = include_stdlib_in_graph
        self._include_external_in_graph = include_external_in_graph
        self._analyze_unindexed_files = analyze_unindexed_files

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def analyze(
        self,
        repository_path: str | Path,
    ) -> DependencyAnalysisResult:
        """Inspect and analyze Python dependencies for a repository path."""
        try:
            report = self._inspector.inspect(repository_path)
        except RepositoryInspectionError as exc:
            raise DependencyAnalysisError(
                f"Failed to inspect repository: {exc}"
            ) from exc

        return self.analyze_from_report(report)

    def analyze_from_report(
        self,
        report: RepositoryReport,
    ) -> DependencyAnalysisResult:
        """Analyze Python dependencies using an existing RepositoryReport."""
        try:
            discovery = self._module_discovery.discover_from_report(report)
        except ModuleDiscoveryError as exc:
            raise DependencyAnalysisError(
                f"Module discovery failed: {exc}"
            ) from exc

        repo_root = Path(discovery.repository_root)

        try:
            external_packages = self._manifest_loader.load(repo_root)
        except Exception as exc:
            raise DependencyAnalysisError(
                f"Failed to load static packaging manifests: {exc}"
            ) from exc

        resolver = PythonImportResolver(
            external_packages=external_packages,
            use_installed_metadata=self._use_installed_metadata,
        )

        files_to_analyze, skipped_files = self._select_files_to_analyze(
            report=report,
            discovery=discovery,
        )

        all_resolved: list[ResolvedImport] = []
        all_unresolved: list[UnresolvedImport] = []
        analyzed_files: list[str] = []
        total_symbols = 0

        for rel_path in files_to_analyze:
            source_bytes = self._read_repository_file(repo_root, rel_path)

            try:
                parse_result = self._parser.parse(source_bytes, "python")
            except ParserError as exc:
                raise DependencyAnalysisError(
                    f"Failed to parse '{rel_path}': {exc}"
                ) from exc

            extraction = self._symbol_extractor.extract(parse_result)
            total_symbols += len(extraction.symbols)

            file_resolution = resolver.resolve_file_imports(
                source_file=rel_path,
                imports=extraction.imports,
                discovery=discovery,
                parse_result=parse_result,
            )
            analyzed_files.append(rel_path)
            all_resolved.extend(file_resolution.resolved_imports)
            all_unresolved.extend(file_resolution.unresolved_imports)

        sorted_resolved = tuple(
            sorted(
                all_resolved,
                key=lambda r: (
                    r.source_file,
                    r.start_line,
                    r.start_byte,
                    r.target_module,
                    r.dependency_kind.value,
                ),
            )
        )
        sorted_unresolved = tuple(
            sorted(
                all_unresolved,
                key=lambda u: (
                    u.source_file,
                    u.start_line,
                    u.start_byte,
                    u.target_module,
                    u.status.value,
                ),
            )
        )

        graph = self._build_dependency_graph(
            discovery=discovery,
            analyzed_files=analyzed_files,
            resolved_imports=sorted_resolved,
        )

        return DependencyAnalysisResult(
            repository_root=discovery.repository_root,
            module_discovery=discovery,
            resolved_imports=sorted_resolved,
            unresolved_imports=sorted_unresolved,
            external_packages=external_packages,
            graph=graph,
            analyzed_files=tuple(analyzed_files),
            skipped_files=tuple(skipped_files),
            total_symbols=total_symbols,
        )

    # --------------------------------------------------------
    # File Selection & Safe Reading
    # --------------------------------------------------------

    def _select_files_to_analyze(
        self,
        report: RepositoryReport,
        discovery: ModuleDiscoveryResult,
    ) -> tuple[list[str], list[str]]:
        python_paths = sorted(
            sf.path
            for sf in report.source_files
            if sf.language == "Python"
            or Path(sf.path).suffix.lower() in {".py", ".pyi", ".pyw"}
        )

        to_analyze: list[str] = []
        skipped: list[str] = []

        for rel_path in python_paths:
            # Primary discovered module (or stub-only module).
            if rel_path in discovery.by_path:
                to_analyze.append(rel_path)
                continue

            # Companion `.pyi` stub where a `.py` primary exists.
            if rel_path in discovery.by_stub_path:
                skipped.append(rel_path)
                continue

            # Unindexed file (e.g., outside `src/` or non-identifier path).
            if self._analyze_unindexed_files:
                to_analyze.append(rel_path)
            else:
                skipped.append(rel_path)

        return to_analyze, skipped

    @staticmethod
    def _read_repository_file(repo_root: Path, rel_path: str) -> bytes:
        candidate = repo_root / rel_path
        try:
            if candidate.is_symlink():
                raise DependencyAnalysisError(
                    f"Refusing to read symlinked file: {rel_path}"
                )
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(repo_root):
                raise DependencyAnalysisError(
                    f"File path escapes repository root: {rel_path}"
                )
            if not resolved.is_file():
                raise DependencyAnalysisError(
                    f"Source path is not a regular file: {rel_path}"
                )
            return resolved.read_bytes()
        except DependencyAnalysisError:
            raise
        except OSError as exc:
            raise DependencyAnalysisError(
                f"Unable to read source file '{rel_path}': {exc}"
            ) from exc

    # --------------------------------------------------------
    # Dependency Graph Construction
    # --------------------------------------------------------

    def _build_dependency_graph(
        self,
        discovery: ModuleDiscoveryResult,
        analyzed_files: Sequence[str],
        resolved_imports: Sequence[ResolvedImport],
    ) -> DependencyGraph:
        nodes_by_id: dict[str, DependencyNode] = {}

        # Register all discovered internal modules (preserving isolated nodes).
        for mod in discovery.modules:
            node_id = self._internal_node_id(mod)
            nodes_by_id[node_id] = DependencyNode(
                node_id=node_id,
                name=mod.module_name,
                file_path=mod.file_path,
                dependency_kind=DependencyKind.INTERNAL,
                language="python",
                is_internal=True,
                metadata=(
                    ("module_kind", mod.kind.value),
                    ("import_root", mod.import_root),
                ),
            )

        # Register unindexed analyzed files if `analyze_unindexed_files=True`.
        for rel_path in analyzed_files:
            if discovery.get_by_path(rel_path) is None:
                nodes_by_id.setdefault(
                    rel_path,
                    DependencyNode(
                        node_id=rel_path,
                        name=rel_path,
                        file_path=rel_path,
                        dependency_kind=DependencyKind.INTERNAL,
                        language="python",
                        is_internal=True,
                        metadata=(("unindexed", "true"),),
                    ),
                )

        # Aggregate resolved imports into unique directed edges.
        edge_groups: dict[
            tuple[str, str, DependencyKind, ResolutionStatus],
            list[ResolvedImport],
        ] = defaultdict(list)

        for imp in resolved_imports:
            if imp.status != ResolutionStatus.RESOLVED:
                continue

            if (
                imp.dependency_kind == DependencyKind.STANDARD_LIBRARY
                and not self._include_stdlib_in_graph
            ):
                continue

            if (
                imp.dependency_kind == DependencyKind.EXTERNAL
                and not self._include_external_in_graph
            ):
                continue

            source_id = self._source_node_id(imp.source_file, discovery)
            target_id = self._target_node_id(imp, discovery, nodes_by_id)

            if source_id not in nodes_by_id:
                nodes_by_id[source_id] = DependencyNode(
                    node_id=source_id,
                    name=imp.source_module,
                    file_path=imp.source_file,
                    dependency_kind=DependencyKind.INTERNAL,
                    language="python",
                    is_internal=True,
                )

            edge_key = (
                source_id,
                target_id,
                imp.dependency_kind,
                imp.status,
            )
            edge_groups[edge_key].append(imp)

        edges: list[DependencyEdge] = []
        adjacency_sets: dict[str, set[str]] = {
            node_id: set() for node_id in nodes_by_id
        }

        for (source_id, target_id, dep_kind, status), group_imports in sorted(
            edge_groups.items(),
            key=lambda item: (item[0][0], item[0][1], item[0][2].value),
        ):
            ordered_imports = tuple(group_imports)
            first = ordered_imports[0]
            edges.append(
                DependencyEdge(
                    source_id=source_id,
                    target_id=target_id,
                    source_file=first.source_file,
                    source_module=first.source_module,
                    target_file=first.target_file,
                    target_module=first.target_module,
                    dependency_kind=dep_kind,
                    resolution_status=status,
                    imports=ordered_imports,
                    is_self_import=(source_id == target_id),
                    language="python",
                )
            )
            adjacency_sets.setdefault(source_id, set()).add(target_id)

        sorted_nodes = tuple(
            nodes_by_id[node_id] for node_id in sorted(nodes_by_id)
        )
        sorted_adjacency = {
            node_id: tuple(sorted(adjacency_sets.get(node_id, set())))
            for node_id in sorted(nodes_by_id)
        }

        return DependencyGraph(
            nodes=sorted_nodes,
            edges=tuple(edges),
            adjacency=sorted_adjacency,
        )

    @staticmethod
    def _internal_node_id(mod: DiscoveredModule) -> str:
        if mod.is_ambiguous and mod.file_path is not None:
            return f"{mod.module_name} ({mod.file_path})"
        return mod.module_name

    def _source_node_id(
        self,
        source_file: str,
        discovery: ModuleDiscoveryResult,
    ) -> str:
        mod = discovery.get_by_path(source_file)
        if mod is not None:
            return self._internal_node_id(mod)
        return source_file

    def _target_node_id(
        self,
        imp: ResolvedImport,
        discovery: ModuleDiscoveryResult,
        nodes_by_id: dict[str, DependencyNode],
    ) -> str:
        if imp.dependency_kind == DependencyKind.INTERNAL:
            if imp.target_file is not None:
                mod = discovery.get_by_path(imp.target_file)
                if mod is not None:
                    return self._internal_node_id(mod)
            if imp.target_module in discovery.by_name:
                return self._internal_node_id(
                    discovery.by_name[imp.target_module]
                )
            return imp.target_module

        target_id = imp.target_module
        if target_id not in nodes_by_id:
            metadata = (
                (("matched_distribution", imp.matched_distribution),)
                if imp.matched_distribution
                else ()
            )
            nodes_by_id[target_id] = DependencyNode(
                node_id=target_id,
                name=imp.target_module,
                file_path=None,
                dependency_kind=imp.dependency_kind,
                language="python",
                is_internal=False,
                metadata=metadata,
            )
        return target_id

