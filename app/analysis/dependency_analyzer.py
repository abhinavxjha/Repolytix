from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Sequence

from app.analysis.import_resolver import (
    FileImportResolution,
    PythonImportResolver,
    StaticManifestLoader,
)
from app.analysis.models import (
    CyclicDependencyComponent,
    DependencyAnalysisError,
    DependencyAnalysisResult,
    DependencyEdge,
    DependencyGraph,
    DependencyKind,
    DependencyNode,
    DependencyStatistics,
    DiscoveredModule,
    ExternalPackageDependency,
    ModuleDiscoveryError,
    ModuleDiscoveryResult,
    ResolutionStatus,
    ResolvedImport,
    UnresolvedImport,
)
from app.analysis.native import ImportIndex, native_language
from app.analysis.scripts import add_scripts, resolve_script, script_language, script_symbols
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

        file_resolutions: list[FileImportResolution] = []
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
            file_resolutions.append(file_resolution)

        native = ImportIndex(report, lambda path: self._read_repository_file(repo_root, path))
        scripts = {sf.path for sf in report.source_files if script_language(sf.path)}
        if scripts:
            discovery = add_scripts(discovery, sorted(scripts))
            for path in sorted(scripts):
                source = self._read_repository_file(repo_root, path)
                try:
                    parsed = self._parser.parse(source, script_language(path))
                except ParserError as exc:
                    raise DependencyAnalysisError(f"Failed to parse '{path}': {exc}") from exc
                file_resolutions.append(resolve_script(path, parsed, native.web))
                total_symbols += len(script_symbols(parsed).symbols)
                analyzed_files.append(path)

        if native.paths:
            discovery = add_scripts(discovery, sorted(native.paths))
            for path in sorted(native.paths):
                source = self._read_repository_file(repo_root, path)
                file_resolutions.append(native.resolve(path, source, self._parser))
                analyzed_files.append(path)

        return self.analyze_from_results(
            discovery=discovery,
            file_resolutions=file_resolutions,
            external_packages=external_packages,
            analyzed_files=analyzed_files,
            skipped_files=skipped_files,
            total_symbols=total_symbols,
        )

    def analyze_from_results(
        self,
        discovery: ModuleDiscoveryResult,
        file_resolutions: Sequence[FileImportResolution],
        external_packages: Sequence[ExternalPackageDependency] = (),
        analyzed_files: Sequence[str] | None = None,
        skipped_files: Sequence[str] = (),
        total_symbols: int = 0,
    ) -> DependencyAnalysisResult:
        """
        Aggregate pre-computed discovery and import-resolution outputs into a
        complete DependencyAnalysisResult including graph, cycles, self-imports,
        and statistics.
        """
        all_resolved: list[ResolvedImport] = []
        all_unresolved: list[UnresolvedImport] = []

        for file_resolution in file_resolutions:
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
                    r.status.value,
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

        if analyzed_files is None:
            sorted_analyzed = tuple(
                sorted({res.source_file for res in file_resolutions})
            )
        else:
            sorted_analyzed = tuple(sorted(set(analyzed_files)))

        sorted_skipped = tuple(sorted(set(skipped_files)))
        unique_packages = {
            (
                dep.distribution_name,
                dep.raw_name,
                dep.specifier,
                dep.source_manifest,
            ): dep
            for dep in external_packages
        }
        sorted_packages = tuple(
            sorted(
                unique_packages.values(),
                key=lambda d: (
                    d.distribution_name,
                    d.source_manifest,
                    d.raw_name,
                    d.specifier or "",
                ),
            )
        )

        graph = self._build_dependency_graph(
            discovery=discovery,
            analyzed_files=sorted_analyzed,
            resolved_imports=sorted_resolved,
        )
        cyclic_components = self.detect_cyclic_components(graph)
        self_imports = self._collect_self_imports(graph)
        statistics = self._compute_statistics(
            discovery=discovery,
            graph=graph,
            resolved_imports=sorted_resolved,
            unresolved_imports=sorted_unresolved,
            analyzed_files=sorted_analyzed,
            skipped_files=sorted_skipped,
            cyclic_components=cyclic_components,
            self_imports=self_imports,
        )

        return DependencyAnalysisResult(
            repository_root=discovery.repository_root,
            module_discovery=discovery,
            resolved_imports=sorted_resolved,
            unresolved_imports=sorted_unresolved,
            external_packages=sorted_packages,
            graph=graph,
            analyzed_files=sorted_analyzed,
            skipped_files=sorted_skipped,
            total_symbols=total_symbols,
            cyclic_components=cyclic_components,
            self_imports=self_imports,
            statistics=statistics,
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
                language=script_language(mod.file_path or "") or native_language(mod.file_path or "") or "python",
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
                        language=script_language(rel_path) or native_language(rel_path) or "python",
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
                    language=script_language(imp.source_file) or native_language(imp.source_file) or "python",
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
                    language=script_language(first.source_file) or native_language(first.source_file) or "python",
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
                language=script_language(imp.source_file) or native_language(imp.source_file) or "python",
                is_internal=False,
                metadata=metadata,
            )
        return target_id

    # --------------------------------------------------------
    # Cycle Detection, Self-Imports & Statistics
    # --------------------------------------------------------

    @staticmethod
    def detect_cyclic_components(
        graph: DependencyGraph,
    ) -> tuple[CyclicDependencyComponent, ...]:
        """
        Identify strongly connected components (2+ nodes) in the internal
        resolved dependency graph using iterative Tarjan's algorithm.

        External, standard-library, unresolved, ambiguous, and dynamic edges are
        excluded. Direct self-loops are reported separately in `self_imports`
        unless the node also belongs to a multi-node cycle.
        """
        internal_nodes: set[str] = {
            node.node_id
            for node in graph.nodes
            if node.is_internal and node.dependency_kind == DependencyKind.INTERNAL
        }
        internal_adj: dict[str, set[str]] = {
            node_id: set() for node_id in internal_nodes
        }

        for edge in graph.edges:
            if (
                edge.dependency_kind != DependencyKind.INTERNAL
                or edge.resolution_status != ResolutionStatus.RESOLVED
                or edge.source_id == edge.target_id
            ):
                continue
            if edge.source_id in internal_nodes and edge.target_id in internal_nodes:
                internal_adj[edge.source_id].add(edge.target_id)

        sorted_adj: dict[str, list[str]] = {
            node_id: sorted(neighbors) for node_id, neighbors in internal_adj.items()
        }

        index_counter = 0
        indices: dict[str, int] = {}
        lowlink: dict[str, int] = {}
        on_stack: set[str] = set()
        tarjan_stack: list[str] = []
        sccs: list[tuple[str, ...]] = []

        for start_node in sorted(internal_nodes):
            if start_node in indices:
                continue

            indices[start_node] = index_counter
            lowlink[start_node] = index_counter
            index_counter += 1
            tarjan_stack.append(start_node)
            on_stack.add(start_node)

            # Explicit call stack frames: (node_id, next_neighbor_index)
            call_stack: list[tuple[str, int]] = [(start_node, 0)]

            while call_stack:
                node, neighbor_idx = call_stack[-1]
                neighbors = sorted_adj[node]

                if neighbor_idx < len(neighbors):
                    call_stack[-1] = (node, neighbor_idx + 1)
                    neighbor = neighbors[neighbor_idx]

                    if neighbor not in indices:
                        indices[neighbor] = index_counter
                        lowlink[neighbor] = index_counter
                        index_counter += 1
                        tarjan_stack.append(neighbor)
                        on_stack.add(neighbor)
                        call_stack.append((neighbor, 0))
                    elif neighbor in on_stack:
                        if indices[neighbor] < lowlink[node]:
                            lowlink[node] = indices[neighbor]
                else:
                    call_stack.pop()
                    if call_stack:
                        parent = call_stack[-1][0]
                        if lowlink[node] < lowlink[parent]:
                            lowlink[parent] = lowlink[node]

                    if lowlink[node] == indices[node]:
                        component: list[str] = []
                        while True:
                            member = tarjan_stack.pop()
                            on_stack.remove(member)
                            component.append(member)
                            if member == node:
                                break
                        if len(component) > 1:
                            sccs.append(tuple(sorted(component)))

        components: list[CyclicDependencyComponent] = []
        for scc_nodes in sorted(sccs):
            member_set = set(scc_nodes)
            component_edges = tuple(
                sorted(
                    (src, dst)
                    for src in scc_nodes
                    for dst in sorted_adj[src]
                    if dst in member_set
                )
            )
            components.append(
                CyclicDependencyComponent(
                    nodes=scc_nodes,
                    edges=component_edges,
                )
            )

        return tuple(components)

    @staticmethod
    def _collect_self_imports(graph: DependencyGraph) -> tuple[str, ...]:
        """Collect sorted internal node IDs with a direct resolved self-import."""
        return tuple(
            sorted(
                {
                    edge.source_id
                    for edge in graph.edges
                    if edge.is_self_import
                    and edge.dependency_kind == DependencyKind.INTERNAL
                    and edge.resolution_status == ResolutionStatus.RESOLVED
                }
            )
        )

    @staticmethod
    def _compute_statistics(
        discovery: ModuleDiscoveryResult,
        graph: DependencyGraph,
        resolved_imports: Sequence[ResolvedImport],
        unresolved_imports: Sequence[UnresolvedImport],
        analyzed_files: Sequence[str],
        skipped_files: Sequence[str],
        cyclic_components: Sequence[CyclicDependencyComponent],
        self_imports: Sequence[str],
    ) -> DependencyStatistics:
        internal_edges = 0
        external_edges = 0
        stdlib_edges = 0

        for edge in graph.edges:
            if edge.dependency_kind == DependencyKind.INTERNAL:
                internal_edges += 1
            elif edge.dependency_kind == DependencyKind.EXTERNAL:
                external_edges += 1
            elif edge.dependency_kind == DependencyKind.STANDARD_LIBRARY:
                stdlib_edges += 1

        internal_imports = 0
        external_imports = 0
        stdlib_imports = 0
        unresolved_count = 0
        ambiguous_keys: set[tuple[str, str, int, int, int]] = set()
        dynamic_keys: set[tuple[str, str, int, int, int]] = set()

        for imp in resolved_imports:
            if imp.status == ResolutionStatus.RESOLVED:
                if imp.dependency_kind == DependencyKind.INTERNAL:
                    internal_imports += 1
                elif imp.dependency_kind == DependencyKind.EXTERNAL:
                    external_imports += 1
                elif imp.dependency_kind == DependencyKind.STANDARD_LIBRARY:
                    stdlib_imports += 1
            elif imp.status == ResolutionStatus.AMBIGUOUS:
                ambiguous_keys.add(
                    (
                        imp.source_file,
                        imp.target_module,
                        imp.start_line,
                        imp.start_byte,
                        imp.end_byte,
                    )
                )
            elif imp.status == ResolutionStatus.DYNAMIC:
                dynamic_keys.add(
                    (
                        imp.source_file,
                        imp.target_module,
                        imp.start_line,
                        imp.start_byte,
                        imp.end_byte,
                    )
                )

        for unres in unresolved_imports:
            if unres.status == ResolutionStatus.AMBIGUOUS:
                ambiguous_keys.add(
                    (
                        unres.source_file,
                        unres.target_module,
                        unres.start_line,
                        unres.start_byte,
                        unres.end_byte,
                    )
                )
            elif unres.status == ResolutionStatus.DYNAMIC:
                dynamic_keys.add(
                    (
                        unres.source_file,
                        unres.target_module,
                        unres.start_line,
                        unres.start_byte,
                        unres.end_byte,
                    )
                )
            elif unres.status == ResolutionStatus.UNRESOLVED:
                unresolved_count += 1

        ambiguous_count = len(ambiguous_keys)
        dynamic_count = len(dynamic_keys)
        total_import_records = (
            internal_imports
            + external_imports
            + stdlib_imports
            + unresolved_count
            + ambiguous_count
            + dynamic_count
        )

        return DependencyStatistics(
            analyzed_files=len(analyzed_files),
            skipped_files=len(skipped_files),
            discovered_modules=len(discovery.modules),
            graph_nodes=len(graph.nodes),
            graph_edges=len(graph.edges),
            internal_edges=internal_edges,
            external_edges=external_edges,
            stdlib_edges=stdlib_edges,
            total_import_records=total_import_records,
            internal_imports=internal_imports,
            external_imports=external_imports,
            stdlib_imports=stdlib_imports,
            unresolved_imports=unresolved_count,
            ambiguous_imports=ambiguous_count,
            dynamic_imports=dynamic_count,
            cyclic_components=len(cyclic_components),
            self_imports=len(self_imports),
        )

