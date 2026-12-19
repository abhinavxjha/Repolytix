from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from app.analysis import (
    CyclicDependencyComponent,
    DependencyAnalysisError,
    DependencyAnalyzer,
    DependencyEdge,
    DependencyGraph,
    DependencyKind,
    DependencyNode,
    FileImportResolution,
    ImportedSymbol,
    ModuleDiscoveryResult,
    ResolutionStatus,
    ResolvedImport,
    UnresolvedImport,
)
from app.parsing.parser import ParserService
from app.parsing.symbol_extractor import SymbolExtractor


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ============================================================
# 1. Dependency Analysis & Graph Structure Tests
# ============================================================


def test_single_dependency_and_direction(tmp_path: Path):
    create_file(tmp_path, "main.py", "import helper\n")
    create_file(tmp_path, "helper.py", "VALUE = 42\n")

    analyzer = DependencyAnalyzer(use_installed_metadata=False)
    result = analyzer.analyze(tmp_path)

    assert result.analyzed_files == ("helper.py", "main.py")
    assert result.unresolved_imports == ()
    assert len(result.graph.edges) == 1

    edge = result.graph.edges[0]
    assert edge.source_id == "main"
    assert edge.target_id == "helper"
    assert edge.source_file == "main.py"
    assert edge.target_file == "helper.py"
    assert edge.dependency_kind == DependencyKind.INTERNAL
    assert not edge.is_self_import
    assert result.graph.adjacency == {
        "helper": (),
        "main": ("helper",),
    }


def test_multiple_dependencies_and_source_positions(tmp_path: Path):
    create_file(tmp_path, "pyproject.toml", '[project]\ndependencies = ["requests>=2.31"]\n')
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/user_service.py", "class UserService:\n    pass\n")
    create_file(tmp_path, "app/connection.py", "def connect():\n    pass\n")
    create_file(
        tmp_path,
        "app/main.py",
        (
            "import os\n"
            "import requests\n"
            "from .user_service import UserService\n"
            "from app.connection import connect\n"
        ),
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.graph.adjacency["app.main"] == (
        "app.connection",
        "app.user_service",
        "os",
        "requests",
    )

    by_target = {imp.target_module: imp for imp in result.resolved_imports}
    assert by_target["os"].start_line == 1
    assert by_target["requests"].start_line == 2
    assert by_target["app.user_service"].start_line == 3
    assert by_target["app.connection"].start_line == 4
    assert all(imp.start_byte < imp.end_byte for imp in result.resolved_imports)


def test_multiple_and_duplicate_imports_aggregate_into_single_edge(tmp_path: Path):
    create_file(tmp_path, "service.py", "def a():\n    pass\ndef b():\n    pass\n")
    create_file(
        tmp_path,
        "main.py",
        (
            "from service import a\n"
            "from service import b\n"
            "from service import a\n"
        ),
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert len(result.resolved_imports) == 3
    assert len(result.graph.edges) == 1

    edge = result.graph.edges[0]
    assert edge.source_id == "main"
    assert edge.target_id == "service"
    assert len(edge.imports) == 3
    assert [imp.start_line for imp in edge.imports] == [1, 2, 3]


def test_cyclic_dependencies_and_self_import(tmp_path: Path):
    create_file(tmp_path, "a.py", "import b\nimport a\n")
    create_file(tmp_path, "b.py", "import a\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.graph.adjacency == {
        "a": ("a", "b"),
        "b": ("a",),
    }

    self_edges = [e for e in result.graph.edges if e.is_self_import]
    assert len(self_edges) == 1
    assert self_edges[0].source_id == "a"
    assert self_edges[0].target_id == "a"


def test_isolated_modules_preserved_in_graph(tmp_path: Path):
    create_file(tmp_path, "connected_a.py", "import connected_b\n")
    create_file(tmp_path, "connected_b.py", "")
    create_file(tmp_path, "isolated.py", "def standalone():\n    return 1\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    node_ids = {node.node_id for node in result.graph.nodes}
    assert node_ids == {"connected_a", "connected_b", "isolated"}
    assert result.graph.adjacency["isolated"] == ()


def test_unresolved_dependencies_recorded_without_false_edges(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(
        tmp_path,
        "app/main.py",
        (
            "from app.missing import MissingClass\n"
            "import unknown_external_lib\n"
            "import importlib\n"
            "mod = importlib.import_module(dynamic_name)\n"
        ),
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert len(result.unresolved_imports) == 3
    statuses = [u.status for u in result.unresolved_imports]
    assert statuses == [
        ResolutionStatus.UNRESOLVED,
        ResolutionStatus.UNRESOLVED,
        ResolutionStatus.DYNAMIC,
    ]
    # Only `importlib` (stdlib) resolved to a concrete graph edge.
    assert result.graph.adjacency["app.main"] == ("importlib",)


def test_repository_with_no_imports(tmp_path: Path):
    create_file(tmp_path, "alpha.py", "x = 1\n")
    create_file(tmp_path, "beta.py", "def run():\n    return 2\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.resolved_imports == ()
    assert result.unresolved_imports == ()
    assert result.graph.edges == ()
    assert {n.node_id for n in result.graph.nodes} == {"alpha", "beta"}
    assert result.total_symbols == 1


def test_repository_with_no_python_files(tmp_path: Path):
    create_file(tmp_path, "README.md", "# Docs\n")
    create_file(tmp_path, "index.html", "<h1>Hi</h1>\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.analyzed_files == ()
    assert result.resolved_imports == ()
    assert result.unresolved_imports == ()
    assert result.graph.nodes == ()
    assert result.graph.edges == ()
    assert result.graph.adjacency == {}


def test_internal_only_graph_option(tmp_path: Path):
    create_file(tmp_path, "pyproject.toml", '[project]\ndependencies = ["requests"]\n')
    create_file(tmp_path, "helper.py", "")
    create_file(tmp_path, "main.py", "import os\nimport requests\nimport helper\n")

    analyzer = DependencyAnalyzer(
        use_installed_metadata=False,
        include_stdlib_in_graph=False,
        include_external_in_graph=False,
    )
    result = analyzer.analyze(tmp_path)

    assert len(result.resolved_imports) == 3
    assert {n.node_id for n in result.graph.nodes} == {"helper", "main"}
    assert len(result.graph.edges) == 1
    assert result.graph.edges[0].target_id == "helper"


# ============================================================
# 2. End-to-End Integration & Single-Pass Pipeline Tests
# ============================================================


def test_end_to_end_pipeline_single_pass_no_duplicate_parsing(tmp_path: Path):
    create_file(
        tmp_path,
        "pyproject.toml",
        '[project]\nname = "demo"\ndependencies = ["Pillow>=10.0"]\n',
    )
    create_file(
        tmp_path,
        "setup.py",
        "raise RuntimeError('Must never execute setup.py')\n",
    )
    create_file(tmp_path, "src/demo/__init__.py", "from .service import Service\n")
    create_file(
        tmp_path,
        "src/demo/service.py",
        (
            "from PIL import Image\n"
            "import json\n"
            "class Service:\n"
            "    def run(self):\n"
            "        return Image, json\n"
        ),
    )
    create_file(tmp_path, "src/demo/service.pyi", "class Service:\n    def run(self) -> tuple: ...\n")
    create_file(
        tmp_path,
        "src/demo/cli.py",
        (
            "import importlib\n"
            "def main():\n"
            "    svc = importlib.import_module('demo.service')\n"
            "    return svc\n"
        ),
    )

    parser = ParserService()
    extractor = SymbolExtractor()
    analyzer = DependencyAnalyzer(
        parser=parser,
        symbol_extractor=extractor,
        use_installed_metadata=False,
    )

    with (
        patch.object(parser, "parse", wraps=parser.parse) as parse_spy,
        patch.object(extractor, "extract", wraps=extractor.extract) as extract_spy,
    ):
        result = analyzer.analyze(tmp_path)

    # 3 primary Python modules under src/ (service.pyi companion stub & setup.py skipped).
    assert result.analyzed_files == (
        "src/demo/__init__.py",
        "src/demo/cli.py",
        "src/demo/service.py",
    )
    assert result.skipped_files == ("setup.py", "src/demo/service.pyi")
    assert parse_spy.call_count == 3
    assert extract_spy.call_count == 3
    assert result.total_symbols == 3  # Service, Service.run, main
    assert result.unresolved_imports == ()

    # Verify PIL -> pillow separation and internal dynamic import resolution.
    pil_records = [r for r in result.resolved_imports if r.target_module == "PIL"]
    assert len(pil_records) == 1
    assert pil_records[0].matched_distribution == "pillow"
    assert pil_records[0].dependency_kind == DependencyKind.EXTERNAL

    assert "demo.service" in result.graph.adjacency["demo.cli"]
    assert "demo.service" in result.graph.adjacency["demo"]


def test_determinism_and_error_handling(tmp_path: Path):
    create_file(tmp_path, "b.py", "import a\n")
    create_file(tmp_path, "a.py", "")

    analyzer = DependencyAnalyzer(use_installed_metadata=False)
    first = analyzer.analyze(tmp_path)
    second = analyzer.analyze(tmp_path)

    assert first.to_dict() == second.to_dict()

    with pytest.raises(DependencyAnalysisError):
        analyzer.analyze(tmp_path / "missing_repo")


# ============================================================
# 3. Circular Dependencies, Self-Imports & Statistics Tests
# ============================================================


def test_two_module_circular_dependency_reported_as_single_scc(tmp_path: Path):
    create_file(tmp_path, "a.py", "import b\n")
    create_file(tmp_path, "b.py", "import a\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.cyclic_components == (
        CyclicDependencyComponent(
            nodes=("a", "b"),
            edges=(("a", "b"), ("b", "a")),
        ),
    )
    assert result.self_imports == ()
    assert result.statistics is not None
    assert result.statistics.cyclic_components == 1
    assert result.statistics.self_imports == 0


def test_three_module_cycle_excludes_non_cycle_entry_node(tmp_path: Path):
    create_file(tmp_path, "entry.py", "import a\n")
    create_file(tmp_path, "a.py", "import b\n")
    create_file(tmp_path, "b.py", "import c\n")
    create_file(tmp_path, "c.py", "import a\n")
    create_file(tmp_path, "leaf.py", "")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.cyclic_components == (
        CyclicDependencyComponent(
            nodes=("a", "b", "c"),
            edges=(("a", "b"), ("b", "c"), ("c", "a")),
        ),
    )
    assert result.statistics is not None
    assert result.statistics.cyclic_components == 1
    assert result.statistics.discovered_modules == 5
    assert result.statistics.internal_edges == 4


def test_multiple_disconnected_cycles_and_standalone_self_loop(tmp_path: Path):
    # Component 1: x <-> y
    create_file(tmp_path, "x.py", "import y\n")
    create_file(tmp_path, "y.py", "import x\n")
    # Component 2: p -> q -> r -> p (with self-loop on p)
    create_file(tmp_path, "p.py", "import q\nimport p\n")
    create_file(tmp_path, "q.py", "import r\n")
    create_file(tmp_path, "r.py", "import p\n")
    # Standalone self-loop (not a multi-node SCC)
    create_file(tmp_path, "solo.py", "import solo\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.cyclic_components == (
        CyclicDependencyComponent(
            nodes=("p", "q", "r"),
            edges=(("p", "q"), ("q", "r"), ("r", "p")),
        ),
        CyclicDependencyComponent(
            nodes=("x", "y"),
            edges=(("x", "y"), ("y", "x")),
        ),
    )
    assert result.self_imports == ("p", "solo")
    assert result.statistics is not None
    assert result.statistics.cyclic_components == 2
    assert result.statistics.self_imports == 2


def test_similarly_named_modules_in_distinct_packages_not_confused_as_self_import(
    tmp_path: Path,
):
    create_file(tmp_path, "pkg_a/__init__.py")
    create_file(tmp_path, "pkg_a/utils.py", "from pkg_b import utils\n")
    create_file(tmp_path, "pkg_b/__init__.py")
    create_file(tmp_path, "pkg_b/utils.py", "from . import utils\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    assert result.self_imports == ("pkg_b.utils",)
    assert result.cyclic_components == ()


def test_external_stdlib_and_unresolved_excluded_from_cycle_detection():
    graph = DependencyGraph(
        nodes=(
            DependencyNode("app", "app", "app.py", DependencyKind.INTERNAL, "python", True),
            DependencyNode("requests", "requests", None, DependencyKind.EXTERNAL, "python", False),
            DependencyNode("json", "json", None, DependencyKind.STANDARD_LIBRARY, "python", False),
        ),
        edges=(
            DependencyEdge(
                source_id="app",
                target_id="requests",
                source_file="app.py",
                source_module="app",
                target_file=None,
                target_module="requests",
                dependency_kind=DependencyKind.EXTERNAL,
                resolution_status=ResolutionStatus.RESOLVED,
                imports=(),
            ),
            DependencyEdge(
                source_id="requests",
                target_id="app",
                source_file="requests",
                source_module="requests",
                target_file="app.py",
                target_module="app",
                dependency_kind=DependencyKind.EXTERNAL,
                resolution_status=ResolutionStatus.RESOLVED,
                imports=(),
            ),
            DependencyEdge(
                source_id="app",
                target_id="json",
                source_file="app.py",
                source_module="app",
                target_file=None,
                target_module="json",
                dependency_kind=DependencyKind.STANDARD_LIBRARY,
                resolution_status=ResolutionStatus.RESOLVED,
                imports=(),
            ),
            DependencyEdge(
                source_id="json",
                target_id="app",
                source_file="json",
                source_module="json",
                target_file="app.py",
                target_module="app",
                dependency_kind=DependencyKind.STANDARD_LIBRARY,
                resolution_status=ResolutionStatus.RESOLVED,
                imports=(),
            ),
        ),
        adjacency={"app": ("json", "requests"), "json": ("app",), "requests": ("app",)},
    )

    assert DependencyAnalyzer.detect_cyclic_components(graph) == ()


def test_ambiguous_imports_and_statistics_do_not_double_count(tmp_path: Path):
    create_file(tmp_path, "pyproject.toml", '[project]\ndependencies = ["requests>=2.31"]\n')
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/utils.py")
    create_file(tmp_path, "src/app/__init__.py")
    create_file(tmp_path, "src/app/utils.py")
    create_file(
        tmp_path,
        "runner.py",
        (
            "import os\n"
            "import requests\n"
            "from app.utils import helper\n"
            "import nonexistent_pkg\n"
            "import importlib\n"
            "mod = importlib.import_module(target_name)\n"
        ),
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)

    # Ambiguous import must not create a false graph edge.
    assert result.graph.adjacency["runner"] == ("importlib", "os", "requests")

    ambiguous_records = [
        r for r in result.resolved_imports if r.status == ResolutionStatus.AMBIGUOUS
    ]
    assert len(ambiguous_records) == 1
    assert ambiguous_records[0].candidate_files == ("app/utils.py", "src/app/utils.py")

    stats = result.statistics
    assert stats is not None
    assert stats.analyzed_files == 5
    assert stats.skipped_files == 0
    assert stats.graph_edges == 3
    assert stats.internal_edges == 0
    assert stats.stdlib_edges == 2
    assert stats.external_edges == 1
    # Individual import records (each counted exactly once):
    # os (stdlib), importlib (stdlib), requests (external),
    # app.utils (ambiguous), nonexistent_pkg (unresolved), <dynamic> (dynamic)
    assert stats.stdlib_imports == 2
    assert stats.external_imports == 1
    assert stats.internal_imports == 0
    assert stats.ambiguous_imports == 1
    assert stats.unresolved_imports == 1
    assert stats.dynamic_imports == 1
    assert stats.total_import_records == 6


def test_analyze_from_results_with_empty_and_partial_inputs(tmp_path: Path):
    empty_discovery = ModuleDiscoveryResult(
        repository_root=str(tmp_path),
        import_roots=(),
        modules=(),
        by_name={},
        by_path={},
    )
    analyzer = DependencyAnalyzer(use_installed_metadata=False)

    empty_result = analyzer.analyze_from_results(
        discovery=empty_discovery,
        file_resolutions=(),
    )
    assert empty_result.graph.nodes == ()
    assert empty_result.graph.edges == ()
    assert empty_result.cyclic_components == ()
    assert empty_result.self_imports == ()
    assert empty_result.statistics is not None
    assert empty_result.statistics.total_import_records == 0

    partial_res = FileImportResolution(
        source_file="orphan.py",
        source_module="orphan",
        parsed_imports=(),
        resolved_imports=(
            ResolvedImport(
                source_file="orphan.py",
                source_module="orphan",
                target_module="json",
                target_file=None,
                dependency_kind=DependencyKind.STANDARD_LIBRARY,
                status=ResolutionStatus.RESOLVED,
                statement="import json",
                imported_symbols=(ImportedSymbol("json"),),
                relative_level=0,
                start_line=1,
                end_line=1,
                start_byte=0,
                end_byte=11,
            ),
        ),
        unresolved_imports=(
            UnresolvedImport(
                source_file="orphan.py",
                source_module="orphan",
                target_module="missing",
                statement="import missing",
                relative_level=0,
                reason="Not found.",
                status=ResolutionStatus.UNRESOLVED,
                start_line=2,
                end_line=2,
                start_byte=12,
                end_byte=26,
            ),
        ),
    )

    partial_result = analyzer.analyze_from_results(
        discovery=empty_discovery,
        file_resolutions=[partial_res],
    )
    assert partial_result.analyzed_files == ("orphan.py",)
    assert {n.node_id for n in partial_result.graph.nodes} == {"json", "orphan.py"}
    assert partial_result.statistics is not None
    assert partial_result.statistics.stdlib_imports == 1
    assert partial_result.statistics.unresolved_imports == 1
    assert partial_result.statistics.total_import_records == 2


def test_large_dependency_graph_iterative_tarjan_avoids_recursion_limit():
    node_count = 1500
    nodes = tuple(
        DependencyNode(
            node_id=f"m{i:04d}",
            name=f"m{i:04d}",
            file_path=f"m{i:04d}.py",
            dependency_kind=DependencyKind.INTERNAL,
            language="python",
            is_internal=True,
        )
        for i in range(node_count)
    )
    edges = tuple(
        DependencyEdge(
            source_id=f"m{i:04d}",
            target_id=f"m{(i + 1) % node_count:04d}",
            source_file=f"m{i:04d}.py",
            source_module=f"m{i:04d}",
            target_file=f"m{(i + 1) % node_count:04d}.py",
            target_module=f"m{(i + 1) % node_count:04d}",
            dependency_kind=DependencyKind.INTERNAL,
            resolution_status=ResolutionStatus.RESOLVED,
            imports=(),
        )
        for i in range(node_count)
    )
    adjacency = {f"m{i:04d}": (f"m{(i + 1) % node_count:04d}",) for i in range(node_count)}
    graph = DependencyGraph(nodes=nodes, edges=edges, adjacency=adjacency)

    sccs = DependencyAnalyzer.detect_cyclic_components(graph)

    assert len(sccs) == 1
    assert len(sccs[0].nodes) == node_count
    assert len(sccs[0].edges) == node_count


def test_analyze_from_results_deduplicates_external_packages(tmp_path: Path):
    from app.analysis import ExternalPackageDependency

    empty_discovery = ModuleDiscoveryResult(
        repository_root=str(tmp_path),
        import_roots=(),
        modules=(),
        by_name={},
        by_path={},
    )
    dup = ExternalPackageDependency(
        distribution_name="requests",
        raw_name="requests",
        specifier=">=2.31",
        source_manifest="pyproject.toml",
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze_from_results(
        discovery=empty_discovery,
        file_resolutions=(),
        external_packages=[dup, dup],
    )

    assert result.external_packages == (dup,)

