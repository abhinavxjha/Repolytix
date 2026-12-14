from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from app.analysis import (
    DependencyAnalysisError,
    DependencyAnalyzer,
    DependencyKind,
    ResolutionStatus,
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

