from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from app.analysis import (
    CyclicDependencyComponent,
    DependencyAnalyzer,
    DependencyKind,
    ResolutionStatus,
)
from app.ingestion.inspector import RepositoryInspector
from app.ingestion.repository import RepositoryManager
from app.parsing.parser import ParserService
from app.parsing.symbol_extractor import SymbolExtractor


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def _populate_representative_repo(target_dir: Path) -> None:
    """Create a realistic multi-package repository exercising Phase 1-3 features."""
    create_file(
        target_dir,
        "pyproject.toml",
        (
            "[project]\n"
            'name = "sample-platform"\n'
            'dependencies = ["Pillow>=10.0", "requests>=2.31"]\n'
        ),
    )
    create_file(
        target_dir,
        "setup.py",
        "raise RuntimeError('setup.py must NEVER be executed!')\n",
    )
    create_file(target_dir, "README.md", "# Sample Platform\n")
    create_file(target_dir, "frontend/index.js", "console.log('hi');\n")
    create_file(target_dir, "frontend/page.html", "<h1>Sample</h1>\n")

    create_file(target_dir, "app/__init__.py", "from .main import run\n")
    create_file(
        target_dir,
        "app/main.py",
        (
            "import importlib\n"
            "import json\n"
            "import requests\n"
            "from PIL import Image\n"
            "from .services.user_service import UserService\n"
            "from .db import connection\n"
            "from .missing_mod import Missing\n"
            "\n"
            "def run():\n"
            "    svc = importlib.import_module('app.services.auth_service')\n"
            "    dyn = importlib.import_module(dynamic_target)\n"
            "    return json, requests, Image, UserService, connection, svc, dyn\n"
        ),
    )
    create_file(target_dir, "app/services/__init__.py", "")
    create_file(
        target_dir,
        "app/services/user_service.py",
        (
            "from .auth_service import verify\n"
            "from ..db import connection\n"
            "\n"
            "class UserService:\n"
            "    def check(self):\n"
            "        return verify(), connection\n"
        ),
    )
    create_file(
        target_dir,
        "app/services/user_service.pyi",
        "class UserService:\n    def check(self) -> tuple: ...\n",
    )
    create_file(
        target_dir,
        "app/services/auth_service.py",
        (
            "from .user_service import UserService\n"
            "\n"
            "def verify():\n"
            "    return UserService\n"
        ),
    )
    create_file(target_dir, "app/services/stubs_only.pyi", "class StubOnly: ...\n")
    create_file(target_dir, "app/db/__init__.py", "")
    create_file(
        target_dir,
        "app/db/connection.py",
        "import app.db.connection\n\ndef connect():\n    return True\n",
    )
    create_file(target_dir, "app/isolated.py", "def standalone():\n    return 0\n")


# ============================================================
# 1. Full Pipeline Integration: URL -> Clone -> Graph
# ============================================================


def test_full_pipeline_from_github_url_to_dependency_graph(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    manager = RepositoryManager(storage_path=str(storage_dir))

    def fake_git_clone(command, **_kwargs):
        dest_dir = Path(command[-1])
        dest_dir.mkdir(parents=True, exist_ok=True)
        _populate_representative_repo(dest_dir)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with patch("app.ingestion.repository.subprocess.run", side_effect=fake_git_clone):
        cloned_path = manager.clone("https://github.com/example/sample-platform")

    assert cloned_path == storage_dir / "example" / "sample-platform"
    assert cloned_path.is_dir()
    # Staging directory must be cleaned up after atomic rename.
    assert not list(storage_dir.glob(".repolytix-*"))

    inspector = RepositoryInspector()
    parser = ParserService()
    extractor = SymbolExtractor()
    analyzer = DependencyAnalyzer(
        inspector=inspector,
        parser=parser,
        symbol_extractor=extractor,
        use_installed_metadata=False,
    )

    with (
        patch.object(parser, "parse", wraps=parser.parse) as parse_spy,
        patch.object(extractor, "extract", wraps=extractor.extract) as extract_spy,
    ):
        report = inspector.inspect(cloned_path)
        result = analyzer.analyze_from_report(report)

    # Analyze JavaScript alongside Python, skipping markup.
    assert "JavaScript" in report.languages
    assert "HTML" in report.languages
    assert "frontend/index.js" in result.analyzed_files
    assert "frontend/page.html" not in result.analyzed_files

    # Companion .pyi stub is skipped; stub-only .pyi module is analyzed.
    assert "app/services/user_service.py" in result.analyzed_files
    assert "app/services/user_service.pyi" in result.skipped_files
    assert "app/services/stubs_only.pyi" in result.analyzed_files

    # Single-pass guarantee: each analyzed Python file is parsed and extracted exactly once.
    assert parse_spy.call_count == len(result.analyzed_files)
    assert extract_spy.call_count == sum(path.endswith((".py", ".pyi")) for path in result.analyzed_files)

    # Verify external distribution separation (PIL -> pillow).
    pil_imports = [r for r in result.resolved_imports if r.target_module == "PIL"]
    assert len(pil_imports) == 1
    assert pil_imports[0].matched_distribution == "pillow"
    assert pil_imports[0].dependency_kind == DependencyKind.EXTERNAL

    # Verify relative imports, stdlib, dynamic internal, and unresolved imports.
    main_adj = result.graph.adjacency["app.main"]
    assert "app.db.connection" in main_adj
    assert "app.services.user_service" in main_adj
    assert "app.services.auth_service" in main_adj  # resolved dynamic import
    assert "json" in main_adj
    assert "importlib" in main_adj
    assert "requests" in main_adj
    assert "PIL" in main_adj
    assert "app.missing_mod" not in main_adj

    # Verify cycle (user_service <-> auth_service), self-import (connection), and isolated module.
    assert result.cyclic_components == (
        CyclicDependencyComponent(
            nodes=("app.services.auth_service", "app.services.user_service"),
            edges=(
                ("app.services.auth_service", "app.services.user_service"),
                ("app.services.user_service", "app.services.auth_service"),
            ),
        ),
    )
    assert result.self_imports == ("app.db.connection",)
    assert result.graph.adjacency["app.isolated"] == ()

    # Verify unresolved + non-static dynamic records and zero double-counting.
    statuses = [u.status for u in result.unresolved_imports]
    assert ResolutionStatus.UNRESOLVED in statuses
    assert ResolutionStatus.DYNAMIC in statuses
    stats = result.statistics
    assert stats is not None
    assert stats.unresolved_imports == 1
    assert stats.dynamic_imports == 1
    assert stats.cyclic_components == 1
    assert stats.self_imports == 1
    assert stats.total_import_records == (
        stats.internal_imports
        + stats.external_imports
        + stats.stdlib_imports
        + stats.unresolved_imports
        + stats.ambiguous_imports
        + stats.dynamic_imports
    )

    # Full result must serialize cleanly to JSON for future API / visualization layers.
    serialized = json.dumps(result.to_dict())
    decoded = json.loads(serialized)
    assert decoded["statistics"]["cyclic_components"] == 1
    assert decoded["self_imports"] == ["app.db.connection"]


# ============================================================
# 2. Edge Scenarios & Cross-Stage Compatibility
# ============================================================


def test_independent_modules_and_empty_repository(tmp_path: Path):
    empty_repo = tmp_path / "empty"
    empty_repo.mkdir()
    empty_res = DependencyAnalyzer(use_installed_metadata=False).analyze(empty_repo)
    assert empty_res.analyzed_files == ()
    assert empty_res.graph.nodes == ()
    assert empty_res.graph.edges == ()
    assert empty_res.cyclic_components == ()
    assert empty_res.statistics is not None
    assert empty_res.statistics.total_import_records == 0

    indep_repo = tmp_path / "independent"
    create_file(indep_repo, "one.py", "def f1():\n    return 1\n")
    create_file(indep_repo, "two.py", "def f2():\n    return 2\n")
    indep_res = DependencyAnalyzer(use_installed_metadata=False).analyze(indep_repo)
    assert {n.node_id for n in indep_res.graph.nodes} == {"one", "two"}
    assert indep_res.graph.edges == ()
    assert indep_res.total_symbols == 2


def test_syntax_errors_do_not_crash_pipeline_and_keep_valid_imports(tmp_path: Path):
    create_file(tmp_path, "helper.py", "VALUE = 10\n")
    create_file(
        tmp_path,
        "broken.py",
        (
            "import os\n"
            "import helper\n"
            "def broken(:\n"
            "    return\n"
        ),
    )

    parse_result = ParserService().parse(
        (tmp_path / "broken.py").read_bytes(),
        "python",
    )
    assert parse_result.has_syntax_errors

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)
    assert result.graph.adjacency["broken"] == ("helper", "os")


def test_ambiguous_cross_root_and_shadowed_module_integration(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py", "")
    create_file(tmp_path, "app/utils.py", "")
    create_file(tmp_path, "src/app/__init__.py", "")
    create_file(tmp_path, "src/app/utils.py", "")
    create_file(tmp_path, "services.py", "# shadowed by package\n")
    create_file(tmp_path, "services/__init__.py", "")
    create_file(
        tmp_path,
        "runner.py",
        "from app.utils import helper\nimport services\n",
    )

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)
    # Shadowed sibling module resolves cleanly to services/__init__.py.
    assert result.graph.adjacency["runner"] == ("services",)
    assert ":services" in result.module_discovery.shadowed_modules
    assert "services.py" in result.skipped_files

    # Cross-root conflict reports ambiguity with both candidates and no false edge.
    assert "app.utils" in result.module_discovery.ambiguous_modules
    amb_records = [
        r for r in result.resolved_imports if r.status == ResolutionStatus.AMBIGUOUS
    ]
    assert len(amb_records) == 1
    assert amb_records[0].candidate_files == ("app/utils.py", "src/app/utils.py")
    assert result.statistics is not None
    assert result.statistics.ambiguous_imports == 1


def test_indirect_circular_dependency_and_mixed_languages(tmp_path: Path):
    create_file(tmp_path, "a.py", "import b\n")
    create_file(tmp_path, "b.py", "import c\n")
    create_file(tmp_path, "c.py", "import a\n")
    create_file(tmp_path, "styles.css", "body { color: black; }\n")
    create_file(tmp_path, "notes.txt", "plain text\n")

    result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)
    assert result.cyclic_components == (
        CyclicDependencyComponent(
            nodes=("a", "b", "c"),
            edges=(("a", "b"), ("b", "c"), ("c", "a")),
        ),
    )
    assert result.analyzed_files == ("a.py", "b.py", "c.py", "styles.css")


def test_determinism_across_repeated_pipeline_runs(tmp_path: Path):
    _populate_representative_repo(tmp_path)
    analyzer = DependencyAnalyzer(use_installed_metadata=False)

    first = analyzer.analyze(tmp_path)
    second = analyzer.analyze(tmp_path)

    assert first.to_dict() == second.to_dict()
    assert json.dumps(first.to_dict()) == json.dumps(second.to_dict())


def test_large_python_file_respects_inspector_limit(tmp_path: Path):
    create_file(tmp_path, "small.py", "import os\n")
    create_file(tmp_path, "huge.py", "x = 1\n" * 500)

    inspector = RepositoryInspector(max_source_file_size_bytes=200)
    report = inspector.inspect(tmp_path)
    assert report.skipped_large_source_files == 1

    result = DependencyAnalyzer(
        inspector=inspector,
        use_installed_metadata=False,
    ).analyze_from_report(report)
    assert result.analyzed_files == ("small.py",)
    assert "huge" not in {n.node_id for n in result.graph.nodes}


def test_parser_extension_map_matches_inspector_for_pyi_and_pyw():
    assert ParserService.detect_language("types.pyi") == "python"
    assert ParserService.detect_language("app.pyw") == "python"
    assert RepositoryInspector.LANGUAGE_MAP[".pyi"] == "Python"
    assert RepositoryInspector.LANGUAGE_MAP[".pyw"] == "Python"

