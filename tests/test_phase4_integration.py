from __future__ import annotations

import json
import subprocess
from pathlib import Path
from unittest.mock import patch

from app.analysis import DependencyAnalyzer
from app.chunking import (
    ChunkKind,
    ChunkingConfig,
    ChunkingError,
    SemanticCodeChunker,
)
from app.ingestion.inspector import RepositoryInspector, RepositoryReport, SourceFile
from app.ingestion.repository import RepositoryManager


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def _populate_repo(root: Path) -> None:
    create_file(
        root,
        "pyproject.toml",
        '[project]\nname = "demo"\ndependencies = ["requests>=2.31", "Pillow>=10.0"]\n',
    )
    create_file(root, "setup.py", "raise RuntimeError('Must never execute!')\n")
    create_file(root, "web/app.js", "export const ok = true;\n")
    create_file(root, "app/__init__.py", "from .main import run\n")
    create_file(
        root,
        "app/main.py",
        (
            '"""Entry point."""\n'
            "import json\n"
            "import requests\n"
            "from PIL import Image\n"
            "from .service import OrderService\n"
            "\n"
            "def run():\n"
            '    """Run application."""\n'
            "    return OrderService().process(), json, requests, Image\n"
        ),
    )
    create_file(
        root,
        "app/service.py",
        (
            "class OrderService:\n"
            '    """Processes customer orders."""\n'
            "    def validate(self, order):\n"
            "        return bool(order)\n"
            "\n"
            "    def process(self):\n"
            "        return self.validate({'id': 1})\n"
        ),
    )
    create_file(
        root,
        "app/service.pyi",
        "class OrderService:\n    def process(self) -> bool: ...\n",
    )
    create_file(root, "app/types_only.pyi", "class OrderDict: ...\n")
    create_file(
        root,
        "app/broken.py",
        "import os\ndef bad(:\n    return\n",
    )


def test_full_phase1_to_phase4_pipeline_integration(tmp_path: Path):
    storage_dir = tmp_path / "storage"
    manager = RepositoryManager(storage_path=str(storage_dir))

    def fake_clone(command, **_kwargs):
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        _populate_repo(dest)
        return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

    with patch("app.ingestion.repository.subprocess.run", side_effect=fake_clone):
        repo_path = manager.clone("https://github.com/example/demo")

    inspector = RepositoryInspector()
    report = inspector.inspect(repo_path)
    dep_result = DependencyAnalyzer(
        inspector=inspector,
        use_installed_metadata=False,
    ).analyze_from_report(report)

    chunker = SemanticCodeChunker(
        config=ChunkingConfig(skip_companion_stubs=True),
        inspector=inspector,
    )
    chunk_result = chunker.chunk_from_report(report, dependency_result=dep_result)

    # JavaScript and standalone stubs are indexed. Skip companion stubs.
    assert chunk_result.chunks_for_file("web/app.js")[0].language == "javascript"
    assert "app/service.pyi" in chunk_result.skipped_files
    assert chunk_result.chunks_for_file("app/service.pyi") == ()
    assert len(chunk_result.chunks_for_file("app/types_only.pyi")) == 1

    # Syntax-error file chunks without crashing pipeline.
    assert len(chunk_result.chunks_for_file("app/broken.py")) >= 1

    # Verify dependency enrichment on `run` without altering exact `content`.
    run_chunk = chunk_result.chunks_for_symbol("run")[0]
    assert run_chunk.module_name == "app.main"
    assert run_chunk.internal_dependencies == ("app.service",)
    assert run_chunk.external_dependencies == ("pillow", "requests")
    assert run_chunk.content.startswith("def run():")
    assert "# Module: app.main" in run_chunk.embedding_text
    assert "# InternalDeps: app.service" in run_chunk.embedding_text

    # Exact byte slice matches repository source file verbatim.
    main_bytes = (repo_path / "app/main.py").read_bytes()
    assert (
        main_bytes[run_chunk.start_byte : run_chunk.end_byte].decode("utf-8")
        == run_chunk.content
    )

    # JSON serialization & determinism.
    serialized = json.dumps(chunk_result.to_dict())
    assert json.loads(serialized)["statistics"]["total_chunks"] == len(chunk_result.chunks)

    second = chunker.chunk_from_report(report, dependency_result=dep_result)
    assert chunk_result.to_dict() == second.to_dict()


def test_skip_companion_stubs_can_be_disabled(tmp_path: Path):
    create_file(tmp_path, "pkg/__init__.py", "")
    create_file(tmp_path, "pkg/client.py", "def ping():\n    return True\n")
    create_file(tmp_path, "pkg/client.pyi", "def ping() -> bool: ...\n")

    inspector = RepositoryInspector()
    report = inspector.inspect(tmp_path)
    dep_result = DependencyAnalyzer(
        inspector=inspector,
        use_installed_metadata=False,
    ).analyze_from_report(report)

    default_res = SemanticCodeChunker(inspector=inspector).chunk_from_report(
        report, dependency_result=dep_result
    )
    assert default_res.chunks_for_file("pkg/client.pyi") == ()
    assert "pkg/client.pyi" in default_res.skipped_files

    include_stubs = SemanticCodeChunker(
        config=ChunkingConfig(skip_companion_stubs=False),
        inspector=inspector,
    ).chunk_from_report(report, dependency_result=dep_result)
    assert len(include_stubs.chunks_for_file("pkg/client.pyi")) == 1


def test_deduplication_preserves_parent_child_referential_integrity(tmp_path: Path):
    dup_class = (
        "class Worker:\n"
        "    def run(self):\n"
        "        return 1\n"
    )
    create_file(tmp_path, "a.py", dup_class)
    create_file(tmp_path, "b.py", dup_class)

    result = SemanticCodeChunker(
        config=ChunkingConfig(always_emit_methods=True, deduplicate_exact=True)
    ).chunk_repository(tmp_path)

    surviving_ids = {c.chunk_id for c in result.chunks}
    assert result.statistics.deduplicated_chunks == 2
    assert len(result.chunks) == 2

    cls_chunk = next(c for c in result.chunks if c.kind == ChunkKind.CLASS)
    method_chunk = next(c for c in result.chunks if c.kind == ChunkKind.METHOD)
    assert method_chunk.parent_chunk_id in surviving_ids
    assert method_chunk.parent_chunk_id == cls_chunk.chunk_id
    assert cls_chunk.child_chunk_ids == (method_chunk.chunk_id,)


def test_empty_repository_chunking(tmp_path: Path):
    result = SemanticCodeChunker().chunk_repository(tmp_path)
    assert result.chunks == ()
    assert result.skipped_files == ()
    assert result.statistics.total_chunks == 0
    assert result.statistics.chunked_files == 0


def test_chunk_from_report_rejects_boundary_escape(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    bad_report = RepositoryReport(
        root=str(repo_dir),
        total_files=1,
        total_directories=0,
        total_size_bytes=10,
        languages={"Python": 1},
        extensions={".py": 1},
        source_files=[
            SourceFile(
                path="../outside.py",
                language="Python",
                extension=".py",
                size_bytes=10,
            )
        ],
        skipped_symlinks=0,
        skipped_large_source_files=0,
        excluded_directories=0,
    )

    with __import__("pytest").raises(ChunkingError, match="escapes repository root"):
        SemanticCodeChunker().chunk_from_report(bad_report)


def test_non_utf8_python_file_chunks_without_crashing(tmp_path: Path):
    file_path = tmp_path / "latin1.py"
    file_path.write_bytes(b"# caf\xe9\ndef greet():\n    return 'ok'\n")

    result = SemanticCodeChunker().chunk_repository(tmp_path)
    fn_chunks = result.chunks_for_symbol("greet")
    assert len(fn_chunks) == 1
    assert "return 'ok'" in fn_chunks[0].content



def test_script_imports_and_searchable_components(tmp_path):
    create_file(tmp_path, "src/App.tsx", """
        import React from 'react'
        import { title } from './lib'
        import './styles.css'
        // import 'ignored'
        export const App = () => <main>{title}</main>
    """)
    create_file(tmp_path, "src/lib/index.ts", "export { title } from '../name.js'")
    create_file(tmp_path, "src/name.ts", "export const title = 'Hello'")
    create_file(tmp_path, "main.cjs", "require('./src/App'); import('./missing')")
    result = DependencyAnalyzer().analyze(tmp_path)
    assert result.graph.adjacency["src/App.tsx"] == ("react", "src/lib/index.ts")
    assert result.graph.adjacency["src/lib/index.ts"] == ("src/name.ts",)
    assert result.graph.adjacency["main.cjs"] == ("src/App.tsx",)
    assert len(result.unresolved_imports) == 1
    chunks = SemanticCodeChunker().chunk_repository(tmp_path, dependency_result=result)
    component = next(c for c in chunks.chunks if c.symbol_name == "App")
    assert component.language == "tsx"
    assert component.internal_dependencies == ("src/lib/index.ts",)
    assert component.external_dependencies == ("react",)
