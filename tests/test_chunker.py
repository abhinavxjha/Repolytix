from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from app.analysis import DependencyAnalyzer
from app.chunking import (
    ChunkKind,
    ChunkingConfig,
    ChunkingError,
    SemanticCodeChunker,
)
from app.parsing.parser import ParserService
from app.parsing.symbol_extractor import SymbolExtractor


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def chunk_single_source(
    source: str | bytes,
    file_path: str = "module.py",
    config: ChunkingConfig | None = None,
    **kwargs,
):
    parser = ParserService()
    extractor = SymbolExtractor()
    parse_result = parser.parse(source, "python")
    extraction = extractor.extract(parse_result)
    chunker = SemanticCodeChunker(config=config, parser=parser, symbol_extractor=extractor)
    return chunker.chunk_file(
        file_path=file_path,
        source=source,
        language="python",
        parse_result=parse_result,
        extraction=extraction,
        **kwargs,
    )


# ============================================================
# 1. Function, Class & Module-Level Chunking
# ============================================================


def test_function_and_module_header_chunking():
    source = (
        '"""Utility helpers."""\n'
        "import os\n"
        "\n"
        "@staticmethod\n"
        "def greet(name: str) -> str:\n"
        '    """Return a greeting."""\n'
        '    return f"Hello, {name}"\n'
        "\n"
        'DEFAULT_NAME = "world"\n'
    )

    chunks = chunk_single_source(source, file_path="app/utils.py")

    assert [c.kind for c in chunks] == [
        ChunkKind.MODULE_HEADER,
        ChunkKind.FUNCTION,
        ChunkKind.MODULE_CODE,
    ]

    header, fn_chunk, tail = chunks
    assert "import os" in header.content
    assert header.start_line == 1

    assert fn_chunk.symbol_name == "greet"
    assert fn_chunk.qualified_name == "greet"
    assert fn_chunk.signature == "def greet(name: str) -> str:"
    assert fn_chunk.decorators == ("@staticmethod",)
    assert fn_chunk.docstring == '"""Return a greeting."""'
    assert fn_chunk.content.startswith("@staticmethod\ndef greet")
    assert fn_chunk.start_line == 4
    assert fn_chunk.end_line == 7
    assert "# File: app/utils.py" in fn_chunk.embedding_text
    assert "# Symbol: greet" in fn_chunk.embedding_text

    assert tail.content == 'DEFAULT_NAME = "world"'


def test_small_class_kept_intact_and_optional_always_emit_methods():
    source = (
        "class User:\n"
        '    """Represents a user."""\n'
        "    def __init__(self, name: str):\n"
        "        self.name = name\n"
        "\n"
        "    def label(self) -> str:\n"
        "        return self.name.upper()\n"
    )

    default_chunks = chunk_single_source(source)
    assert len(default_chunks) == 1
    assert default_chunks[0].kind == ChunkKind.CLASS
    assert default_chunks[0].qualified_name == "User"

    with_methods = chunk_single_source(
        source,
        config=ChunkingConfig(always_emit_methods=True),
    )
    assert [c.kind for c in with_methods] == [
        ChunkKind.CLASS,
        ChunkKind.METHOD,
        ChunkKind.METHOD,
    ]
    cls_chunk, init_chunk, label_chunk = with_methods
    assert init_chunk.parent_chunk_id == cls_chunk.chunk_id
    assert init_chunk.parent_symbol == "User"
    assert init_chunk.enclosing_signature == "class User:"
    assert label_chunk.qualified_name == "User.label"


def test_large_class_emits_summary_and_method_chunks():
    method_body = "\n".join(f"        x{i} = {i} * 2" for i in range(15))
    source = (
        "class Service:\n"
        '    """Large service class."""\n'
        "    def alpha(self):\n"
        f"{method_body}\n"
        "        return x0\n"
        "\n"
        "    def beta(self):\n"
        f"{method_body}\n"
        "        return x1\n"
    )

    config = ChunkingConfig(max_chunk_chars=350, overlap_lines=1)
    chunks = chunk_single_source(source, config=config)

    summary = next(c for c in chunks if c.kind == ChunkKind.CLASS_SUMMARY)
    methods = [c for c in chunks if c.kind == ChunkKind.METHOD]

    assert summary.qualified_name == "Service"
    assert "class Service:" in summary.content
    assert "def alpha(self):" in summary.content
    assert "def beta(self):" in summary.content
    assert len(methods) == 2
    assert {m.qualified_name for m in methods} == {"Service.alpha", "Service.beta"}
    assert all(m.parent_chunk_id == summary.chunk_id for m in methods)
    assert all(m.enclosing_signature == "class Service:" for m in methods)


def test_nested_class_inside_large_class():
    source = (
        "class Outer:\n"
        "    class Inner:\n"
        "        def compute(self):\n"
        "            return 42\n"
        "\n"
        "    def filler(self):\n"
        + "\n".join(f"        val_{i} = {i}" for i in range(15))
        + "\n        return val_0\n"
    )

    chunks = chunk_single_source(source, config=ChunkingConfig(max_chunk_chars=220))

    kinds_by_name = {c.qualified_name: c.kind for c in chunks}
    assert kinds_by_name["Outer"] == ChunkKind.CLASS_SUMMARY
    assert kinds_by_name["Outer.Inner"] == ChunkKind.CLASS
    assert kinds_by_name["Outer.filler"] == ChunkKind.METHOD


# ============================================================
# 2. Large Symbol Splitting & Boundary Edge Cases
# ============================================================


def test_large_function_splits_on_statement_boundaries_with_context():
    statements = "\n".join(
        f"    step_{i} = 'value_{i}_padding_text'" for i in range(25)
    )
    source = (
        "def pipeline():\n"
        '    """Execute many steps."""\n'
        f"{statements}\n"
        "    return step_0\n"
    )

    config = ChunkingConfig(max_chunk_chars=260, overlap_lines=2)
    chunks = chunk_single_source(source, config=config)

    assert len(chunks) >= 3
    assert all(c.kind == ChunkKind.FUNCTION for c in chunks)
    assert all(c.is_partial for c in chunks)
    assert [c.part_index for c in chunks] == list(range(1, len(chunks) + 1))
    assert all(c.total_parts == len(chunks) for c in chunks)
    assert all(c.char_count <= config.max_chunk_chars for c in chunks)
    # Subsequent parts preserve the function signature in embedding_text.
    assert "# Signature: def pipeline():" in chunks[1].embedding_text
    assert f"# Part: 2/{len(chunks)}" in chunks[1].embedding_text
    assert chunks[0].docstring == '"""Execute many steps."""'
    assert chunks[1].docstring is None


def test_oversized_single_line_splits_safely_with_unicode():
    huge_literal = "🚀" * 120
    source = f'DATA = "{huge_literal}"\n'

    config = ChunkingConfig(max_chunk_chars=80, overlap_lines=0)
    chunks = chunk_single_source(source, config=config)

    assert len(chunks) >= 2
    assert all(c.char_count <= config.max_chunk_chars for c in chunks)
    rejoined = "".join(c.content for c in chunks)
    assert rejoined == source.strip()


def test_file_without_symbols_and_empty_file():
    assert chunk_single_source("") == ()
    assert chunk_single_source("   \n\t\n") == ()

    constants_only = "HOST = 'localhost'\nPORT = 8080\nDEBUG = False\n"
    chunks = chunk_single_source(constants_only)
    assert len(chunks) == 1
    assert chunks[0].kind == ChunkKind.MODULE_HEADER
    assert chunks[0].content == constants_only.strip()


def test_unicode_and_crlf_line_and_byte_accuracy():
    source = "# café résumé\r\ndef greet():\r\n    return 'héllo'\r\n"
    chunks = chunk_single_source(source)

    fn_chunk = next(c for c in chunks if c.kind == ChunkKind.FUNCTION)
    source_bytes = source.encode("utf-8")
    assert source_bytes[fn_chunk.start_byte : fn_chunk.end_byte].decode("utf-8") == fn_chunk.content
    assert fn_chunk.start_line == 2
    assert fn_chunk.end_line == 3


# ============================================================
# 3. Repository Integration, Dependency Enrichment & Deduplication
# ============================================================


def test_repository_chunking_with_dependency_context_and_single_pass(tmp_path: Path):
    create_file(tmp_path, "pyproject.toml", '[project]\ndependencies = ["requests"]\n')
    create_file(tmp_path, "app/__init__.py", "")
    create_file(tmp_path, "app/helper.py", "def help_me():\n    return 1\n")
    create_file(
        tmp_path,
        "app/main.py",
        (
            "import requests\n"
            "from app.helper import help_me\n"
            "\n"
            "def run():\n"
            "    return help_me(), requests\n"
        ),
    )
    create_file(tmp_path, "index.html", "<h1>Ignore non-python</h1>\n")

    dep_result = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)
    parser = ParserService()
    extractor = SymbolExtractor()
    chunker = SemanticCodeChunker(parser=parser, symbol_extractor=extractor)

    with (
        patch.object(parser, "parse", wraps=parser.parse) as parse_spy,
        patch.object(extractor, "extract", wraps=extractor.extract) as extract_spy,
    ):
        result = chunker.chunk_repository(tmp_path, dependency_result=dep_result)

    assert parse_spy.call_count == 3
    assert extract_spy.call_count == 3
    assert result.skipped_files == ("index.html",)

    run_chunks = result.chunks_for_symbol("run")
    assert len(run_chunks) == 1
    run_chunk = run_chunks[0]
    assert run_chunk.module_name == "app.main"
    assert run_chunk.internal_dependencies == ("app.helper",)
    assert run_chunk.external_dependencies == ("requests",)
    assert "# Module: app.main" in run_chunk.embedding_text
    assert "# InternalDeps: app.helper" in run_chunk.embedding_text


def test_exact_content_deduplication_modes(tmp_path: Path):
    duplicate_fn = "def same():\n    return 123\n"
    create_file(tmp_path, "a.py", duplicate_fn)
    create_file(tmp_path, "b.py", duplicate_fn)

    keep_all = SemanticCodeChunker(
        config=ChunkingConfig(deduplicate_exact=False)
    ).chunk_repository(tmp_path)
    assert len(keep_all.chunks) == 2
    assert keep_all.chunks[0].duplicate_of is None
    assert keep_all.chunks[1].duplicate_of == keep_all.chunks[0].chunk_id
    assert keep_all.statistics.deduplicated_chunks == 0

    deduped = SemanticCodeChunker(
        config=ChunkingConfig(deduplicate_exact=True)
    ).chunk_repository(tmp_path)
    assert len(deduped.chunks) == 1
    assert deduped.chunks[0].file_path == "a.py"
    assert deduped.statistics.deduplicated_chunks == 1


def test_determinism_serialization_and_error_handling(tmp_path: Path):
    create_file(tmp_path, "z.py", "def z():\n    return 1\n")
    create_file(tmp_path, "a.py", "def a():\n    return 2\n")

    chunker = SemanticCodeChunker()
    first = chunker.chunk_repository(tmp_path)
    second = chunker.chunk_repository(tmp_path)

    assert first.to_dict() == second.to_dict()
    assert [c.file_path for c in first.chunks] == ["a.py", "z.py"]

    with pytest.raises(ValueError):
        ChunkingConfig(max_chunk_chars=0)
    with pytest.raises(ValueError):
        ChunkingConfig(max_chunk_chars=100, min_chunk_chars=200)
    with pytest.raises(ValueError):
        ChunkingConfig(overlap_lines=-1)
    with pytest.raises(ChunkingError):
        chunker.chunk_repository(tmp_path / "missing_repo")


# ============================================================
# 4. Decorated Splits, Nested Helpers, Paragraphs & Links
# ============================================================


def test_decorated_large_function_splits_on_tree_sitter_statements():
    multiline_stmt = (
        "    result = {\n"
        '        "alpha": "value_one",\n'
        '        "beta": "value_two",\n'
        "    }\n"
    )
    source = (
        "@cached\n"
        "@traced\n"
        "def compute():\n"
        + multiline_stmt
        + multiline_stmt
        + multiline_stmt
        + "    return result\n"
    )

    chunks = chunk_single_source(
        source,
        config=ChunkingConfig(max_chunk_chars=160, overlap_lines=0),
    )

    assert len(chunks) >= 2
    assert all(c.is_partial for c in chunks)
    assert chunks[0].decorators == ("@cached", "@traced")
    assert all(c.signature == "def compute():" for c in chunks)
    # Multi-line dict literal stays grouped as a statement unit rather than split mid-brace.
    assert any(
        '"alpha": "value_one"' in c.content and '"beta": "value_two"' in c.content
        for c in chunks
    )


def test_large_class_and_methods_have_bidirectional_chunk_links():
    method_body = "\n".join(f"        v{i} = {i}" for i in range(12))
    source = (
        "class Manager:\n"
        "    def start(self):\n"
        f"{method_body}\n"
        "        return v0\n"
        "\n"
        "    def stop(self):\n"
        f"{method_body}\n"
        "        return v1\n"
    )

    chunks = chunk_single_source(source, config=ChunkingConfig(max_chunk_chars=240))
    summary = next(c for c in chunks if c.kind == ChunkKind.CLASS_SUMMARY)
    methods = [c for c in chunks if c.kind == ChunkKind.METHOD]

    assert set(summary.child_chunk_ids) == {m.chunk_id for m in methods}
    assert all(m.parent_chunk_id == summary.chunk_id for m in methods)


def test_residual_module_code_splits_on_blank_line_paragraphs():
    block_a = "\n".join(f"CONST_A_{i} = {i}" for i in range(6))
    block_b = "\n".join(f"CONST_B_{i} = {i}" for i in range(6))
    source = f"{block_a}\n\n{block_b}\n"

    chunks = chunk_single_source(
        source,
        config=ChunkingConfig(max_chunk_chars=110, overlap_lines=0),
    )

    assert len(chunks) == 2
    assert "CONST_A_0" in chunks[0].content and "CONST_A_5" in chunks[0].content
    assert "CONST_B_0" in chunks[1].content and "CONST_B_5" in chunks[1].content


def test_nested_function_inside_large_function_linked():
    source = (
        "def outer():\n"
        "    def inner():\n"
        "        return 99\n"
        + "\n".join(f"    item_{i} = 'padding_{i}'" for i in range(16))
        + "\n    return inner()\n"
    )

    chunks = chunk_single_source(source, config=ChunkingConfig(max_chunk_chars=220))
    inner = next(c for c in chunks if c.qualified_name == "outer.inner")
    outer_first = next(
        c for c in chunks if c.qualified_name == "outer" and c.part_index == 1
    )

    assert inner.parent_symbol == "outer"
    assert inner.parent_chunk_id == outer_first.chunk_id
    assert inner.chunk_id in outer_first.child_chunk_ids
