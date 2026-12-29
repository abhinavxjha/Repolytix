from pathlib import Path

import pytest

from app.analysis import DependencyAnalyzer
from app.chunking.chunker import SemanticCodeChunker
from app.ingestion.catalog import snapshot


@pytest.mark.parametrize("source,statement,target", [
    ("src/lib.rs", "use crate::parser::{read as parse, write};", "src/parser.rs"),
    ("src/parser.rs", "mod helper;", "src/parser/helper.rs"),
    ("main.go", 'import (\n "example.com/pkg/util"\n)', "util/m.go"),
    ("app.cpp", '#include "lib/utils.hpp"', "lib/utils.hpp"),
    ("a.java", "import pkg.Other;", "src/pkg/Other.java"),
    ("App.kt", "import pkg.Other", "src/pkg/Other.kt"),
    ("a.rb", "require_relative 'helper'", "helper.rb"),
    ("index.php", "require 'helper.php';", "helper.php"),
    ("index.html", '<script src="./main.js"></script>', "main.js"),
    ("main.js", "import './style.css';", "style.css"),
    ("index.vue", "import './component.vue'", "component.vue"),
    ("main.dart", "import 'helper.dart';", "helper.dart"),
    ("app.css", '@import "base.css";', "base.css"),
    ("check.ps1", "$a = Join-Path $PSScriptRoot 'lib.ps1'", "lib.ps1"),
    ("flake.nix", "app = import ./other.nix;", "other.nix"),
    ("run.sh", "source ./helper.sh", "helper.sh"),
    ("main.lua", 'require("lib.utils")', "lib/utils.lua"),
])
def test_static_edges(tmp_path: Path, source, statement, target):
    for path, text in [(source, statement), (target, "package pkg\n"), ("go.mod", "module example.com/pkg\n")]:
        file = tmp_path / path
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text(text, encoding="utf8")
    with snapshot(tmp_path) as (report, _):
        result = DependencyAnalyzer(use_installed_metadata=False).analyze_from_report(report)
        assert target in result.graph.adjacency[source]


def test_large_unicode_file_preserves_content_and_line_numbers(tmp_path):
    text = "fn large() {\n" + "🌞" * 280000 + "\n}\n"
    (tmp_path / "main.rs").write_bytes(text.encode())
    with snapshot(tmp_path) as (report, _):
        chunks = SemanticCodeChunker().chunk_from_report(report, include_text=True).chunks
    assert "".join(c.content for c in chunks) == text
    assert chunks[0].start_line == 1 and chunks[-1].end_line == 3
    raw = text.encode()
    assert all(c.content.encode() == raw[c.start_byte:c.end_byte] for c in chunks)


def test_powershell_output_is_not_an_import(tmp_path):
    (tmp_path / "test.ps1").write_text("$out = Join-Path $PSScriptRoot 'fixture.exe'")
    with snapshot(tmp_path) as (report, _):
        result = DependencyAnalyzer(use_installed_metadata=False).analyze_from_report(report)
        assert not result.resolved_imports
