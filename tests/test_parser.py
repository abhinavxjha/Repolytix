
import pytest

from app.parsing.parser import (
    ParserError,
    ParserService,
    UnsupportedLanguageError,
)


@pytest.fixture
def parser_service():
    return ParserService()


# ============================================================
# Language Detection
# ============================================================

class TestLanguageDetection:

    @pytest.mark.parametrize(
        ("file_path", "expected"),
        [
            ("main.py", "python"),
            ("app.js", "javascript"),
            ("component.tsx", "tsx"),
            ("Main.java", "java"),
            ("program.cpp", "cpp"),
            ("server.go", "go"),
            ("lib.rs", "rust"),
            ("query.sql", "sql"),
        ],
    )
    def test_detect_language(
        self,
        parser_service,
        file_path,
        expected,
    ):
        assert (
            parser_service.detect_language(file_path)
            == expected
        )

    def test_unknown_extension_returns_none(
        self,
        parser_service,
    ):
        assert (
            parser_service.detect_language("file.unknown")
            is None
        )

    def test_file_without_extension_returns_none(
        self,
        parser_service,
    ):
        assert (
            parser_service.detect_language("Dockerfile")
            is None
        )


# ============================================================
# Language Normalization
# ============================================================

class TestLanguageNormalization:

    @pytest.mark.parametrize(
        ("alias", "expected"),
        [
            ("py", "python"),
            ("PY", "python"),
            ("js", "javascript"),
            ("jsx", "javascript"),
            ("ts", "typescript"),
            ("sh", "bash"),
            ("c++", "cpp"),
            ("c#", "c_sharp"),
        ],
    )
    def test_normalize_language(
        self,
        parser_service,
        alias,
        expected,
    ):
        assert (
            parser_service.normalize_language(alias)
            == expected
        )

    def test_empty_language_is_rejected(
        self,
        parser_service,
    ):
        with pytest.raises(UnsupportedLanguageError):
            parser_service.normalize_language("   ")

    def test_non_string_language_is_rejected(
        self,
        parser_service,
    ):
        with pytest.raises(UnsupportedLanguageError):
            parser_service.normalize_language(None)


# ============================================================
# Python Parsing
# ============================================================

class TestPythonParsing:

    def test_parse_valid_python_code(
        self,
        parser_service,
    ):
        source = """
def calculate_total(price, quantity):
    total = price * quantity
    return total
"""

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.language == "python"
        assert result.is_valid
        assert not result.has_syntax_errors
        assert result.issue_count == 0
        assert (
            result.source_size_bytes
            == len(source.encode("utf-8"))
        )
        assert result.root_node.type == "module"

    def test_parse_python_code_with_syntax_error(
        self,
        parser_service,
    ):
        source = """
def calculate_total(price, quantity)
    return price * quantity
"""

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.has_syntax_errors
        assert not result.is_valid
        assert result.issue_count > 0

    def test_parse_empty_python_source(
        self,
        parser_service,
    ):
        result = parser_service.parse(
            "",
            "python",
        )

        assert result.is_valid
        assert result.source_size_bytes == 0

    def test_parse_python_bytes(
        self,
        parser_service,
    ):
        source = b"def greet():\n    return 'Hello'\n"

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.is_valid
        assert result.source_size_bytes == len(source)

    def test_unicode_source_size_is_measured_in_bytes(
        self,
        parser_service,
    ):
        source = "name = 'café'"

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.source_size_bytes == len(
            source.encode("utf-8")
        )


# ============================================================
# Multi-language Parsing
# ============================================================

class TestMultiLanguageParsing:

    def test_parse_javascript(
        self,
        parser_service,
    ):
        source = """
function greet(name) {
    return `Hello ${name}`;
}
"""

        result = parser_service.parse(
            source,
            "javascript",
        )

        assert result.language == "javascript"
        assert result.is_valid

    def test_parse_typescript(
        self,
        parser_service,
    ):
        source = """
function add(a: number, b: number): number {
    return a + b;
}
"""

        result = parser_service.parse(
            source,
            "typescript",
        )

        assert result.language == "typescript"
        assert result.is_valid


# ============================================================
# Syntax Diagnostics
# ============================================================

class TestSyntaxDiagnostics:

    def test_syntax_issue_contains_source_location(
        self,
        parser_service,
    ):
        source = (
            "def broken(\n"
            "    return 10\n"
        )

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.has_syntax_errors
        assert result.issue_count > 0

        issue = result.syntax_issues[0]

        assert issue.node_type
        assert issue.message
        assert issue.start_line >= 1
        assert issue.end_line >= issue.start_line
        assert issue.start_column >= 0
        assert issue.end_column >= 0
        assert issue.start_byte >= 0
        assert issue.end_byte >= 0

    def test_syntax_issue_contains_source_snippet(
        self,
        parser_service,
    ):
        source = (
            "def broken(\n"
            "    return 10\n"
        )

        result = parser_service.parse(
            source,
            "python",
        )

        assert result.syntax_issues[0].source_snippet is not None


# ============================================================
# Error Handling
# ============================================================

class TestParserErrorHandling:

    def test_unsupported_language_raises_error(
        self,
        parser_service,
    ):
        with pytest.raises(UnsupportedLanguageError):
            parser_service.parse(
                "some code",
                "unknown_language",
            )

    def test_invalid_source_type_raises_error(
        self,
        parser_service,
    ):
        with pytest.raises(ParserError):
            parser_service.parse(
                123,
                "python",
            )

    def test_parser_can_be_reused(
        self,
        parser_service,
    ):
        first = parser_service.parse(
            "x = 10",
            "python",
        )

        second = parser_service.parse(
            "y = 20",
            "python",
        )

        assert first.is_valid
        assert second.is_valid

    def test_parser_handles_multiple_languages(
        self,
        parser_service,
    ):
        python_result = parser_service.parse(
            "x = 10",
            "python",
        )

        javascript_result = parser_service.parse(
            "const x = 10;",
            "javascript",
        )

        assert python_result.is_valid
        assert javascript_result.is_valid
