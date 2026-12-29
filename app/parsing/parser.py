
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import local
from typing import TypeAlias

from tree_sitter import Language, Parser, Tree
from tree_sitter_language_pack import get_language


SourceCode: TypeAlias = str | bytes


# ============================================================
# Exceptions
# ============================================================

class ParserError(Exception):
    """Base exception for source-code parsing errors."""


class UnsupportedLanguageError(ParserError):
    """Raised when a Tree-sitter language is unavailable."""


# ============================================================
# Data Models
# ============================================================

@dataclass(frozen=True, slots=True)
class SyntaxIssue:
    """Represents a syntax error or missing syntax element."""

    node_type: str
    message: str

    start_line: int
    start_column: int

    end_line: int
    end_column: int

    start_byte: int
    end_byte: int

    is_missing: bool
    source_snippet: str | None = None


@dataclass(frozen=True, slots=True)
class ParseResult:
    """Structured result returned by ParserService."""

    language: str
    source_size_bytes: int
    has_syntax_errors: bool
    syntax_issues: tuple[SyntaxIssue, ...]
    tree: Tree

    @property
    def root_node(self):
        """Return the root syntax-tree node."""
        return self.tree.root_node

    @property
    def is_valid(self) -> bool:
        """Whether the source contains no syntax errors."""
        return not self.has_syntax_errors

    @property
    def issue_count(self) -> int:
        """Number of collected syntax issues."""
        return len(self.syntax_issues)


# ============================================================
# Parser Service
# ============================================================

class ParserService:
    """
    Parses source code using Tree-sitter.

    Features:
    - Multi-language parsing
    - Language detection by file extension
    - Syntax error detection
    - Structured syntax diagnostics
    - Thread-local parser caching
    """

    LANGUAGE_ALIASES = {
        "py": "python",
        "js": "javascript",
        "jsx": "javascript",
        "ts": "typescript",
        "sh": "bash",
        "shell": "bash",
        "c++": "cpp",
        "c#": "c_sharp",
    }

    EXTENSION_MAP = {
        ".py": "python",
        ".pyi": "python",
        ".pyw": "python",

        ".js": "javascript",
        ".jsx": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",

        ".ts": "typescript",
        ".tsx": "tsx",

        ".java": "java",

        ".c": "c",
        ".h": "c",
        ".cc": "cpp",
        ".cpp": "cpp",
        ".cxx": "cpp",
        ".hpp": "cpp",
        ".hh": "cpp",

        ".cs": "c_sharp",

        ".go": "go",
        ".rs": "rust",
        ".rb": "ruby",
        ".php": "php",

        ".swift": "swift",
        ".kt": "kotlin",
        ".kts": "kotlin",
        ".scala": "scala",

        ".sh": "bash",
        ".bash": "bash",

        ".sql": "sql",

        ".html": "html",
        ".htm": "html",
        ".css": "css",

        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",

        ".md": "markdown",
        ".markdown": "markdown",

        ".lua": "lua",
        ".r": "r",
        ".dart": "dart",
        ".sol": "solidity",
    }

    MAX_SYNTAX_ISSUES = 1000
    MAX_SNIPPET_LENGTH = 200

    def __init__(self) -> None:
        self._thread_local = local()

    # --------------------------------------------------------
    # Language Detection
    # --------------------------------------------------------

    @classmethod
    def detect_language(
        cls,
        file_path: str | Path,
    ) -> str | None:
        """
        Detect language from a file extension.

        Returns None when the extension is unsupported.
        """
        suffix = Path(file_path).suffix.casefold()

        return cls.EXTENSION_MAP.get(suffix)

    @classmethod
    def normalize_language(cls, language: str) -> str:
        """Normalize language names and aliases."""

        if not isinstance(language, str):
            raise UnsupportedLanguageError(
                "Language must be a string."
            )

        normalized = language.strip().casefold()

        if not normalized:
            raise UnsupportedLanguageError(
                "Language cannot be empty."
            )

        return cls.LANGUAGE_ALIASES.get(
            normalized,
            normalized,
        )

    # --------------------------------------------------------
    # Parser Initialization
    # --------------------------------------------------------

    def _get_parser(self, language: str) -> Parser:
        """
        Retrieve or initialize a thread-local Tree-sitter parser.

        Uses tree_sitter_language_pack 2.x API:
            get_language(language)
        """

        parsers = getattr(
            self._thread_local,
            "parsers",
            None,
        )

        if parsers is None:
            parsers = {}
            self._thread_local.parsers = parsers

        if language not in parsers:
            try:
                language_object: Language = get_language(
                    language
                )

                parsers[language] = Parser(language_object)

            except Exception as exc:
                raise UnsupportedLanguageError(
                    f"No Tree-sitter parser available "
                    f"for language '{language}'."
                ) from exc

        return parsers[language]

    # --------------------------------------------------------
    # Syntax Diagnostics
    # --------------------------------------------------------

    @staticmethod
    def _get_point_coordinates(
        point,
    ) -> tuple[int, int]:
        """
        Convert Tree-sitter coordinates into:
        one-based line and zero-based column.
        """
        return point.row + 1, point.column

    def _create_issue(
        self,
        node,
        source: bytes,
    ) -> SyntaxIssue:
        """Convert a Tree-sitter error node into SyntaxIssue."""

        start_line, start_column = (
            self._get_point_coordinates(node.start_point)
        )

        end_line, end_column = (
            self._get_point_coordinates(node.end_point)
        )

        is_missing = node.is_missing

        if is_missing:
            message = (
                f"Missing syntax element: {node.type}"
            )
        else:
            message = (
                f"Unexpected or invalid syntax: {node.type}"
            )

        source_snippet = None

        source_lines = source.splitlines()

        if 1 <= start_line <= len(source_lines):
            source_snippet = (
                source_lines[start_line - 1]
                .decode("utf-8", errors="replace")
                .strip()
            )

            if len(source_snippet) > self.MAX_SNIPPET_LENGTH:
                source_snippet = (
                    source_snippet[:self.MAX_SNIPPET_LENGTH]
                    + "..."
                )

        return SyntaxIssue(
            node_type=node.type,
            message=message,
            start_line=start_line,
            start_column=start_column,
            end_line=end_line,
            end_column=end_column,
            start_byte=node.start_byte,
            end_byte=node.end_byte,
            is_missing=is_missing,
            source_snippet=source_snippet,
        )

    def _collect_syntax_issues(
        self,
        root_node,
        source: bytes,
    ) -> tuple[SyntaxIssue, ...]:
        """
        Collect ERROR and missing nodes.

        Uses iterative traversal to avoid Python recursion limits.
        """

        issues: list[SyntaxIssue] = []
        stack = [root_node]

        while stack and len(issues) < self.MAX_SYNTAX_ISSUES:
            node = stack.pop()

            if node.is_error or node.is_missing:
                issues.append(
                    self._create_issue(node, source)
                )

            stack.extend(reversed(node.children))

        return tuple(issues)

    # --------------------------------------------------------
    # Main Parsing Interface
    # --------------------------------------------------------

    def parse(
        self,
        source: SourceCode,
        language: str,
    ) -> ParseResult:
        """
        Parse source code and return a structured ParseResult.

        Args:
            source:
                Source code as str or bytes.

            language:
                Language name or supported alias.

        Returns:
            ParseResult containing the syntax tree
            and syntax diagnostics.

        Raises:
            ParserError:
                If parsing fails or source type is invalid.

            UnsupportedLanguageError:
                If the requested language is unavailable.
        """

        if isinstance(source, str):
            source_bytes = source.encode("utf-8")

        elif isinstance(source, bytes):
            source_bytes = source

        else:
            raise ParserError(
                "Source must be provided as str or bytes."
            )

        normalized_language = self.normalize_language(
            language
        )

        parser = self._get_parser(
            normalized_language
        )

        try:
            tree = parser.parse(source_bytes)

        except Exception as exc:
            raise ParserError(
                f"Failed to parse source using "
                f"'{normalized_language}'."
            ) from exc

        root_node = tree.root_node

        syntax_issues = self._collect_syntax_issues(
            root_node,
            source_bytes,
        ) if root_node.has_error else ()

        return ParseResult(
            language=normalized_language,
            source_size_bytes=len(source_bytes),
            has_syntax_errors=root_node.has_error,
            syntax_issues=syntax_issues,
            tree=tree,
        )
