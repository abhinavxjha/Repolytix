import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path


class RepositoryInspectionError(Exception):
    """Raised when repository inspection fails."""


@dataclass(frozen=True)
class SourceFile:
    """Metadata for a source file discovered in a repository."""
    
    path: str
    language: str
    extension: str
    size_bytes: int


@dataclass(frozen=True)
class RepositoryReport:
    """Structured summary of a repository's filesystem."""

    root: str
    total_files: int
    total_directories: int
    total_size_bytes: int
    languages: dict[str, int]
    extensions: dict[str, int]
    source_files: list[SourceFile]
    skipped_symlinks: int
    skipped_large_source_files: int
    excluded_directories: int

    def to_dict(self) -> dict:
        """Convert the report into a JSON-serializable dictionary."""
        return asdict(self)


class RepositoryInspector:
    """Inspect repository structure and identify source files."""

    DEFAULT_EXCLUDED_DIRECTORIES = {
        ".git",
        ".github",
        ".idea",
        ".vscode",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "bower_components",
        "vendor",
        "build",
        "dist",
        "target",
        "out",
        "coverage",
        ".next",
        ".nuxt",
        ".turbo",
        ".cache",
        "site-packages",
    }

    LANGUAGE_MAP = {
        ".py": "Python",
        ".pyw": "Python",
        ".pyi": "Python",
        ".js": "JavaScript",
        ".jsx": "JavaScript",
        ".mjs": "JavaScript",
        ".cjs": "JavaScript",
        ".ts": "TypeScript",
        ".tsx": "TypeScript",
        ".mts": "TypeScript",
        ".cts": "TypeScript",
        ".java": "Java",
        ".c": "C",
        ".h": "C/C++",
        ".cc": "C++",
        ".cpp": "C++",
        ".cxx": "C++",
        ".hpp": "C++",
        ".hh": "C++",
        ".hxx": "C++",
        ".cs": "C#",
        ".go": "Go",
        ".rs": "Rust",
        ".rb": "Ruby",
        ".php": "PHP",
        ".swift": "Swift",
        ".kt": "Kotlin",
        ".kts": "Kotlin",
        ".scala": "Scala",
        ".sc": "Scala",
        ".sh": "Shell",
        ".bash": "Shell",
        ".zsh": "Shell",
        ".sql": "SQL",
        ".html": "HTML",
        ".htm": "HTML",
        ".css": "CSS",
        ".scss": "SCSS",
        ".sass": "SCSS",
        ".less": "LESS",
        ".vue": "Vue",
        ".dart": "Dart",
        ".r": "R",
        ".lua": "Lua",
        ".pl": "Perl",
        ".ex": "Elixir",
        ".exs": "Elixir",
        ".erl": "Erlang",
        ".hrl": "Erlang",
        ".hs": "Haskell",
        ".lhs": "Haskell",
        ".clj": "Clojure",
        ".cljs": "Clojure",
        ".cljc": "Clojure",
        ".elm": "Elm",
        ".m": "Objective-C",
        ".mm": "Objective-C++",
        ".groovy": "Groovy",
        ".gradle": "Groovy",
        ".jl": "Julia",
        ".sol": "Solidity",
    }

    def __init__(
        self,
        excluded_directories: set[str] | None = None,
        max_files: int = 50_000,
        max_total_size_bytes: int = 2 * 1024 * 1024 * 1024,
        max_source_file_size_bytes: int = 1 * 1024 * 1024,
    ):
        if max_files <= 0:
            raise ValueError("max_files must be positive.")

        if max_total_size_bytes <= 0:
            raise ValueError("max_total_size_bytes must be positive.")

        if max_source_file_size_bytes <= 0:
            raise ValueError(
                "max_source_file_size_bytes must be positive."
            )

        exclusions = (
            self.DEFAULT_EXCLUDED_DIRECTORIES
            if excluded_directories is None
            else excluded_directories
        )

        self.excluded_directories = {
            name.casefold() for name in exclusions
        }

        self.max_files = max_files
        self.max_total_size_bytes = max_total_size_bytes
        self.max_source_file_size_bytes = max_source_file_size_bytes

    def inspect(self, repository_path: str | Path, *, inventory: bool = False) -> RepositoryReport:
        """Inspect a repository and return its structural metadata."""

        try:
            root = Path(repository_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, TypeError) as exc:
            raise RepositoryInspectionError(
                f"Repository path could not be resolved: {exc}"
            ) from exc

        if not root.is_dir():
            raise RepositoryInspectionError(
                "The supplied repository path is not a directory."
            )

        total_files = 0
        total_directories = 0
        total_size_bytes = 0
        skipped_symlinks = 0
        skipped_large_source_files = 0
        excluded_directory_count = 0

        language_counts = Counter()
        extension_counts = Counter()
        source_files = []

        # Iterative traversal avoids recursion-depth problems.
        directories_to_visit = [root]

        try:
            while directories_to_visit:
                current_directory = directories_to_visit.pop()

                with os.scandir(current_directory) as entries:
                    for entry in entries:
                        if entry.is_symlink() or getattr(entry, "is_junction", lambda: False)():
                            skipped_symlinks += 1
                            continue

                        if entry.is_dir(follow_symlinks=False):
                            if entry.name.casefold() in (
                                self.excluded_directories
                            ):
                                excluded_directory_count += 1
                                continue

                            total_directories += 1
                            directories_to_visit.append(
                                Path(entry.path)
                            )
                            continue

                        if not entry.is_file(follow_symlinks=False):
                            continue

                        total_files += 1

                        if total_files > self.max_files:
                            raise RepositoryInspectionError(
                                f"Repository exceeds the file limit "
                                f"of {self.max_files}."
                            )

                        file_size = entry.stat(
                            follow_symlinks=False
                        ).st_size

                        total_size_bytes += file_size

                        if (
                            total_size_bytes
                            > self.max_total_size_bytes
                        ):
                            raise RepositoryInspectionError(
                                "Repository exceeds the total size limit "
                                f"of {self.max_total_size_bytes} bytes."
                            )

                        file_path = Path(entry.path)
                        extension = file_path.suffix.lower()
                        extension_key = extension or "[no extension]"

                        extension_counts[extension_key] += 1

                        language = self.LANGUAGE_MAP.get(extension)

                        if language is None:
                            if not inventory:
                                continue
                            language = "Text"

                        language_counts[language] += 1

                        if file_size > self.max_source_file_size_bytes:
                            skipped_large_source_files += 1
                            if not inventory:
                                continue

                        source_files.append(
                            SourceFile(
                                path=file_path.relative_to(root).as_posix(),
                                language=language,
                                extension=extension,
                                size_bytes=file_size,
                            )
                        )

        except RepositoryInspectionError:
            raise

        except OSError as exc:
            raise RepositoryInspectionError(
                f"Failed to inspect repository: {exc}"
            ) from exc

        source_files.sort(key=lambda item: item.path.casefold())

        return RepositoryReport(
            root=str(root),
            total_files=total_files,
            total_directories=total_directories,
            total_size_bytes=total_size_bytes,
            languages=dict(sorted(language_counts.items())),
            extensions=dict(sorted(extension_counts.items())),
            source_files=source_files,
            skipped_symlinks=skipped_symlinks,
            skipped_large_source_files=skipped_large_source_files,
            excluded_directories=excluded_directory_count,
        )
