from __future__ import annotations

import keyword
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Sequence

from app.analysis.models import (
    DiscoveredModule,
    ModuleAmbiguity,
    ModuleDiscoveryError,
    ModuleDiscoveryResult,
    ModuleKind,
    ModuleShadowing,
)
from app.ingestion.inspector import (
    RepositoryInspectionError,
    RepositoryInspector,
    RepositoryReport,
    SourceFile,
)


PYTHON_EXTENSIONS = frozenset({".py", ".pyi", ".pyw"})
_SOURCE_PRIORITY = {
    ".py": 0,
    ".pyw": 1,
    ".pyi": 2,
}
_ROOT_PACKAGING_FILES = frozenset({"setup.py"})


@dataclass(frozen=True, slots=True)
class _FileCandidate:
    """Internal representation of a Python file mapped to an import root."""

    relative_path: str
    import_root: str
    module_name: str
    package_name: str
    kind: ModuleKind
    extension: str
    is_stub: bool


class PythonModuleDiscovery:
    """
    Discover Python modules and packages within a repository.

    Supports configurable import roots, conservative automatic inference for
    repository-root and src-layout projects, regular and namespace packages,
    `.py`/`.pyi` stub pairing, Python precedence shadowing, and cross-root
    ambiguity detection.
    """

    def __init__(
        self,
        import_roots: Sequence[str | Path] | None = None,
        inspector: RepositoryInspector | None = None,
        include_stubs: bool = True,
        include_pyw: bool = True,
        infer_namespace_packages: bool = True,
    ) -> None:
        if import_roots is not None and len(import_roots) == 0:
            raise ModuleDiscoveryError(
                "import_roots cannot be empty when explicitly provided."
            )

        self._configured_import_roots = (
            tuple(import_roots) if import_roots is not None else None
        )
        self._inspector = inspector or RepositoryInspector()
        self._include_stubs = include_stubs
        self._include_pyw = include_pyw
        self._infer_namespace_packages = infer_namespace_packages

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def discover(self, repository_path: str | Path) -> ModuleDiscoveryResult:
        """Inspect a repository and discover its Python modules and packages."""
        try:
            report = self._inspector.inspect(repository_path)
        except RepositoryInspectionError as exc:
            raise ModuleDiscoveryError(
                f"Failed to inspect repository for module discovery: {exc}"
            ) from exc

        return self.discover_from_report(report)

    def discover_from_report(
        self,
        report: RepositoryReport,
    ) -> ModuleDiscoveryResult:
        """Discover Python modules from an existing RepositoryReport."""
        repo_root = self._validate_repository_root(report.root)
        python_files = self._collect_python_files(report.source_files, repo_root)

        if self._configured_import_roots is not None:
            import_roots = self._normalize_configured_roots(
                self._configured_import_roots,
                repo_root,
            )
        else:
            import_roots = self._infer_import_roots(python_files)

        if not python_files:
            return ModuleDiscoveryResult(
                repository_root=str(repo_root),
                import_roots=import_roots,
                modules=(),
                by_name={},
                by_path={},
                by_stub_path={},
                shadowed_modules={},
                ambiguous_modules={},
                skipped_paths=(),
            )

        candidates_by_root: dict[str, dict[str, list[_FileCandidate]]] = defaultdict(
            lambda: defaultdict(list)
        )
        skipped_paths: list[str] = []

        for source_file in python_files:
            assigned_root = self._find_owning_import_root(
                source_file.path,
                import_roots,
            )
            if assigned_root is None:
                skipped_paths.append(source_file.path)
                continue

            candidate = self._build_candidate(source_file.path, assigned_root)
            if candidate is None:
                skipped_paths.append(source_file.path)
                continue

            candidates_by_root[assigned_root][candidate.module_name].append(
                candidate
            )

        per_root_modules: dict[str, dict[str, DiscoveredModule]] = {}
        shadowed_modules: dict[str, ModuleShadowing] = {}

        for root in import_roots:
            resolved_root_modules, root_shadowing = self._resolve_within_root(
                root,
                candidates_by_root.get(root, {}),
            )
            per_root_modules[root] = resolved_root_modules
            for key, shadowing in root_shadowing.items():
                shadowed_modules[key] = shadowing

        return self._merge_across_roots(
            repo_root=repo_root,
            import_roots=import_roots,
            per_root_modules=per_root_modules,
            shadowed_modules=shadowed_modules,
            skipped_paths=tuple(sorted(set(skipped_paths))),
        )

    # --------------------------------------------------------
    # Validation & File Filtering
    # --------------------------------------------------------

    @staticmethod
    def _validate_repository_root(root_value: str) -> Path:
        try:
            repo_root = Path(root_value).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, TypeError) as exc:
            raise ModuleDiscoveryError(
                f"Repository root could not be resolved: {exc}"
            ) from exc

        if not repo_root.is_dir():
            raise ModuleDiscoveryError(
                f"Repository root is not a directory: {repo_root}"
            )
        return repo_root

    def _collect_python_files(
        self,
        source_files: Sequence[SourceFile],
        repo_root: Path,
    ) -> list[SourceFile]:
        collected: list[SourceFile] = []

        for source_file in source_files:
            normalized_path = self._validate_relative_path(
                source_file.path,
                repo_root,
            )
            suffix = PurePosixPath(normalized_path).suffix.lower()

            if source_file.language != "Python" and suffix not in PYTHON_EXTENSIONS:
                continue
            if suffix not in PYTHON_EXTENSIONS:
                continue
            if suffix == ".pyi" and not self._include_stubs:
                continue
            if suffix == ".pyw" and not self._include_pyw:
                continue

            if normalized_path != source_file.path:
                source_file = SourceFile(
                    path=normalized_path,
                    language=source_file.language,
                    extension=suffix,
                    size_bytes=source_file.size_bytes,
                )

            collected.append(source_file)

        collected.sort(key=lambda item: item.path)
        return collected

    @staticmethod
    def _validate_relative_path(raw_path: str, repo_root: Path) -> str:
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ModuleDiscoveryError("Source file path must be a non-empty string.")

        if "\\" in raw_path:
            raise ModuleDiscoveryError(
                f"Invalid path separator in source file path: {raw_path!r}"
            )

        win_path = PureWindowsPath(raw_path)
        posix_path = PurePosixPath(raw_path)

        if win_path.is_absolute() or win_path.drive or posix_path.is_absolute():
            raise ModuleDiscoveryError(
                f"Source file path must be relative to repository root: {raw_path!r}"
            )

        parts = posix_path.parts
        if any(part in {"", ".", ".."} for part in parts):
            raise ModuleDiscoveryError(
                f"Source file path escapes or is malformed: {raw_path!r}"
            )

        resolved_candidate = (repo_root / raw_path).resolve(strict=False)
        if not resolved_candidate.is_relative_to(repo_root):
            raise ModuleDiscoveryError(
                f"Source file path escapes repository boundary: {raw_path!r}"
            )

        return posix_path.as_posix()

    # --------------------------------------------------------
    # Import Root Normalization & Conservative Inference
    # --------------------------------------------------------

    @staticmethod
    def _normalize_configured_roots(
        configured_roots: Sequence[str | Path],
        repo_root: Path,
    ) -> tuple[str, ...]:
        normalized: set[str] = set()

        for root_entry in configured_roots:
            if isinstance(root_entry, str):
                text = root_entry.strip()
                if text in {"", "."}:
                    normalized.add("")
                    continue
                candidate = Path(text)
            elif isinstance(root_entry, Path):
                candidate = root_entry
            else:
                raise ModuleDiscoveryError(
                    f"Invalid import root entry: {root_entry!r}"
                )

            if candidate.is_absolute():
                resolved = candidate.resolve(strict=False)
            else:
                resolved = (repo_root / candidate).resolve(strict=False)

            if not resolved.is_relative_to(repo_root):
                raise ModuleDiscoveryError(
                    f"Configured import root escapes repository boundary: {root_entry!r}"
                )

            rel = resolved.relative_to(repo_root).as_posix()
            normalized.add("" if rel == "." else rel)

        return tuple(sorted(normalized))

    @staticmethod
    def _infer_import_roots(python_files: Sequence[SourceFile]) -> tuple[str, ...]:
        """
        Conservatively infer Python import roots.

        - If no Python files exist, return ().
        - If `src/` exists without `src/__init__.py` (or `.pyi`) and contains
          Python files, treat `"src"` as an import root.
        - Include `""` (repository root) if `src/` is not a src-layout container
          or if the repository root also contains importable root modules or
          regular non-src packages.
        """
        if not python_files:
            return ()

        paths = [sf.path for sf in python_files]
        has_src_init = any(
            p in {"src/__init__.py", "src/__init__.pyi", "src/__init__.pyw"}
            for p in paths
        )
        has_src_children = any(p.startswith("src/") for p in paths)

        if not has_src_children or has_src_init:
            return ("",)

        # Check for root-level importable evidence outside `src/`.
        has_root_module = any(
            "/" not in p and p not in _ROOT_PACKAGING_FILES
            for p in paths
        )
        has_root_regular_package = any(
            len(parts := PurePosixPath(p).parts) == 2
            and parts[0] != "src"
            and PurePosixPath(parts[1]).stem == "__init__"
            for p in paths
        )

        if has_root_module or has_root_regular_package:
            return ("", "src")

        return ("src",)

    @staticmethod
    def _find_owning_import_root(
        relative_path: str,
        import_roots: tuple[str, ...],
    ) -> str | None:
        """Select the deepest (longest) import root containing `relative_path`."""
        best_root: str | None = None
        best_len = -1

        for root in import_roots:
            if root == "":
                matches = True
            else:
                matches = relative_path.startswith(f"{root}/")

            if matches and len(root) > best_len:
                best_root = root
                best_len = len(root)

        return best_root

    # --------------------------------------------------------
    # Candidate Construction & Within-Root Precedence
    # --------------------------------------------------------

    @staticmethod
    def _is_valid_identifier(segment: str) -> bool:
        return segment.isidentifier() and not keyword.iskeyword(segment)

    def _build_candidate(
        self,
        relative_path: str,
        import_root: str,
    ) -> _FileCandidate | None:
        if import_root == "":
            path_under_root = relative_path
        else:
            path_under_root = relative_path[len(import_root) + 1 :]

        parts = PurePosixPath(path_under_root).parts
        if not parts:
            return None

        dir_parts = parts[:-1]
        filename = parts[-1]
        suffix = PurePosixPath(filename).suffix.lower()
        stem = PurePosixPath(filename).stem

        if any(not self._is_valid_identifier(part) for part in dir_parts):
            return None

        if stem == "__init__":
            if not dir_parts:
                return None
            module_name = ".".join(dir_parts)
            package_name = ".".join(dir_parts[:-1])
            kind = ModuleKind.PACKAGE
        else:
            if not self._is_valid_identifier(stem):
                return None
            module_name = ".".join((*dir_parts, stem))
            package_name = ".".join(dir_parts)
            kind = ModuleKind.MODULE

        return _FileCandidate(
            relative_path=relative_path,
            import_root=import_root,
            module_name=module_name,
            package_name=package_name,
            kind=kind,
            extension=suffix,
            is_stub=(suffix == ".pyi"),
        )

    def _resolve_within_root(
        self,
        import_root: str,
        grouped_candidates: dict[str, list[_FileCandidate]],
    ) -> tuple[dict[str, DiscoveredModule], dict[str, ModuleShadowing]]:
        resolved: dict[str, DiscoveredModule] = {}
        shadowed: dict[str, ModuleShadowing] = {}

        for module_name in sorted(grouped_candidates):
            candidates = sorted(
                grouped_candidates[module_name],
                key=lambda c: (_SOURCE_PRIORITY.get(c.extension, 99), c.relative_path),
            )
            package_candidates = [
                c for c in candidates if c.kind == ModuleKind.PACKAGE
            ]
            module_candidates = [
                c for c in candidates if c.kind == ModuleKind.MODULE
            ]

            if package_candidates and module_candidates:
                # Python import precedence: regular package (__init__) shadows sibling module.
                winner, stub_path, pkg_shadowed = self._select_preferred_variant(
                    package_candidates
                )
                all_shadowed = tuple(
                    sorted(
                        [
                            *pkg_shadowed,
                            *(c.relative_path for c in module_candidates),
                        ]
                    )
                )
                shadowed[f"{import_root}:{module_name}"] = ModuleShadowing(
                    module_name=module_name,
                    selected_path=winner.relative_path,
                    shadowed_paths=all_shadowed,
                    import_root=import_root,
                    reason=(
                        "Regular package '__init__' takes precedence over sibling "
                        "module file in Python import resolution."
                    ),
                )
                resolved[module_name] = DiscoveredModule(
                    module_name=module_name,
                    file_path=winner.relative_path,
                    import_root=import_root,
                    package_name=winner.package_name,
                    kind=ModuleKind.PACKAGE,
                    is_stub=winner.is_stub,
                    stub_path=stub_path,
                    shadowed_paths=all_shadowed,
                )
                continue

            active_group = package_candidates or module_candidates
            winner, stub_path, extra_shadowed = self._select_preferred_variant(
                active_group
            )

            if extra_shadowed:
                shadowed[f"{import_root}:{module_name}"] = ModuleShadowing(
                    module_name=module_name,
                    selected_path=winner.relative_path,
                    shadowed_paths=extra_shadowed,
                    import_root=import_root,
                    reason=(
                        "Primary '.py' module takes precedence over alternative "
                        "source variant within the same import root."
                    ),
                )

            resolved[module_name] = DiscoveredModule(
                module_name=module_name,
                file_path=winner.relative_path,
                import_root=import_root,
                package_name=winner.package_name,
                kind=winner.kind,
                is_stub=winner.is_stub,
                stub_path=stub_path,
                shadowed_paths=extra_shadowed,
            )

        if self._infer_namespace_packages:
            self._register_namespace_packages(import_root, resolved, shadowed)

        return resolved, shadowed

    @staticmethod
    def _select_preferred_variant(
        candidates: list[_FileCandidate],
    ) -> tuple[_FileCandidate, str | None, tuple[str, ...]]:
        """
        Select preferred variant among same-kind candidates (`.py` > `.pyw` > `.pyi`).

        An ordinary `.py`/`.pyi` (or `.pyw`/`.pyi`) pair preserves `stub_path`
        without recording shadowing or ambiguity.
        """
        ordered = sorted(
            candidates,
            key=lambda c: (_SOURCE_PRIORITY.get(c.extension, 99), c.relative_path),
        )
        winner = ordered[0]
        stub_candidate = next((c for c in ordered if c.extension == ".pyi"), None)
        stub_path = stub_candidate.relative_path if stub_candidate else None

        shadowed_paths = tuple(
            sorted(
                c.relative_path
                for c in ordered[1:]
                if c.extension != ".pyi"
            )
        )
        return winner, stub_path, shadowed_paths

    @staticmethod
    def _register_namespace_packages(
        import_root: str,
        resolved: dict[str, DiscoveredModule],
        shadowed: dict[str, ModuleShadowing],
    ) -> None:
        """Register ancestor directories lacking `__init__` as namespace packages."""
        existing_names = list(resolved.keys())

        for module_name in existing_names:
            parts = module_name.split(".")
            for depth in range(1, len(parts)):
                ancestor_name = ".".join(parts[:depth])
                parent_pkg = ".".join(parts[: depth - 1])

                if ancestor_name in resolved:
                    existing = resolved[ancestor_name]
                    if existing.kind == ModuleKind.MODULE and existing.file_path:
                        # PEP 420: regular module shadows namespace package directory.
                        key = f"{import_root}:{ancestor_name}"
                        if key not in shadowed:
                            ns_dir = (
                                ancestor_name.replace(".", "/")
                                if import_root == ""
                                else f"{import_root}/{ancestor_name.replace('.', '/')}"
                            )
                            shadowed[key] = ModuleShadowing(
                                module_name=ancestor_name,
                                selected_path=existing.file_path,
                                shadowed_paths=(ns_dir,),
                                import_root=import_root,
                                reason=(
                                    "Regular module shadows namespace package "
                                    "directory of the same name under PEP 420."
                                ),
                            )
                            resolved[ancestor_name] = DiscoveredModule(
                                module_name=existing.module_name,
                                file_path=existing.file_path,
                                import_root=existing.import_root,
                                package_name=existing.package_name,
                                kind=existing.kind,
                                is_stub=existing.is_stub,
                                stub_path=existing.stub_path,
                                shadowed_paths=tuple(
                                    sorted({*existing.shadowed_paths, ns_dir})
                                ),
                            )
                    continue

                resolved[ancestor_name] = DiscoveredModule(
                    module_name=ancestor_name,
                    file_path=None,
                    import_root=import_root,
                    package_name=parent_pkg,
                    kind=ModuleKind.NAMESPACE_PACKAGE,
                )

    # --------------------------------------------------------
    # Cross-Root Merging & Ambiguity Detection
    # --------------------------------------------------------

    @staticmethod
    def _merge_across_roots(
        repo_root: Path,
        import_roots: tuple[str, ...],
        per_root_modules: dict[str, dict[str, DiscoveredModule]],
        shadowed_modules: dict[str, ModuleShadowing],
        skipped_paths: tuple[str, ...],
    ) -> ModuleDiscoveryResult:
        entries_by_name: dict[str, list[DiscoveredModule]] = defaultdict(list)

        for root in import_roots:
            for mod in per_root_modules.get(root, {}).values():
                entries_by_name[mod.module_name].append(mod)

        final_modules: list[DiscoveredModule] = []
        by_name: dict[str, DiscoveredModule] = {}
        by_path: dict[str, DiscoveredModule] = {}
        by_stub_path: dict[str, DiscoveredModule] = {}
        ambiguous_modules: dict[str, ModuleAmbiguity] = {}

        for module_name in sorted(entries_by_name):
            candidates = sorted(
                entries_by_name[module_name],
                key=lambda m: (m.import_root, m.file_path or ""),
            )

            if len(candidates) == 1:
                mod = candidates[0]
                final_modules.append(mod)
                by_name[module_name] = mod
                if mod.file_path is not None:
                    by_path[mod.file_path] = mod
                if mod.stub_path is not None:
                    by_stub_path[mod.stub_path] = mod
                continue

            # Multiple import roots produced the same module_name.
            all_namespace = all(
                c.kind == ModuleKind.NAMESPACE_PACKAGE for c in candidates
            )
            if all_namespace:
                # PEP 420 explicitly allows namespace packages to span multiple roots.
                merged_ns = DiscoveredModule(
                    module_name=module_name,
                    file_path=None,
                    import_root=candidates[0].import_root,
                    package_name=candidates[0].package_name,
                    kind=ModuleKind.NAMESPACE_PACKAGE,
                )
                final_modules.append(merged_ns)
                by_name[module_name] = merged_ns
                continue

            candidate_paths = tuple(
                sorted(
                    c.file_path if c.file_path is not None else (
                        f"{c.import_root}/{module_name.replace('.', '/')}"
                        if c.import_root
                        else module_name.replace(".", "/")
                    )
                    for c in candidates
                )
            )
            candidate_roots = tuple(sorted({c.import_root for c in candidates}))
            ambiguous_modules[module_name] = ModuleAmbiguity(
                module_name=module_name,
                candidate_paths=candidate_paths,
                candidate_roots=candidate_roots,
                reason=(
                    "Module name resolves to multiple candidates across configured "
                    "or inferred import roots."
                ),
            )

            representative: DiscoveredModule | None = None
            for candidate in candidates:
                marked = DiscoveredModule(
                    module_name=candidate.module_name,
                    file_path=candidate.file_path,
                    import_root=candidate.import_root,
                    package_name=candidate.package_name,
                    kind=candidate.kind,
                    is_stub=candidate.is_stub,
                    stub_path=candidate.stub_path,
                    shadowed_paths=candidate.shadowed_paths,
                    is_ambiguous=True,
                    candidate_paths=candidate_paths,
                )
                final_modules.append(marked)
                if representative is None:
                    representative = marked
                if marked.file_path is not None:
                    by_path[marked.file_path] = marked
                if marked.stub_path is not None:
                    by_stub_path[marked.stub_path] = marked

            if representative is not None:
                by_name[module_name] = representative

        final_modules.sort(
            key=lambda m: (m.module_name, m.import_root, m.file_path or "")
        )

        ordered_shadowed = {
            k: shadowed_modules[k] for k in sorted(shadowed_modules)
        }
        ordered_ambiguous = {
            k: ambiguous_modules[k] for k in sorted(ambiguous_modules)
        }

        return ModuleDiscoveryResult(
            repository_root=str(repo_root),
            import_roots=import_roots,
            modules=tuple(final_modules),
            by_name=by_name,
            by_path=by_path,
            by_stub_path=by_stub_path,
            shadowed_modules=ordered_shadowed,
            ambiguous_modules=ordered_ambiguous,
            skipped_paths=skipped_paths,
        )

