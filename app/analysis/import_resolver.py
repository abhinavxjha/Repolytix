from __future__ import annotations

import ast
import configparser
import importlib.metadata
import re
import sys
import tomllib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from app.analysis.models import (
    DependencyKind,
    ExternalPackageDependency,
    ImportResolutionError,
    ImportedSymbol,
    ModuleDiscoveryResult,
    ModuleKind,
    ParsedImport,
    ResolutionStatus,
    ResolvedImport,
    UnresolvedImport,
)
from app.parsing.parser import ParseResult
from app.parsing.symbol_extractor import ImportStatement


_PEP503_NORMALIZE_RE = re.compile(r"[-_.]+")
_REQ_LINE_RE = re.compile(
    r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*(.*?)\s*$"
)
_MAX_MANIFEST_BYTES = 1 * 1024 * 1024

# Common import-name -> normalized distribution-name mappings where the
# top-level Python import identifier differs from the PyPI distribution name.
# Used only to link import names to declared/installed distributions without
# altering the preserved import name on ResolvedImport.target_module.
_COMMON_IMPORT_TO_DISTRIBUTIONS: dict[str, tuple[str, ...]] = {
    "attr": ("attrs",),
    "bs4": ("beautifulsoup4",),
    "cv2": ("opencv-python", "opencv-python-headless", "opencv-contrib-python"),
    "dateutil": ("python-dateutil",),
    "dotenv": ("python-dotenv",),
    "fitz": ("pymupdf",),
    "git": ("gitpython",),
    "google": ("protobuf", "google-api-python-client", "google-cloud-storage"),
    "jose": ("python-jose",),
    "jwt": ("pyjwt",),
    "magic": ("python-magic",),
    "pil": ("pillow",),
    "pkg_resources": ("setuptools",),
    "serial": ("pyserial",),
    "sklearn": ("scikit-learn",),
    "skimage": ("scikit-image",),
    "usb": ("pyusb",),
    "wx": ("wxpython",),
    "yaml": ("pyyaml",),
}


def normalize_distribution_name(name: str) -> str:
    """Normalize a Python package distribution name per PEP 503."""
    return _PEP503_NORMALIZE_RE.sub("-", name.strip()).lower()


@dataclass(frozen=True, slots=True)
class FileImportResolution:
    """Resolved and unresolved imports for a single source file."""

    source_file: str
    source_module: str
    parsed_imports: tuple[ParsedImport, ...]
    resolved_imports: tuple[ResolvedImport, ...]
    unresolved_imports: tuple[UnresolvedImport, ...]


# ============================================================
# Static Manifest Dependency Loader
# ============================================================


class StaticManifestLoader:
    """
    Statically extract declared external package dependencies from repository
    packaging manifests without executing any repository code.
    """

    def load(
        self,
        repository_root: str | Path,
    ) -> tuple[ExternalPackageDependency, ...]:
        root = Path(repository_root).expanduser().resolve(strict=True)
        if not root.is_dir():
            raise ImportResolutionError(
                f"Repository root is not a directory: {root}"
            )

        dependencies: list[ExternalPackageDependency] = []

        dependencies.extend(self._load_pyproject(root))
        dependencies.extend(self._load_requirements_files(root))
        dependencies.extend(self._load_setup_cfg(root))
        dependencies.extend(self._load_setup_py_ast(root))

        # Deduplicate deterministically while preserving manifest provenance.
        unique: dict[
            tuple[str, str, str | None, str],
            ExternalPackageDependency,
        ] = {}
        for dep in dependencies:
            key = (
                dep.distribution_name,
                dep.raw_name,
                dep.specifier,
                dep.source_manifest,
            )
            unique[key] = dep

        return tuple(
            sorted(
                unique.values(),
                key=lambda d: (
                    d.distribution_name,
                    d.source_manifest,
                    d.raw_name,
                    d.specifier or "",
                ),
            )
        )

    @staticmethod
    def _safe_read_text(root: Path, candidate: Path) -> str | None:
        try:
            if candidate.is_symlink() or not candidate.is_file():
                return None
            resolved = candidate.resolve(strict=True)
            if not resolved.is_relative_to(root):
                return None
            if resolved.stat().st_size > _MAX_MANIFEST_BYTES:
                return None
            return resolved.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

    @staticmethod
    def parse_requirement_string(
        requirement: str,
        source_manifest: str,
    ) -> ExternalPackageDependency | None:
        cleaned = requirement.split(";", 1)[0].strip()
        if not cleaned or cleaned.startswith("#"):
            return None

        # Strip inline comment if preceded by whitespace.
        cleaned = re.split(r"\s+#", cleaned, maxsplit=1)[0].strip()
        if not cleaned:
            return None

        # Handle direct URL / VCS specifiers like `pkg @ https://...`.
        if " @ " in cleaned:
            name_part, url_part = cleaned.split(" @ ", 1)
            match = _REQ_LINE_RE.match(name_part)
            if not match:
                return None
            raw_name = match.group(1)
            return ExternalPackageDependency(
                distribution_name=normalize_distribution_name(raw_name),
                raw_name=raw_name,
                specifier=f"@ {url_part.strip()}" if url_part.strip() else None,
                source_manifest=source_manifest,
            )

        match = _REQ_LINE_RE.match(cleaned)
        if not match:
            return None

        raw_name = match.group(1)
        specifier = match.group(2).strip() or None
        return ExternalPackageDependency(
            distribution_name=normalize_distribution_name(raw_name),
            raw_name=raw_name,
            specifier=specifier,
            source_manifest=source_manifest,
        )

    def _load_pyproject(self, root: Path) -> list[ExternalPackageDependency]:
        text = self._safe_read_text(root, root / "pyproject.toml")
        if text is None:
            return []

        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError:
            return []

        deps: list[ExternalPackageDependency] = []
        manifest_name = "pyproject.toml"

        project = data.get("project")
        if isinstance(project, dict):
            raw_deps = project.get("dependencies")
            if isinstance(raw_deps, list):
                for item in raw_deps:
                    if isinstance(item, str):
                        parsed = self.parse_requirement_string(
                            item, manifest_name
                        )
                        if parsed:
                            deps.append(parsed)

            opt_deps = project.get("optional-dependencies")
            if isinstance(opt_deps, dict):
                for group_items in opt_deps.values():
                    if isinstance(group_items, list):
                        for item in group_items:
                            if isinstance(item, str):
                                parsed = self.parse_requirement_string(
                                    item, manifest_name
                                )
                                if parsed:
                                    deps.append(parsed)

        poetry = data.get("tool", {}).get("poetry")
        if isinstance(poetry, dict):
            self._collect_poetry_dict(
                poetry.get("dependencies"), manifest_name, deps
            )
            self._collect_poetry_dict(
                poetry.get("dev-dependencies"), manifest_name, deps
            )
            groups = poetry.get("group")
            if isinstance(groups, dict):
                for group in groups.values():
                    if isinstance(group, dict):
                        self._collect_poetry_dict(
                            group.get("dependencies"), manifest_name, deps
                        )

        return deps

    @staticmethod
    def _collect_poetry_dict(
        mapping: object,
        manifest_name: str,
        out: list[ExternalPackageDependency],
    ) -> None:
        if not isinstance(mapping, dict):
            return
        for raw_name, spec in mapping.items():
            if not isinstance(raw_name, str) or raw_name.lower() == "python":
                continue
            spec_str: str | None = None
            if isinstance(spec, str):
                spec_str = spec.strip() or None
            elif isinstance(spec, dict) and isinstance(spec.get("version"), str):
                spec_str = spec["version"].strip() or None
            out.append(
                ExternalPackageDependency(
                    distribution_name=normalize_distribution_name(raw_name),
                    raw_name=raw_name,
                    specifier=spec_str,
                    source_manifest=manifest_name,
                )
            )

    def _load_requirements_files(
        self, root: Path
    ) -> list[ExternalPackageDependency]:
        deps: list[ExternalPackageDependency] = []
        candidates: list[Path] = []

        try:
            for entry in sorted(root.iterdir(), key=lambda p: p.name):
                if (
                    entry.is_file()
                    and not entry.is_symlink()
                    and entry.name.lower().startswith("requirements")
                    and entry.suffix.lower() == ".txt"
                ):
                    candidates.append(entry)
        except OSError:
            return []

        for req_path in candidates:
            text = self._safe_read_text(root, req_path)
            if text is None:
                continue
            rel_name = req_path.relative_to(root).as_posix()
            for raw_line in text.splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or line.startswith("-"):
                    continue
                parsed = self.parse_requirement_string(line, rel_name)
                if parsed:
                    deps.append(parsed)

        return deps

    def _load_setup_cfg(self, root: Path) -> list[ExternalPackageDependency]:
        text = self._safe_read_text(root, root / "setup.cfg")
        if text is None:
            return []

        parser = configparser.ConfigParser(interpolation=None)
        try:
            parser.read_string(text)
        except configparser.Error:
            return []

        deps: list[ExternalPackageDependency] = []
        manifest_name = "setup.cfg"

        if parser.has_option("options", "install_requires"):
            raw = parser.get("options", "install_requires")
            for line in raw.splitlines():
                parsed = self.parse_requirement_string(line, manifest_name)
                if parsed:
                    deps.append(parsed)

        if parser.has_section("options.extras_require"):
            for _, raw in parser.items("options.extras_require"):
                for line in raw.splitlines():
                    parsed = self.parse_requirement_string(line, manifest_name)
                    if parsed:
                        deps.append(parsed)

        return deps

    def _load_setup_py_ast(self, root: Path) -> list[ExternalPackageDependency]:
        """Parse literal install_requires/extras_require in setup.py via AST only."""
        text = self._safe_read_text(root, root / "setup.py")
        if text is None:
            return []

        try:
            tree = ast.parse(text)
        except SyntaxError:
            return []

        literal_lists: dict[str, list[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    extracted = self._extract_string_sequence(node.value)
                    if extracted is not None:
                        literal_lists[target.id] = extracted

        deps: list[ExternalPackageDependency] = []
        manifest_name = "setup.py"

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func_name = (
                node.func.id
                if isinstance(node.func, ast.Name)
                else (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else None
                )
            )
            if func_name != "setup":
                continue

            for kw in node.keywords:
                if kw.arg == "install_requires":
                    items = self._resolve_literal_list(kw.value, literal_lists)
                    for item in items:
                        parsed = self.parse_requirement_string(
                            item, manifest_name
                        )
                        if parsed:
                            deps.append(parsed)
                elif kw.arg == "extras_require" and isinstance(
                    kw.value, ast.Dict
                ):
                    for val in kw.value.values:
                        items = self._resolve_literal_list(val, literal_lists)
                        for item in items:
                            parsed = self.parse_requirement_string(
                                item, manifest_name
                            )
                            if parsed:
                                deps.append(parsed)

        return deps

    @staticmethod
    def _extract_string_sequence(node: ast.AST) -> list[str] | None:
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items: list[str] = []
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    items.append(elt.value)
            return items
        return None

    def _resolve_literal_list(
        self,
        node: ast.AST,
        literal_lists: dict[str, list[str]],
    ) -> list[str]:
        if isinstance(node, ast.Name):
            return literal_lists.get(node.id, [])
        return self._extract_string_sequence(node) or []


# ============================================================
# Python Import Resolver
# ============================================================


class PythonImportResolver:
    """
    Resolve Python import statements and statically detectable dynamic imports
    against discovered repository modules, standard library modules, and
    external dependency metadata.
    """

    def __init__(
        self,
        external_packages: Sequence[ExternalPackageDependency] = (),
        use_installed_metadata: bool = True,
        extra_external_distributions: Iterable[str] = (),
    ) -> None:
        self._declared_distributions: dict[str, str] = {}
        for dep in external_packages:
            self._declared_distributions.setdefault(
                dep.distribution_name,
                dep.raw_name,
            )
        for dist_name in extra_external_distributions:
            norm = normalize_distribution_name(dist_name)
            self._declared_distributions.setdefault(norm, dist_name)

        self._use_installed_metadata = use_installed_metadata
        self._installed_top_level_map: dict[str, tuple[str, ...]] | None = None
        self._stdlib_names = frozenset(
            sys.stdlib_module_names | frozenset(sys.builtin_module_names)
        )

    @property
    def declared_distributions(self) -> dict[str, str]:
        """Mapping of normalized distribution name -> raw manifest name."""
        return dict(self._declared_distributions)

    # --------------------------------------------------------
    # Import Parsing
    # --------------------------------------------------------

    @staticmethod
    def parse_import_statement(import_stmt: ImportStatement) -> ParsedImport:
        """
        Parse an extracted ImportStatement string into structured components
        using Python's AST without executing code.
        """
        raw = (import_stmt.statement or "").strip()
        base_kwargs = {
            "statement": import_stmt.statement or "",
            "start_line": import_stmt.start_line,
            "end_line": import_stmt.end_line,
            "start_byte": import_stmt.start_byte,
            "end_byte": import_stmt.end_byte,
        }

        if not raw:
            return ParsedImport(
                is_from=False,
                module=None,
                level=0,
                symbols=(),
                is_star=False,
                is_dynamic=False,
                parse_error="Empty import statement.",
                **base_kwargs,
            )

        try:
            tree = ast.parse(raw)
        except SyntaxError as exc:
            return ParsedImport(
                is_from=raw.startswith("from"),
                module=None,
                level=0,
                symbols=(),
                is_star=False,
                is_dynamic=False,
                parse_error=f"Malformed import syntax: {exc.msg}",
                **base_kwargs,
            )

        if len(tree.body) != 1:
            return ParsedImport(
                is_from=False,
                module=None,
                level=0,
                symbols=(),
                is_star=False,
                is_dynamic=False,
                parse_error="Expected a single import statement.",
                **base_kwargs,
            )

        node = tree.body[0]

        if isinstance(node, ast.Import):
            symbols = tuple(
                ImportedSymbol(name=alias.name, alias=alias.asname)
                for alias in node.names
            )
            return ParsedImport(
                is_from=False,
                module=None,
                level=0,
                symbols=symbols,
                is_star=False,
                is_dynamic=False,
                **base_kwargs,
            )

        if isinstance(node, ast.ImportFrom):
            symbols = tuple(
                ImportedSymbol(name=alias.name, alias=alias.asname)
                for alias in node.names
            )
            is_star = any(alias.name == "*" for alias in node.names)
            return ParsedImport(
                is_from=True,
                module=node.module,
                level=node.level,
                symbols=symbols,
                is_star=is_star,
                is_dynamic=False,
                **base_kwargs,
            )

        return ParsedImport(
            is_from=False,
            module=None,
            level=0,
            symbols=(),
            is_star=False,
            is_dynamic=False,
            parse_error=f"Unsupported AST node for import: {type(node).__name__}",
            **base_kwargs,
        )

    # --------------------------------------------------------
    # Dynamic Import Detection (Existing Tree-sitter Tree)
    # --------------------------------------------------------

    def detect_dynamic_imports(
        self,
        parse_result: ParseResult,
        existing_imports: Sequence[ParsedImport] = (),
    ) -> list[ParsedImport]:
        """
        Inspect an existing Tree-sitter ParseResult for statically identifiable
        dynamic import calls without re-parsing the source file.
        """
        importlib_aliases, import_module_aliases = self._collect_dynamic_aliases(
            existing_imports
        )

        detected: list[ParsedImport] = []
        stack = [parse_result.root_node]

        while stack:
            node = stack.pop()

            if node.type == "call":
                parsed_call = self._inspect_dynamic_call(
                    node,
                    importlib_aliases,
                    import_module_aliases,
                )
                if parsed_call is not None:
                    detected.append(parsed_call)

            stack.extend(reversed(node.children))

        detected.sort(key=lambda item: (item.start_byte, item.end_byte))
        return detected

    @staticmethod
    def _collect_dynamic_aliases(
        existing_imports: Sequence[ParsedImport],
    ) -> tuple[set[str], set[str]]:
        importlib_aliases: set[str] = {"importlib"}
        import_module_aliases: set[str] = set()

        for parsed in existing_imports:
            if parsed.parse_error:
                continue
            if not parsed.is_from:
                for sym in parsed.symbols:
                    if sym.name == "importlib":
                        importlib_aliases.add(sym.alias or "importlib")
            elif parsed.level == 0 and parsed.module == "importlib":
                for sym in parsed.symbols:
                    if sym.name == "import_module":
                        import_module_aliases.add(sym.alias or "import_module")

        return importlib_aliases, import_module_aliases

    def _inspect_dynamic_call(
        self,
        call_node,
        importlib_aliases: set[str],
        import_module_aliases: set[str],
    ) -> ParsedImport | None:
        function_node = call_node.child_by_field_name("function")
        if function_node is None:
            return None

        is_import_module_call = False
        is_builtin_import = False

        if function_node.type == "identifier":
            fn_name = self._node_text(function_node)
            if fn_name == "__import__":
                is_builtin_import = True
            elif fn_name in import_module_aliases:
                is_import_module_call = True
            else:
                return None

        elif function_node.type == "attribute":
            obj_node = function_node.child_by_field_name("object")
            attr_node = function_node.child_by_field_name("attribute")
            if obj_node is None or attr_node is None:
                return None
            if (
                obj_node.type == "identifier"
                and self._node_text(obj_node) in importlib_aliases
                and self._node_text(attr_node) == "import_module"
            ):
                is_import_module_call = True
            else:
                return None
        else:
            return None

        args_node = call_node.child_by_field_name("arguments")
        if args_node is None:
            return None

        positional_args: list = []
        keyword_args: dict[str, object] = {}

        for child in args_node.named_children:
            if child.type == "keyword_argument":
                key_node = child.child_by_field_name("name")
                val_node = child.child_by_field_name("value")
                if key_node is not None and val_node is not None:
                    keyword_args[self._node_text(key_node)] = val_node
            elif child.type != "comment":
                positional_args.append(child)

        name_arg_node = positional_args[0] if positional_args else keyword_args.get("name")
        target_str = (
            self._extract_static_string(name_arg_node)
            if name_arg_node is not None
            else None
        )

        package_str: str | None = None
        if is_import_module_call:
            pkg_node = (
                positional_args[1]
                if len(positional_args) >= 2
                else keyword_args.get("package")
            )
            if pkg_node is not None:
                package_str = self._extract_static_string(pkg_node)

        statement = self._node_text(call_node)
        start_line = call_node.start_point.row + 1
        end_line = call_node.end_point.row + 1

        if target_str is None or not target_str.strip():
            return ParsedImport(
                statement=statement,
                is_from=False,
                module=None,
                level=0,
                symbols=(),
                is_star=False,
                is_dynamic=True,
                start_line=start_line,
                end_line=end_line,
                start_byte=call_node.start_byte,
                end_byte=call_node.end_byte,
                parse_error=(
                    "Dynamic import target cannot be statically determined."
                ),
            )

        target_str = target_str.strip()

        if is_import_module_call and target_str.startswith("."):
            leading_dots = len(target_str) - len(target_str.lstrip("."))
            remainder = target_str[leading_dots:] or None

            if package_str:
                # Resolve relative dynamic import using explicit static package arg.
                pkg_parts = package_str.strip().split(".")
                up_count = leading_dots - 1
                if up_count < len(pkg_parts):
                    base_parts = pkg_parts[: len(pkg_parts) - up_count]
                    combined = (
                        f"{'.'.join(base_parts)}.{remainder}"
                        if remainder
                        else ".".join(base_parts)
                    )
                    return ParsedImport(
                        statement=statement,
                        is_from=False,
                        module=combined,
                        level=0,
                        symbols=(ImportedSymbol(name=combined),),
                        is_star=False,
                        is_dynamic=True,
                        start_line=start_line,
                        end_line=end_line,
                        start_byte=call_node.start_byte,
                        end_byte=call_node.end_byte,
                    )

            return ParsedImport(
                statement=statement,
                is_from=True,
                module=remainder,
                level=leading_dots,
                symbols=(),
                is_star=False,
                is_dynamic=True,
                start_line=start_line,
                end_line=end_line,
                start_byte=call_node.start_byte,
                end_byte=call_node.end_byte,
            )

        # Standard static-string dynamic import (`import_module("a.b")` or `__import__("a.b")`).
        # For `__import__("a.b")` without fromlist, Python binds `a`, while the
        # referenced module string is still `"a.b"`.
        _ = is_builtin_import
        return ParsedImport(
            statement=statement,
            is_from=False,
            module=target_str,
            level=0,
            symbols=(ImportedSymbol(name=target_str),),
            is_star=False,
            is_dynamic=True,
            start_line=start_line,
            end_line=end_line,
            start_byte=call_node.start_byte,
            end_byte=call_node.end_byte,
        )

    @staticmethod
    def _node_text(node) -> str:
        return node.text.decode("utf-8", errors="replace")

    def _extract_static_string(self, node) -> str | None:
        if node.type not in {"string", "concatenated_string"}:
            return None
        text = self._node_text(node)
        try:
            parsed = ast.parse(text, mode="eval")
        except SyntaxError:
            return None
        if isinstance(parsed.body, ast.Constant) and isinstance(
            parsed.body.value, str
        ):
            return parsed.body.value
        return None

    # --------------------------------------------------------
    # Resolution Entry Points
    # --------------------------------------------------------

    def resolve_file_imports(
        self,
        source_file: str,
        imports: Sequence[ImportStatement],
        discovery: ModuleDiscoveryResult,
        parse_result: ParseResult | None = None,
    ) -> FileImportResolution:
        """Parse and resolve all static and detectable dynamic imports in a file."""
        source_mod = discovery.get_by_path(source_file)
        source_module_name = source_mod.module_name if source_mod else source_file

        parsed_static = [self.parse_import_statement(stmt) for stmt in imports]
        parsed_dynamic = (
            self.detect_dynamic_imports(parse_result, parsed_static)
            if parse_result is not None
            else []
        )

        all_parsed = sorted(
            [*parsed_static, *parsed_dynamic],
            key=lambda p: (p.start_line, p.start_byte, p.end_byte),
        )

        resolved: list[ResolvedImport] = []
        unresolved: list[UnresolvedImport] = []

        for parsed in all_parsed:
            res_items, unres_items = self.resolve_parsed_import(
                parsed_import=parsed,
                source_file=source_file,
                discovery=discovery,
            )
            resolved.extend(res_items)
            unresolved.extend(unres_items)

        return FileImportResolution(
            source_file=source_file,
            source_module=source_module_name,
            parsed_imports=tuple(all_parsed),
            resolved_imports=tuple(resolved),
            unresolved_imports=tuple(unresolved),
        )

    def resolve_parsed_import(
        self,
        parsed_import: ParsedImport,
        source_file: str,
        discovery: ModuleDiscoveryResult,
    ) -> tuple[list[ResolvedImport], list[UnresolvedImport]]:
        """Resolve a single ParsedImport into ResolvedImport / UnresolvedImport items."""
        source_mod = discovery.get_by_path(source_file)
        source_module = source_mod.module_name if source_mod else source_file

        if parsed_import.parse_error is not None:
            if parsed_import.is_dynamic:
                resolved = ResolvedImport(
                    source_file=source_file,
                    source_module=source_module,
                    target_module="<dynamic>",
                    target_file=None,
                    dependency_kind=DependencyKind.DYNAMIC,
                    status=ResolutionStatus.DYNAMIC,
                    statement=parsed_import.statement,
                    imported_symbols=(),
                    relative_level=parsed_import.level,
                    start_line=parsed_import.start_line,
                    end_line=parsed_import.end_line,
                    start_byte=parsed_import.start_byte,
                    end_byte=parsed_import.end_byte,
                    note=parsed_import.parse_error,
                )
                unresolved = UnresolvedImport(
                    source_file=source_file,
                    source_module=source_module,
                    target_module="<dynamic>",
                    statement=parsed_import.statement,
                    relative_level=parsed_import.level,
                    reason=parsed_import.parse_error,
                    status=ResolutionStatus.DYNAMIC,
                    start_line=parsed_import.start_line,
                    end_line=parsed_import.end_line,
                    start_byte=parsed_import.start_byte,
                    end_byte=parsed_import.end_byte,
                )
                return [resolved], [unresolved]

            unresolved = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module="",
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=parsed_import.parse_error,
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return [], [unresolved]

        if parsed_import.level > 0:
            return self._resolve_relative_import(
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                source_mod=source_mod,
                discovery=discovery,
            )

        if not parsed_import.is_from:
            return self._resolve_direct_import(
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
            )

        return self._resolve_absolute_from_import(
            parsed_import=parsed_import,
            source_file=source_file,
            source_module=source_module,
            discovery=discovery,
        )

    # --------------------------------------------------------
    # Internal Resolution Helpers
    # --------------------------------------------------------

    def _resolve_direct_import(
        self,
        parsed_import: ParsedImport,
        source_file: str,
        source_module: str,
        discovery: ModuleDiscoveryResult,
    ) -> tuple[list[ResolvedImport], list[UnresolvedImport]]:
        resolved: list[ResolvedImport] = []
        unresolved: list[UnresolvedImport] = []

        for sym in parsed_import.symbols:
            target_module = sym.name
            res, unres = self._classify_absolute_target(
                target_module=target_module,
                imported_symbols=(sym,),
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=(
                    "Statically resolved from dynamic import call."
                    if parsed_import.is_dynamic
                    else None
                ),
            )
            if res is not None:
                resolved.append(res)
            if unres is not None:
                unresolved.append(unres)

        return resolved, unresolved

    def _resolve_absolute_from_import(
        self,
        parsed_import: ParsedImport,
        source_file: str,
        source_module: str,
        discovery: ModuleDiscoveryResult,
    ) -> tuple[list[ResolvedImport], list[UnresolvedImport]]:
        base_module = parsed_import.module
        if not base_module:
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module="",
                statement=parsed_import.statement,
                relative_level=0,
                reason="Missing module name in 'from' import.",
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return [], [unres]

        if parsed_import.is_star:
            res, unres = self._classify_absolute_target(
                target_module=base_module,
                imported_symbols=(ImportedSymbol(name="*"),),
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=(
                    "Star import; individual imported symbols cannot be "
                    "statically enumerated."
                ),
            )
            return ([res] if res else []), ([unres] if unres else [])

        # Group imported symbols by resolved target module.
        # If `base_module.sym_name` exists as an internal submodule/subpackage,
        # prefer that submodule target over `base_module`.
        grouped_targets: dict[str, list[ImportedSymbol]] = defaultdict(list)
        target_order: list[str] = []

        for sym in parsed_import.symbols:
            candidate_submodule = f"{base_module}.{sym.name}"
            if candidate_submodule in discovery.by_name:
                chosen_target = candidate_submodule
            else:
                chosen_target = base_module

            if chosen_target not in grouped_targets:
                target_order.append(chosen_target)
            grouped_targets[chosen_target].append(sym)

        resolved: list[ResolvedImport] = []
        unresolved: list[UnresolvedImport] = []

        for target_module in target_order:
            syms = tuple(grouped_targets[target_module])
            res, unres = self._classify_absolute_target(
                target_module=target_module,
                imported_symbols=syms,
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=None,
            )
            if res is not None:
                resolved.append(res)
            if unres is not None:
                unresolved.append(unres)

        return resolved, unresolved

    def _resolve_relative_import(
        self,
        parsed_import: ParsedImport,
        source_file: str,
        source_module: str,
        source_mod,
        discovery: ModuleDiscoveryResult,
    ) -> tuple[list[ResolvedImport], list[UnresolvedImport]]:
        attempted_target = (
            f"{'.' * parsed_import.level}{parsed_import.module or ''}"
        )

        if source_mod is None:
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=attempted_target,
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=(
                    "Cannot resolve relative import for file outside discovered "
                    "Python import roots."
                ),
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return [], [unres]

        if source_mod.kind in (
            ModuleKind.PACKAGE,
            ModuleKind.NAMESPACE_PACKAGE,
        ):
            anchor_parts = source_mod.module_name.split(".")
        else:
            anchor_parts = (
                source_mod.package_name.split(".")
                if source_mod.package_name
                else []
            )

        up_count = parsed_import.level - 1
        if not anchor_parts or up_count >= len(anchor_parts):
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=attempted_target,
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=(
                    "Relative import level exceeds enclosing package hierarchy."
                ),
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return [], [unres]

        base_parts = anchor_parts[: len(anchor_parts) - up_count]
        if parsed_import.module:
            base_target = ".".join(
                [*base_parts, *parsed_import.module.split(".")]
            )
        else:
            base_target = ".".join(base_parts)

        # Dynamic relative import without symbol list (e.g. `import_module(".sub")`).
        if parsed_import.is_dynamic and not parsed_import.symbols:
            res, unres = self._resolve_internal_target(
                target_module=base_target,
                imported_symbols=(),
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note="Statically resolved from relative dynamic import.",
            )
            return ([res] if res else []), ([unres] if unres else [])

        if parsed_import.is_star:
            res, unres = self._resolve_internal_target(
                target_module=base_target,
                imported_symbols=(ImportedSymbol(name="*"),),
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=(
                    "Star import; individual imported symbols cannot be "
                    "statically enumerated."
                ),
            )
            return ([res] if res else []), ([unres] if unres else [])

        grouped_targets: dict[str, list[ImportedSymbol]] = defaultdict(list)
        target_order: list[str] = []

        for sym in parsed_import.symbols:
            candidate_submodule = f"{base_target}.{sym.name}"
            if candidate_submodule in discovery.by_name:
                chosen_target = candidate_submodule
            else:
                chosen_target = base_target

            if chosen_target not in grouped_targets:
                target_order.append(chosen_target)
            grouped_targets[chosen_target].append(sym)

        resolved: list[ResolvedImport] = []
        unresolved: list[UnresolvedImport] = []

        for target_module in target_order:
            syms = tuple(grouped_targets[target_module])
            # A namespace package has no __init__.py to export non-submodule names.
            target_disc = discovery.by_name.get(target_module)
            if (
                target_disc is not None
                and target_disc.kind == ModuleKind.NAMESPACE_PACKAGE
                and parsed_import.module is None
            ):
                missing_names = ", ".join(s.name for s in syms)
                unresolved.append(
                    UnresolvedImport(
                        source_file=source_file,
                        source_module=source_module,
                        target_module=f"{target_module}.{syms[0].name}",
                        statement=parsed_import.statement,
                        relative_level=parsed_import.level,
                        reason=(
                            f"Submodule '{missing_names}' not found inside "
                            f"namespace package '{target_module}'."
                        ),
                        status=ResolutionStatus.UNRESOLVED,
                        start_line=parsed_import.start_line,
                        end_line=parsed_import.end_line,
                        start_byte=parsed_import.start_byte,
                        end_byte=parsed_import.end_byte,
                    )
                )
                continue

            res, unres = self._resolve_internal_target(
                target_module=target_module,
                imported_symbols=syms,
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=None,
            )
            if res is not None:
                resolved.append(res)
            if unres is not None:
                unresolved.append(unres)

        return resolved, unresolved

    def _resolve_internal_target(
        self,
        target_module: str,
        imported_symbols: tuple[ImportedSymbol, ...],
        parsed_import: ParsedImport,
        source_file: str,
        source_module: str,
        discovery: ModuleDiscoveryResult,
        extra_note: str | None,
    ) -> tuple[ResolvedImport | None, UnresolvedImport | None]:
        mod = discovery.by_name.get(target_module)
        if mod is None:
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=(
                    f"Internal target module '{target_module}' was not found "
                    "in discovered repository modules."
                ),
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return None, unres

        if mod.is_ambiguous:
            ambiguity = discovery.ambiguous_modules.get(target_module)
            reason = (
                ambiguity.reason
                if ambiguity
                else f"Target module '{target_module}' is ambiguous across import roots."
            )
            res = ResolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                target_file=None,
                dependency_kind=DependencyKind.INTERNAL,
                status=ResolutionStatus.AMBIGUOUS,
                statement=parsed_import.statement,
                imported_symbols=imported_symbols,
                relative_level=parsed_import.level,
                candidate_files=mod.candidate_paths,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
                note=reason,
            )
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=reason,
                status=ResolutionStatus.AMBIGUOUS,
                candidate_files=mod.candidate_paths,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return res, unres

        note = extra_note
        if mod.kind == ModuleKind.NAMESPACE_PACKAGE and note is None:
            note = "Resolved to internal namespace package."

        res = ResolvedImport(
            source_file=source_file,
            source_module=source_module,
            target_module=target_module,
            target_file=mod.file_path,
            dependency_kind=DependencyKind.INTERNAL,
            status=ResolutionStatus.RESOLVED,
            statement=parsed_import.statement,
            imported_symbols=imported_symbols,
            relative_level=parsed_import.level,
            start_line=parsed_import.start_line,
            end_line=parsed_import.end_line,
            start_byte=parsed_import.start_byte,
            end_byte=parsed_import.end_byte,
            note=note,
        )
        return res, None

    def _classify_absolute_target(
        self,
        target_module: str,
        imported_symbols: tuple[ImportedSymbol, ...],
        parsed_import: ParsedImport,
        source_file: str,
        source_module: str,
        discovery: ModuleDiscoveryResult,
        extra_note: str | None,
    ) -> tuple[ResolvedImport | None, UnresolvedImport | None]:
        # 1. Repository-internal resolution always takes precedence.
        if target_module in discovery.by_name:
            return self._resolve_internal_target(
                target_module=target_module,
                imported_symbols=imported_symbols,
                parsed_import=parsed_import,
                source_file=source_file,
                source_module=source_module,
                discovery=discovery,
                extra_note=extra_note,
            )

        top_level = target_module.split(".", 1)[0]

        if top_level in discovery.by_name:
            unres = UnresolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                statement=parsed_import.statement,
                relative_level=parsed_import.level,
                reason=(
                    f"Root package '{top_level}' exists in repository, but "
                    f"submodule '{target_module}' was not found."
                ),
                status=ResolutionStatus.UNRESOLVED,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
            )
            return None, unres

        # 2. Standard library check.
        if top_level in self._stdlib_names:
            res = ResolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                target_file=None,
                dependency_kind=DependencyKind.STANDARD_LIBRARY,
                status=ResolutionStatus.RESOLVED,
                statement=parsed_import.statement,
                imported_symbols=imported_symbols,
                relative_level=0,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
                note=extra_note,
            )
            return res, None

        # 3. External distribution check (repository manifests first, then installed metadata).
        matched_dist, dist_note = self._match_external_distribution(top_level)
        if matched_dist is not None:
            combined_note = (
                f"{extra_note} {dist_note}".strip()
                if extra_note and dist_note
                else (extra_note or dist_note)
            )
            res = ResolvedImport(
                source_file=source_file,
                source_module=source_module,
                target_module=target_module,
                target_file=None,
                dependency_kind=DependencyKind.EXTERNAL,
                status=ResolutionStatus.RESOLVED,
                statement=parsed_import.statement,
                imported_symbols=imported_symbols,
                relative_level=0,
                matched_distribution=matched_dist,
                start_line=parsed_import.start_line,
                end_line=parsed_import.end_line,
                start_byte=parsed_import.start_byte,
                end_byte=parsed_import.end_byte,
                note=combined_note,
            )
            return res, None

        # 4. No evidence of internal, stdlib, or declared/installed external package.
        unres = UnresolvedImport(
            source_file=source_file,
            source_module=source_module,
            target_module=target_module,
            statement=parsed_import.statement,
            relative_level=0,
            reason=(
                f"Module '{target_module}' is not an internal repository module, "
                "standard-library module, or declared/installed external package."
            ),
            status=ResolutionStatus.UNRESOLVED,
            start_line=parsed_import.start_line,
            end_line=parsed_import.end_line,
            start_byte=parsed_import.start_byte,
            end_byte=parsed_import.end_byte,
        )
        return None, unres

    def _match_external_distribution(
        self,
        top_level_import: str,
    ) -> tuple[str | None, str | None]:
        norm_import = normalize_distribution_name(top_level_import)

        if norm_import in self._declared_distributions:
            return norm_import, None

        mapped_candidates = _COMMON_IMPORT_TO_DISTRIBUTIONS.get(
            top_level_import.lower(), ()
        )
        for candidate_dist in mapped_candidates:
            if candidate_dist in self._declared_distributions:
                return candidate_dist, None

        if self._use_installed_metadata:
            installed_map = self._get_installed_distributions()
            installed_dists = installed_map.get(top_level_import) or installed_map.get(
                top_level_import.lower()
            )
            if installed_dists:
                return (
                    normalize_distribution_name(installed_dists[0]),
                    "Matched installed package metadata (not declared in repository manifests).",
                )

        return None, None

    def _get_installed_distributions(self) -> dict[str, tuple[str, ...]]:
        if self._installed_top_level_map is None:
            try:
                raw_map = importlib.metadata.packages_distributions()
                self._installed_top_level_map = {
                    k: tuple(sorted(v))
                    for k, v in raw_map.items()
                }
            except Exception:
                self._installed_top_level_map = {}
        return self._installed_top_level_map

