"""Static JavaScript and TypeScript analysis. Never load or execute project code."""
import posixpath
from dataclasses import replace

from app.analysis.import_resolver import FileImportResolution
from app.analysis.models import (
    DependencyKind, DiscoveredModule, ModuleDiscoveryResult, ModuleKind,
    ResolutionStatus, ResolvedImport, UnresolvedImport,
)
from app.parsing.parser import ParseResult
from app.parsing.symbol_extractor import ExtractionResult, Symbol


LANGUAGES = {
    ".ts": "typescript", ".tsx": "tsx", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
}


def script_language(path: str) -> str | None:
    return LANGUAGES.get(posixpath.splitext(path)[1].lower())


def add_scripts(discovery: ModuleDiscoveryResult, paths: list[str]) -> ModuleDiscoveryResult:
    # Use full paths to distinguish index files and same-stem files in mixed projects.
    scripts = {
        path: DiscoveredModule(path, path, ".", posixpath.dirname(path), ModuleKind.MODULE)
        for path in paths
    }
    return replace(
        discovery, modules=(*discovery.modules, *scripts.values()),
        by_name={**discovery.by_name, **scripts}, by_path={**discovery.by_path, **scripts},
    )


def _imports(root):
    stack = [root]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.named_children))
        if node.type in {"import_statement", "export_statement"}:
            value = node.child_by_field_name("source")
        elif node.type == "call_expression":
            fn = node.child_by_field_name("function")
            args = node.child_by_field_name("arguments")
            if not fn or fn.type not in {"import", "identifier"} or fn.text not in {b"import", b"require"}:
                continue
            value = args.named_child(0) if args and args.named_child_count else None
        else:
            continue
        if value and value.type == "string":
            yield node, value.text[1:-1].decode("utf-8", "replace")


def _resolve(path, specifier, paths):
    base = posixpath.normpath(posixpath.join(posixpath.dirname(path), specifier))
    if base in paths:
        return base
    stem, ext = posixpath.splitext(base)
    # TypeScript frequently uses the emitted JS filename in source imports.
    for suffix in {".js": (".ts", ".tsx"), ".jsx": (".tsx",), ".mjs": (".mts",), ".cjs": (".cts",)}.get(ext, ()):
        if stem + suffix in paths:
            return stem + suffix
    for prefix in (base, posixpath.join(base, "index")):
        for suffix in LANGUAGES:
            if prefix + suffix in paths:
                return prefix + suffix
    return None


def resolve_script(path: str, parsed: ParseResult, paths: set[str]) -> FileImportResolution:
    resolved, missing = [], []
    for node, specifier in _imports(parsed.root_node):
        specifier = specifier.split("?")[0]
        if not specifier:
            continue
        local = specifier.startswith(("./", "../"))
        target = _resolve(path, specifier, paths) if local else None
        span = dict(
            source_file=path, source_module=path, relative_level=0,
            statement=node.text.decode("utf-8", "replace"),
            start_line=node.start_point.row + 1, end_line=node.end_point.row + 1,
            start_byte=node.start_byte, end_byte=node.end_byte,
        )
        if local and not target:
            # Ignore asset imports such as CSS and images.
            if not posixpath.splitext(specifier)[1] or script_language(specifier):
                missing.append(UnresolvedImport(
                    target_module=specifier, reason="No matching script in the repository.",
                    status=ResolutionStatus.UNRESOLVED, **span,
                ))
            continue
        resolved.append(ResolvedImport(
            target_module=target or specifier, target_file=target,
            dependency_kind=DependencyKind.INTERNAL if local else DependencyKind.EXTERNAL,
            status=ResolutionStatus.RESOLVED, imported_symbols=(), **span,
        ))
    return FileImportResolution(path, path, (), tuple(resolved), tuple(missing))


def script_symbols(parsed: ParseResult) -> ExtractionResult:
    symbols = []
    for outer in parsed.root_node.named_children:
        node = outer.child_by_field_name("declaration") if outer.type == "export_statement" else outer
        if not node:
            continue
        if node.type in {"lexical_declaration", "variable_declaration"}:
            if node.named_child_count != 1:
                continue
            node = node.named_child(0)
            value = node.child_by_field_name("value")
            if not value or value.type not in {"arrow_function", "function_expression"}:
                continue
        elif node.type not in {"function_declaration", "class_declaration", "generator_function_declaration"}:
            continue
        name_node = node.child_by_field_name("name")
        if not name_node:
            continue
        name = name_node.text.decode("utf-8", "replace")
        symbols.append(Symbol(
            name=name, qualified_name=name, parent=None,
            kind="class" if node.type == "class_declaration" else "function",
            start_line=outer.start_point.row + 1, end_line=outer.end_point.row + 1,
            start_byte=outer.start_byte, end_byte=outer.end_byte,
            signature=outer.text[:240].decode("utf-8", "replace").split("\n")[0],
            decorators=[], docstring=None,
        ))
    return ExtractionResult(symbols, [])
