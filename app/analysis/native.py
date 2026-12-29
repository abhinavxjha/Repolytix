"""Static import resolution. Only link to known paths, never load project code."""
import posixpath as pp
import re
import tomllib
from collections import defaultdict

from app.analysis.import_resolver import FileImportResolution
from app.analysis.models import DependencyKind, ResolutionStatus, ResolvedImport, UnresolvedImport
from app.ingestion.inspector import RepositoryInspector
from app.parsing.parser import ParserError
from app.analysis.scripts import script_language
from app.ingestion.catalog import EXTRA

RULES = {
    "markup": (".html .htm .svelte .vue .astro", r"""(?:<(?:script|link)\b[^>]*?\b(?:src|href)\s*=\s*['"](?:\{\{\s*['"])?|(?:import|export)\s+(?:.*?\s+from\s+)?['"])([^'"\s{}?#]+)"""),
    "powershell": (".ps1 .psm1", r"""(?i)(?:(?:Import-Module|\.|&)\s+|.*?Join-Path\s+\$PSScriptRoot\s+)['"]?(?:\$PSScriptRoot[/\\])?([\w./\\-]+)"""),
    "nix": (".nix", r"""(?:[\w.-]+\s*=\s*)?import\s+([\w./-]+)"""),
    "julia": (".jl", r"""(?:include\("|(?:using|import)\s+)([\w./-]+)"""),
    "solidity": (".sol", r"""import\s+(?:.*?\s+from\s+)?['"]([^'"]+)"""),
    "ocaml": (".ml .mli", r"(?:open|include)\s+([\w.]+)"),
    "erlang": (".erl .hrl", r'-include(?:_lib)?\("([^"]+)'),
    "gdscript": (".gd", r"""(?:.*?\b(?:preload|load)\(|extends\s+)['"](?:res://)?([^'"]+)"""),
    "d": (".d", r"(?:public\s+)?import\s+([\w.]+)"),
    "crystal": (".cr", r"""require\s+['"]([^'"]+)"""),

    "include": (".c .h .cc .cpp .cxx .hpp .hh .hxx .m .mm .cu .cuh", r'#\s*(?:include|import)\s*[<"]([^>"]+)'),
    "namespace": (".java .kt .kts .scala .sc .groovy .swift .cs .fs .fsx .vb", r'(?:import|using|open|Imports)\s+(?:static\s+)?([\w.*]+)'),
    "ruby": (".rb", r"""require(?:_relative)?\s*\(?['"]([^'"]+)"""),
    "php": (".php .phtml", r"""(?:use\s+|(?:require|include)(?:_once)?\s*\(?\s*['"])([\w./\\-]+)"""),
    "dart": (".dart", r"""(?:import|export|part)\s+['"]([^'"]+)"""),
    "shell": (".sh .bash .zsh", r"""(?:source|\.)\s+['"]?([\w./-]+)"""),
    "lua": (".lua", r"""(?:local\s+\w+\s*=\s*)?require\s*\(?['"]([\w./-]+)"""),
    "style": (".css .scss .less .sass", r"""@(?:import|use|forward)\s+(?:url\()?['"]([^'"]+)"""),
    "zig": (".zig", r"""(?:pub\s+)?const\s+\w+\s*=\s*@import\("([^"]+)"""),
    "elixir": (".ex .exs", r"(?:alias|use|import|require)\s+([\w.]+)"),
    "haskell": (".hs .lhs .elm", r"import\s+(?:qualified\s+)?([\w.]+)"),
    "r": (".r", r"""(?:library|require)\s*\(['"]?([\w.]+)"""),
    "perl": (".pl .pm", r"use\s+([\w:]+)"),
    "proto": (".proto", r'import\s+(?:public\s+)?"([^"]+)'),
    "go": (".go", r'import\s+(?:[\w.]+\s+)?"([^"]+)'),
    "rust": (".rs", r"(?:pub(?:\([^)]*\))?\s+)?(?:mod|use|extern crate)\s+([\w:]+)"),
}
BY_EXT = {ext: (group, re.compile(pattern)) for group, (extensions, pattern) in RULES.items()
          for ext in extensions.split()}


def native_language(path):
    ext = pp.splitext(path)[1].lower()
    if ext in BY_EXT:
        return RepositoryInspector.LANGUAGE_MAP.get(ext, EXTRA.get(ext, BY_EXT[ext][0])).lower()


def rust_paths(node, prefix=()):
    if node.type == "scoped_use_list":
        path = node.child_by_field_name("path")
        if path:
            prefix += tuple(path.text.decode().split("::"))
        node = node.child_by_field_name("list")
    if not node:
        return
    if node.type == "use_list":
        for child in node.named_children:
            yield from rust_paths(child, prefix)
    elif node.type == "use_as_clause":
        yield from rust_paths(node.child_by_field_name("path"), prefix)
    elif node.type not in ("line_comment", "block_comment"):
        yield "::".join((*prefix, node.text.decode())).strip(":")


def imports(data, group, rule, parser):
    if group == "rust":
        try:
            root = parser.parse(data, "rust").root_node
            stack = [root]
            while stack:
                node = stack.pop()
                if node.type in {"source_file", "declaration_list", "block", "impl_item", "function_item"}:
                    stack.extend(reversed(node.named_children))
                elif node.type == "mod_item" and node.child_by_field_name("body"):
                    stack.append(node.child_by_field_name("body"))
                elif node.type in {"mod_item", "use_declaration", "extern_crate_declaration"}:
                    arg = node.child_by_field_name("argument") or node.child_by_field_name("name")
                    if arg:
                        for spec in rust_paths(arg):
                            yield spec, node.text.decode(), node.start_point.row + 1, node.start_byte, node.type == "mod_item"
            return
        except (ParserError, RecursionError):
            pass
    block = False
    offset = 0
    for number, raw in enumerate(data.splitlines(keepends=True), 1):
        line = raw.decode("utf8", "replace").strip()
        start = offset
        offset += len(raw)
        if group == "go":
            if re.match(r"import\s*\(", line):
                block = True
                line = line.split("(", 1)[1].strip()
            if line.startswith(")"):
                block = False
            if block:
                line = "import " + line
        if group == "markup":
            for match in rule.finditer(line):
                yield match[1], line, number, start, False
            continue
        match = rule.match(line)
        if match:
            # Path construction alone is common for test data and output files.
            if group == "powershell" and "join-path" in line.lower() and not match[1].lower().endswith((".ps1", ".psm1")):
                continue
            yield match[1], line, number, start, bool(re.match(r"(?:pub\s+)?mod ", line))


class ImportIndex:
    def __init__(self, report, read):
        self.paths = {item.path for item in report.source_files if native_language(item.path)}
        # Plain markup with no script/style references stays text-only.
        self.paths = {p for p in self.paths if not p.lower().endswith((".html", ".htm"))
                      or re.search(rb"<(?:link|script)\b", read(p), re.I)}
        self.web = self.paths | {f.path for f in report.source_files if script_language(f.path)}
        self.crates = {}
        self.go = {}
        self.aliases = defaultdict(set)
        for item in report.source_files:
            path = item.path
            folder, name = pp.split(path)
            if name == "Cargo.toml":
                try:
                    cargo = tomllib.loads(read(path).decode("utf8", "replace"))
                    package = cargo.get("package", {}).get("name", "")
                    self.crates[pp.join(folder, "src")] = cargo.get("lib", {}).get("name", package).replace("-", "_")
                except (AttributeError, ValueError, RecursionError):
                    pass
            if name == "go.mod":
                match = re.search(r"(?m)^module\s+(\S+)", read(path).decode("utf8", "replace"))
                if match:
                    self.go[match[1]] = folder
            if path in self.paths:
                group = BY_EXT[item.extension][0]
                stem = pp.splitext(path)[0]
                for key in (stem, path, folder, pp.basename(stem), name):
                    self.aliases[group, key].add(path)
                if group == "namespace":
                    text = read(path).decode("utf8", "replace")
                    ns = re.search(r"(?m)^\s*(?:package|namespace)\s+([\w.]+)", text)
                    if ns:
                        self.aliases[group, ns[1].replace(".", "/") + "/" + pp.basename(stem)].add(path)
                        self.aliases[group, ns[1].replace(".", "/")].add(path)

    def rust(self, path, spec, mod):
        parts = spec.split("::")
        first = parts[0]
        folder, filename = pp.split(path)
        root = next((d for d in self.crates if path.startswith(d + "/")), "src" if path.startswith("src/") else "")
        base = folder if filename in ("lib.rs", "main.rs", "mod.rs") else pp.splitext(path)[0]
        if first in {"std", "core", "alloc", "proc_macro", "test"} and not mod:
            return None, first, DependencyKind.STANDARD_LIBRARY
        local = mod or first in {"crate", "self", "super", self.crates.get(root)}
        if not mod:
            if first == "super" and base == root:
                return path, spec, DependencyKind.INTERNAL
            if first in {"crate", self.crates.get(root)}:
                parts.pop(0)
                base = root
            elif first == "self":
                parts.pop(0)
            elif first == "super":
                while parts and parts[0] == "super":
                    base = pp.dirname(base)
                    parts.pop(0)
            else:
                base = root
        while parts:
            stem = pp.join(base, *parts)
            for candidate in (stem + ".rs", stem + "/mod.rs"):
                if candidate in self.paths:
                    return candidate, spec, DependencyKind.INTERNAL
            parts.pop()
        if local and not mod:
            for candidate in (base + ".rs", pp.join(base, "mod.rs"), pp.join(base, "lib.rs"), pp.join(base, "main.rs")):
                if candidate in self.paths:
                    return candidate, spec, DependencyKind.INTERNAL
        return None, spec if local else first, DependencyKind.UNRESOLVED if local else DependencyKind.EXTERNAL

    def resolve(self, path, data, parser):
        group, rule = BY_EXT[pp.splitext(path)[1].lower()]
        resolved, missing, seen = [], [], set()
        for spec, statement, line, offset, mod in imports(data, group, rule, parser):
            if not spec or len(spec) > 512:
                continue
            if group == "rust":
                target, name, kind = self.rust(path, spec, mod)
                targets = [target]
            else:
                name = spec
                key = spec.replace("\\", "/")
                if group in {"namespace", "lua", "elixir", "haskell", "d", "ocaml"}:
                    key = key.removesuffix(".*").replace(".", "/")
                if group == "go":
                    for module, root in self.go.items():
                        if spec == module or spec.startswith(module + "/"):
                            key = pp.join(root, spec[len(module)+1:]).rstrip("/")
                            break
                relative = pp.normpath(pp.join(pp.dirname(path), key))
                found = self.aliases.get((group, relative)) or self.aliases.get((group, key))
                if group == "markup":
                    if key.startswith("/"):
                        found = {p for p in self.web if p == key[1:] or p.endswith(key)}
                    else:
                        for suffix in ("", ".ts", ".js", ".tsx", ".jsx", ".vue", ".svelte"):
                            if relative + suffix in self.web:
                                found = {relative + suffix}
                                break
                if not found and group == "namespace" and pp.dirname(key):
                    found = self.aliases.get((group, pp.dirname(key)))
                targets = sorted(found) if found and (len(found) == 1 or group in {"go", "namespace"}) else [None]
                kind = DependencyKind.EXTERNAL
                if spec.startswith(("./", "../")) or (group == "markup" and spec.startswith("/") and not spec.startswith("//")) or "require_relative" in statement:
                    kind = DependencyKind.UNRESOLVED
                elif (group == "go" and "." not in spec.split("/")[0]) or spec.startswith("dart:"):
                    kind = DependencyKind.STANDARD_LIBRARY
            for target in targets:
                if target == path or (target or name) in seen:
                    continue
                seen.add(target or name)
                span = dict(source_file=path, source_module=path, relative_level=0,
                            statement=statement[:512], start_line=line, end_line=line + statement.count("\n"),
                            start_byte=offset, end_byte=offset + len(statement.encode()), target_module=target or name)
                if not target and kind == DependencyKind.UNRESOLVED:
                    missing.append(UnresolvedImport(reason="No matching local module.", status=ResolutionStatus.UNRESOLVED, **span))
                else:
                    resolved.append(ResolvedImport(target_file=target, imported_symbols=(),
                        dependency_kind=DependencyKind.INTERNAL if target else kind, status=ResolutionStatus.RESOLVED, **span))
        return FileImportResolution(path, path, (), tuple(resolved), tuple(missing))
