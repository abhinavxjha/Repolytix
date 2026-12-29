"""Build a bounded text snapshot shared by import analysis, search and AI."""
import json
import re
import tempfile
import tomllib
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree

from app.ingestion.inspector import RepositoryInspector

FILE_LIMIT = 2 * 1024 * 1024
TEXT_LIMIT = 24 * 1024 * 1024
COUNT_LIMIT = 4000
EXTRA = {
    ".zig": "Zig", ".nim": "Nim", ".v": "Verilog", ".sv": "SystemVerilog",
    ".fs": "F#", ".fsx": "F#", ".vb": "Visual Basic", ".d": "D",
    ".f90": "Fortran", ".f": "Fortran", ".pas": "Pascal", ".asm": "Assembly",
    ".s": "Assembly", ".ps1": "PowerShell", ".psm1": "PowerShell", ".bat": "Batch",
    ".cmd": "Batch", ".svelte": "Svelte", ".astro": "Astro", ".cu": "CUDA",
    ".cuh": "CUDA", ".ml": "OCaml", ".mli": "OCaml", ".cr": "Crystal",
    ".rkt": "Racket", ".lisp": "Lisp", ".scm": "Scheme", ".coffee": "CoffeeScript",
    ".tf": "Terraform", ".gd": "GDScript", ".nix": "Nix", ".vhd": "VHDL",
    ".fish": "Shell", ".plsql": "SQL", ".proto": "Protobuf", ".graphql": "GraphQL",
    ".ipynb": "Jupyter", ".cjs": "JavaScript", ".pm": "Perl", ".php8": "PHP", ".phtml": "PHP",
}
FORMATS = {
    ".md": "Markdown", ".mdx": "MDX", ".markdown": "Markdown", ".rst": "reStructuredText",
    ".json": "JSON", ".jsonl": "JSON Lines", ".jsonc": "JSONC", ".toml": "TOML",
    ".yaml": "YAML", ".yml": "YAML", ".xml": "XML", ".svg": "SVG", ".csv": "CSV",
    ".tsv": "TSV", ".ini": "INI", ".cfg": "Config", ".txt": "Text", ".tex": "LaTeX",
    ".properties": "Properties", ".csproj": "MSBuild", ".lock": "Lockfile",
}
NAMES = {"dockerfile": "Dockerfile", "makefile": "Makefile", "gemfile": "Ruby",
         "cmakelists.txt": "CMake", "go.mod": "Go module", "jenkinsfile": "Groovy"}
PRIVATE = re.compile(
    r"(^|/)(\.env[^/]*|\.git|\.ssh|\.aws|\.gnupg|\.kube|\.netrc|\.npmrc|\.pypirc|\.yarnrc.*|"
    r"id_(rsa|ed25519|dsa|ecdsa).*|(credentials?|secrets?|service[-_]?account|private[-_]?key)(?:[.-].*)?|"
    r".*\.(pem|p12|pfx|key|jks|keystore|kdbx|der|crt|tfstate|tfvars))(/|$)", re.I)
TOKEN = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|gh[pousr]_[\w]{30,}|github_pat_[\w]{40,}|"
    r"AKIA[A-Z0-9]{16}|sk-[\w-]{32,}|AIza[\w-]{35}|://[^/\s:@]+:[^/\s@]+@|"
    r"""(?im:(?:(?<=^)|(?<=[{,]))\s*(?:export\s+)?['"]?[\w.-]*(?:password|api[_-]?key|secret|access[_-]?token|token)['"]?\s*[:=]\s*['"][^'"\r\n]{8,}['"])""")
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".avif", ".webp", ".pdf", ".zip", ".gz",
          ".dll", ".exe", ".so", ".woff", ".woff2", ".ttf", ".mp3", ".mp4", ".wasm", ".pyc", ".db"}
MANIFESTS = {"cargo.toml", "package.json", "composer.json", "go.mod", "pom.xml",
             "requirements.txt", "pyproject.toml", "gemfile", "build.gradle", "build.gradle.kts"}


def packages(name, text):
    """Extract names only. Never evaluate build scripts or fetch packages."""
    if name in {"cargo.toml", "pyproject.toml"}:
        data = tomllib.loads(text)
        for group in [data, data.get("workspace", {}), *data.get("target", {}).values(),
                      data.get("tool", {}).get("poetry", {})]:
            for key in ("dependencies", "dev-dependencies", "build-dependencies"):
                yield from group.get(key, {})
        for dep in data.get("project", {}).get("dependencies", []):
            yield re.split(r"[\s<>=~!;\[]", dep)[0]
    elif name in {"package.json", "composer.json"}:
        data = json.loads(text)
        for key in ("dependencies", "devDependencies", "peerDependencies", "optionalDependencies", "require", "require-dev"):
            yield from data.get(key, {})
    elif name == "pom.xml" or name.endswith(".csproj"):
        if "<!DOCTYPE" not in text and "<!ENTITY" not in text:
            root = ElementTree.fromstring(text)
            for item in root.iterfind(".//{*}dependency/{*}artifactId"):
                yield item.text
            for item in root.iterfind(".//{*}PackageReference"):
                yield item.get("Include")
    else:
        pattern = {
            "go.mod": r"^\s*(?:require\s+)?([\w./-]+)\s+v\d",
            "requirements.txt": r"^\s*([\w.-]+)(?=[\s<>=~!;\[]|$)",
            "gemfile": r"""^\s*gem\s+['"]([\w.-]+)""",
        }.get(name, r"""^\s*(?:implementation|api|testImplementation)\s*\(?['"]([\w.-]+:[\w.-]+)""")
        yield from re.findall(pattern, text, re.M)


def read_text(path, item):
    if PRIVATE.search(item.path):
        return None, "Sensitive path"
    if item.extension in BINARY:
        return None, "Binary asset"
    if item.size_bytes > FILE_LIMIT:
        return None, "Over 2 MiB"
    if path.name.lower() in {"cargo.lock", "yarn.lock", "package-lock.json", "pnpm-lock.yaml", "go.sum"} or ".min." in path.name:
        return None, "Generated file"
    try:
        with path.open("rb") as stream:
            data = stream.read(FILE_LIMIT + 1)
        if len(data) > FILE_LIMIT:
            return None, "Over 2 MiB"
        text = data.decode("utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
        if re.search(r"[\x00-\x08\x0e-\x1a]", text):
            return None, "Binary data"
        if item.extension == ".ipynb":
            text = "\n\n".join("".join(cell["source"]) for cell in json.loads(text)["cells"])
        if not text.strip():
            return None, "Empty"
        if "PRIVATE KEY-----" in text:
            return None, "Private key"
        text = re.sub(r"(?im)^([ \t]*(?:export[ \t]+)?[\w.-]*(?:password|api[_-]?key|secret|token)[ \t]*[:=][ \t]*)([\w+/=-]{8,})[ \t]*$",
                      r"\1[redacted]", text)
        text = TOKEN.sub(lambda m: "[redacted]" + "\n" * m[0].count("\n"), text)
        return text, None
    except UnicodeError:
        return None, "Binary or unsupported encoding"
    except (ValueError, KeyError, TypeError, RecursionError):
        return None, "Invalid notebook"
    except OSError:
        return None, "Unreadable"


@contextmanager
def snapshot(root):
    inspector = RepositoryInspector(
        excluded_directories=RepositoryInspector.DEFAULT_EXCLUDED_DIRECTORIES - {".github"},
        max_source_file_size_bytes=FILE_LIMIT,
    )
    report = inspector.inspect(root, inventory=True)
    files, accepted, manifests = [], [], []
    sizes = Counter()
    used = 0

    def priority(item):
        name = Path(item.path).name.lower()
        return (0 if name in MANIFESTS or name.startswith("readme") else
                1 if item.language != "Text" or item.extension in EXTRA else 2, item.path)

    with tempfile.TemporaryDirectory(prefix="repolytix-index-") as tmp:
        for item in sorted(report.source_files, key=priority):
            path = Path(report.root) / item.path
            name = path.name.lower()
            language = NAMES.get(name, EXTRA.get(item.extension, FORMATS.get(item.extension, item.language)))
            if item.extension in BINARY:
                language = item.extension[1:].upper()
            source = item.language != "Text" or item.extension in EXTRA
            if source:
                sizes[language] += item.size_bytes
            row = dict(path=item.path, language=language, size=item.size_bytes, source=source)
            files.append(row)
            if len(accepted) >= COUNT_LIMIT or used + item.size_bytes > TEXT_LIMIT:
                row["reason"] = "Index budget reached"
                continue
            if path.is_symlink() or not path.resolve().is_relative_to(Path(report.root)):
                row["reason"] = "Unsafe path"
                continue
            text, reason = read_text(path, item)
            if reason:
                row["reason"] = reason
                continue
            if "[redacted]" in text:
                row["redacted"] = True
            encoded = text.encode("utf-8", "replace")
            if used + len(encoded) > TEXT_LIMIT:
                row["reason"] = "Index budget reached"
                continue
            if name in MANIFESTS or name.endswith(".csproj"):
                try:
                    names = sorted({s for s in packages(name, text) if isinstance(s, str)
                                    and re.fullmatch(r"[\w@./:-]{1,160}", s)})
                except (ValueError, TypeError, AttributeError, RecursionError, ElementTree.ParseError):
                    names = []
                manifests.append(dict(path=item.path, packages=names[:250], count=len(names)))
            target = Path(tmp) / item.path
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(encoded)
            except OSError:
                row["reason"] = "Cannot create index copy"
                continue
            used += len(encoded)
            accepted.append(replace(item, language=language, size_bytes=len(encoded)))
        coverage = dict(files=files, manifests=manifests, languages=dict(sizes.most_common()),
                        primary_language=next(iter(dict(sizes.most_common())), None),
                        excluded_directories=report.excluded_directories, symlinks=report.skipped_symlinks)
        yield replace(report, root=tmp, source_files=accepted), coverage
