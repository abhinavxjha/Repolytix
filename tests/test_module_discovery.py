from __future__ import annotations

from pathlib import Path

import pytest

from app.analysis.models import (
    ModuleDiscoveryError,
    ModuleKind,
)
from app.analysis.module_discovery import PythonModuleDiscovery
from app.ingestion.inspector import RepositoryReport, SourceFile


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


# ============================================================
# 1. Standard & Package Discovery
# ============================================================


def test_discover_single_python_module(tmp_path: Path):
    create_file(tmp_path, "main.py", "print('hello')\n")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("",)
    assert set(result.by_name) == {"main"}
    mod = result.by_name["main"]
    assert mod.file_path == "main.py"
    assert mod.import_root == ""
    assert mod.package_name == ""
    assert mod.kind == ModuleKind.MODULE
    assert not mod.is_stub
    assert not mod.is_ambiguous
    assert result.get_by_path("main.py") == mod


def test_discover_nested_packages_with_init(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/main.py")
    create_file(tmp_path, "app/services/__init__.py")
    create_file(tmp_path, "app/services/user_service.py")
    create_file(tmp_path, "app/services/billing/__init__.py")
    create_file(tmp_path, "app/services/billing/invoice.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("",)
    assert set(result.by_name) == {
        "app",
        "app.main",
        "app.services",
        "app.services.user_service",
        "app.services.billing",
        "app.services.billing.invoice",
    }

    pkg = result.by_name["app.services"]
    assert pkg.kind == ModuleKind.PACKAGE
    assert pkg.file_path == "app/services/__init__.py"
    assert pkg.package_name == "app"

    leaf = result.by_name["app.services.billing.invoice"]
    assert leaf.kind == ModuleKind.MODULE
    assert leaf.file_path == "app/services/billing/invoice.py"
    assert leaf.package_name == "app.services.billing"


# ============================================================
# 2. Src-Layout & Import Root Inference
# ============================================================


def test_discover_src_layout_infers_src_root_conservatively(tmp_path: Path):
    create_file(tmp_path, "pyproject.toml", "[project]\nname = 'mypkg'\n")
    create_file(tmp_path, "setup.py", "from setuptools import setup\nsetup()\n")
    create_file(tmp_path, "src/mypkg/__init__.py")
    create_file(tmp_path, "src/mypkg/core.py")
    create_file(tmp_path, "tests/test_core.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("src",)
    assert set(result.by_name) == {"mypkg", "mypkg.core"}
    assert "src.mypkg" not in result.by_name
    assert result.by_name["mypkg"].import_root == "src"
    assert result.by_name["mypkg.core"].file_path == "src/mypkg/core.py"
    assert result.skipped_paths == ("setup.py", "tests/test_core.py")


def test_src_directory_with_init_is_treated_as_root_package(tmp_path: Path):
    create_file(tmp_path, "src/__init__.py")
    create_file(tmp_path, "src/worker.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("",)
    assert set(result.by_name) == {"src", "src.worker"}
    assert result.by_name["src"].kind == ModuleKind.PACKAGE


def test_dual_layout_infers_both_roots_and_avoids_double_prefix(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/server.py")
    create_file(tmp_path, "src/lib/__init__.py")
    create_file(tmp_path, "src/lib/helpers.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("", "src")
    assert set(result.by_name) == {"app", "app.server", "lib", "lib.helpers"}
    assert "src.lib" not in result.by_name
    assert result.ambiguous_modules == {}


def test_configurable_monorepo_import_roots(tmp_path: Path):
    create_file(tmp_path, "services/auth/auth_pkg/__init__.py")
    create_file(tmp_path, "services/auth/auth_pkg/tokens.py")
    create_file(tmp_path, "services/billing/billing_pkg/__init__.py")
    create_file(tmp_path, "services/billing/billing_pkg/charge.py")
    create_file(tmp_path, "scripts/deploy.py")

    discovery = PythonModuleDiscovery(
        import_roots=["services/auth", "services/billing"]
    )
    result = discovery.discover(tmp_path)

    assert result.import_roots == ("services/auth", "services/billing")
    assert set(result.by_name) == {
        "auth_pkg",
        "auth_pkg.tokens",
        "billing_pkg",
        "billing_pkg.charge",
    }
    assert result.skipped_paths == ("scripts/deploy.py",)


def test_empty_explicit_import_roots_is_rejected():
    with pytest.raises(ModuleDiscoveryError):
        PythonModuleDiscovery(import_roots=[])


# ============================================================
# 3. Namespace Packages & Empty Directories
# ============================================================


def test_discover_namespace_packages(tmp_path: Path):
    create_file(tmp_path, "ns_pkg/sub/feature.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert set(result.by_name) == {
        "ns_pkg",
        "ns_pkg.sub",
        "ns_pkg.sub.feature",
    }
    ns_root = result.by_name["ns_pkg"]
    assert ns_root.kind == ModuleKind.NAMESPACE_PACKAGE
    assert ns_root.file_path is None
    assert ns_root.package_name == ""

    ns_sub = result.by_name["ns_pkg.sub"]
    assert ns_sub.kind == ModuleKind.NAMESPACE_PACKAGE
    assert ns_sub.file_path is None
    assert ns_sub.package_name == "ns_pkg"


def test_empty_directories_and_no_python_files(tmp_path: Path):
    (tmp_path / "empty_pkg").mkdir()
    create_file(tmp_path, "README.md", "# Empty")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ()
    assert result.modules == ()
    assert result.by_name == {}
    assert result.by_path == {}


# ============================================================
# 4. Stub (.pyi) & Precedence / Shadowing Rules
# ============================================================


def test_py_and_pyi_pair_prefers_py_without_ambiguity(tmp_path: Path):
    create_file(tmp_path, "pkg/__init__.py")
    create_file(tmp_path, "pkg/__init__.pyi")
    create_file(tmp_path, "pkg/client.py")
    create_file(tmp_path, "pkg/client.pyi")
    create_file(tmp_path, "pkg/types_only.pyi")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.ambiguous_modules == {}
    assert result.shadowed_modules == {}

    pkg = result.by_name["pkg"]
    assert pkg.file_path == "pkg/__init__.py"
    assert pkg.stub_path == "pkg/__init__.pyi"
    assert not pkg.is_stub

    client = result.by_name["pkg.client"]
    assert client.file_path == "pkg/client.py"
    assert client.stub_path == "pkg/client.pyi"
    assert not client.is_stub
    assert result.get_by_path("pkg/client.pyi") == client

    stub_only = result.by_name["pkg.types_only"]
    assert stub_only.file_path == "pkg/types_only.pyi"
    assert stub_only.stub_path == "pkg/types_only.pyi"
    assert stub_only.is_stub


def test_package_init_shadows_sibling_module_using_python_precedence(
    tmp_path: Path,
):
    create_file(tmp_path, "services.py")
    create_file(tmp_path, "services/__init__.py")
    create_file(tmp_path, "services/user.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.ambiguous_modules == {}
    assert ":services" in result.shadowed_modules
    shadowing = result.shadowed_modules[":services"]
    assert shadowing.selected_path == "services/__init__.py"
    assert shadowing.shadowed_paths == ("services.py",)

    mod = result.by_name["services"]
    assert mod.kind == ModuleKind.PACKAGE
    assert mod.file_path == "services/__init__.py"
    assert mod.shadowed_paths == ("services.py",)
    assert not mod.is_ambiguous


def test_regular_module_shadows_namespace_package_directory(tmp_path: Path):
    create_file(tmp_path, "utils.py")
    create_file(tmp_path, "utils/helpers.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.ambiguous_modules == {}
    assert ":utils" in result.shadowed_modules
    shadowing = result.shadowed_modules[":utils"]
    assert shadowing.selected_path == "utils.py"
    assert shadowing.shadowed_paths == ("utils",)

    mod = result.by_name["utils"]
    assert mod.kind == ModuleKind.MODULE
    assert mod.file_path == "utils.py"


# ============================================================
# 5. Cross-Root Ambiguity Detection
# ============================================================


def test_cross_root_duplicate_module_reports_ambiguity(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/utils.py")
    create_file(tmp_path, "src/app/__init__.py")
    create_file(tmp_path, "src/app/utils.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert result.import_roots == ("", "src")
    assert "app" in result.ambiguous_modules
    assert "app.utils" in result.ambiguous_modules

    ambiguity = result.ambiguous_modules["app.utils"]
    assert ambiguity.candidate_paths == ("app/utils.py", "src/app/utils.py")
    assert ambiguity.candidate_roots == ("", "src")

    assert result.by_name["app.utils"].is_ambiguous
    assert result.get_by_path("app/utils.py").is_ambiguous
    assert result.get_by_path("src/app/utils.py").is_ambiguous


# ============================================================
# 6. Excluded Directories, Unusual Paths & Boundaries
# ============================================================


def test_excludes_ignored_directories(tmp_path: Path):
    create_file(tmp_path, "app/main.py")
    create_file(tmp_path, ".venv/lib/site.py")
    create_file(tmp_path, "__pycache__/main.cpython-311.py")
    create_file(tmp_path, "node_modules/pkg/script.py")
    create_file(tmp_path, ".git/hooks/check.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert set(result.by_name) == {"app", "app.main"}


def test_skips_invalid_or_unimportable_module_paths(tmp_path: Path):
    create_file(tmp_path, "valid_mod.py")
    create_file(tmp_path, "my-script.py")
    create_file(tmp_path, "v1.0/helper.py")
    create_file(tmp_path, "class/keyword_mod.py")
    create_file(tmp_path, "__init__.py")

    result = PythonModuleDiscovery().discover(tmp_path)

    assert set(result.by_name) == {"valid_mod"}
    assert result.skipped_paths == (
        "__init__.py",
        "class/keyword_mod.py",
        "my-script.py",
        "v1.0/helper.py",
    )


def test_rejects_repository_boundary_escapes(tmp_path: Path):
    create_file(tmp_path, "main.py")

    bad_report_traversal = RepositoryReport(
        root=str(tmp_path),
        total_files=1,
        total_directories=0,
        total_size_bytes=10,
        languages={"Python": 1},
        extensions={".py": 1},
        source_files=[
            SourceFile(
                path="../outside.py",
                language="Python",
                extension=".py",
                size_bytes=10,
            )
        ],
        skipped_symlinks=0,
        skipped_large_source_files=0,
        excluded_directories=0,
    )

    with pytest.raises(ModuleDiscoveryError):
        PythonModuleDiscovery().discover_from_report(bad_report_traversal)

    bad_report_backslash = RepositoryReport(
        root=str(tmp_path),
        total_files=1,
        total_directories=0,
        total_size_bytes=10,
        languages={"Python": 1},
        extensions={".py": 1},
        source_files=[
            SourceFile(
                path="pkg\\mod.py",
                language="Python",
                extension=".py",
                size_bytes=10,
            )
        ],
        skipped_symlinks=0,
        skipped_large_source_files=0,
        excluded_directories=0,
    )

    with pytest.raises(ModuleDiscoveryError):
        PythonModuleDiscovery().discover_from_report(bad_report_backslash)

    with pytest.raises(ModuleDiscoveryError):
        PythonModuleDiscovery(import_roots=["../outside"]).discover(tmp_path)


def test_nonexistent_repository_raises_module_discovery_error(tmp_path: Path):
    with pytest.raises(ModuleDiscoveryError):
        PythonModuleDiscovery().discover(tmp_path / "does_not_exist")


# ============================================================
# 7. Determinism
# ============================================================


def test_discovery_output_is_deterministic(tmp_path: Path):
    create_file(tmp_path, "b_pkg/__init__.py")
    create_file(tmp_path, "b_pkg/z.py")
    create_file(tmp_path, "a_pkg/__init__.py")
    create_file(tmp_path, "a_pkg/m.py")

    first = PythonModuleDiscovery().discover(tmp_path)

    reversed_report = RepositoryReport(
        root=str(tmp_path),
        total_files=4,
        total_directories=2,
        total_size_bytes=0,
        languages={"Python": 4},
        extensions={".py": 4},
        source_files=[
            SourceFile(path="b_pkg/z.py", language="Python", extension=".py", size_bytes=0),
            SourceFile(path="a_pkg/m.py", language="Python", extension=".py", size_bytes=0),
            SourceFile(path="b_pkg/__init__.py", language="Python", extension=".py", size_bytes=0),
            SourceFile(path="a_pkg/__init__.py", language="Python", extension=".py", size_bytes=0),
        ],
        skipped_symlinks=0,
        skipped_large_source_files=0,
        excluded_directories=0,
    )
    second = PythonModuleDiscovery().discover_from_report(reversed_report)

    assert first.to_dict() == second.to_dict()

