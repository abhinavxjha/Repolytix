from __future__ import annotations

from pathlib import Path

import pytest

from app.analysis.import_resolver import (
    PythonImportResolver,
    StaticManifestLoader,
)
from app.analysis.models import (
    DependencyKind,
    ExternalPackageDependency,
    ImportedSymbol,
    ResolutionStatus,
)
from app.analysis.module_discovery import PythonModuleDiscovery
from app.parsing.parser import ParserService
from app.parsing.symbol_extractor import ImportStatement, SymbolExtractor


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def resolve_repo_file(
    repo_root: Path,
    relative_path: str,
    resolver: PythonImportResolver | None = None,
    include_parse_tree: bool = True,
):
    discovery = PythonModuleDiscovery().discover(repo_root)
    if resolver is None:
        manifests = StaticManifestLoader().load(repo_root)
        resolver = PythonImportResolver(
            external_packages=manifests,
            use_installed_metadata=False,
        )

    source = (repo_root / relative_path).read_text(encoding="utf-8")
    parse_result = ParserService().parse(source, "python")
    extraction = SymbolExtractor().extract(parse_result)

    return resolver.resolve_file_imports(
        source_file=relative_path,
        imports=extraction.imports,
        discovery=discovery,
        parse_result=parse_result if include_parse_tree else None,
    )


# ============================================================
# 1. Direct, Aliased, From, Multiple, Package & Star Imports
# ============================================================


def test_direct_and_aliased_imports(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/services/__init__.py")
    create_file(tmp_path, "app/services/user_service.py", "class UserService:\n    pass\n")
    create_file(
        tmp_path,
        "app/main.py",
        (
            "import os\n"
            "import json, sys\n"
            "import numpy as np\n"
            "import app.services.user_service\n"
            "import app.services.user_service as us\n"
        ),
    )
    create_file(tmp_path, "requirements.txt", "numpy>=1.26\n")

    res = resolve_repo_file(tmp_path, "app/main.py")

    assert res.unresolved_imports == ()
    targets = [(r.target_module, r.dependency_kind, r.target_file) for r in res.resolved_imports]
    assert targets == [
        ("os", DependencyKind.STANDARD_LIBRARY, None),
        ("json", DependencyKind.STANDARD_LIBRARY, None),
        ("sys", DependencyKind.STANDARD_LIBRARY, None),
        ("numpy", DependencyKind.EXTERNAL, None),
        ("app.services.user_service", DependencyKind.INTERNAL, "app/services/user_service.py"),
        ("app.services.user_service", DependencyKind.INTERNAL, "app/services/user_service.py"),
    ]
    assert res.resolved_imports[3].imported_symbols == (ImportedSymbol("numpy", "np"),)
    assert res.resolved_imports[3].matched_distribution == "numpy"
    assert res.resolved_imports[5].imported_symbols == (
        ImportedSymbol("app.services.user_service", "us"),
    )


def test_from_imports_distinguish_submodules_from_symbols(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/services/__init__.py", "HELPER = 1\n")
    create_file(
        tmp_path,
        "app/services/user_service.py",
        "class UserService:\n    pass\nclass AdminUser:\n    pass\n",
    )
    create_file(
        tmp_path,
        "app/main.py",
        (
            "from os import path, getcwd\n"
            "from app import services\n"
            "from app.services import user_service, HELPER\n"
            "from app.services.user_service import UserService as Service, AdminUser\n"
        ),
    )

    res = resolve_repo_file(tmp_path, "app/main.py")

    assert res.unresolved_imports == ()
    assert len(res.resolved_imports) == 5

    os_imp, pkg_imp, submod_imp, pkg_sym_imp, mod_syms_imp = res.resolved_imports

    assert os_imp.target_module == "os"
    assert os_imp.dependency_kind == DependencyKind.STANDARD_LIBRARY
    assert os_imp.imported_symbols == (
        ImportedSymbol("path"),
        ImportedSymbol("getcwd"),
    )

    assert pkg_imp.target_module == "app.services"
    assert pkg_imp.target_file == "app/services/__init__.py"

    assert submod_imp.target_module == "app.services.user_service"
    assert submod_imp.target_file == "app/services/user_service.py"
    assert submod_imp.imported_symbols == (ImportedSymbol("user_service"),)

    assert pkg_sym_imp.target_module == "app.services"
    assert pkg_sym_imp.target_file == "app/services/__init__.py"
    assert pkg_sym_imp.imported_symbols == (ImportedSymbol("HELPER"),)

    assert mod_syms_imp.target_module == "app.services.user_service"
    assert mod_syms_imp.imported_symbols == (
        ImportedSymbol("UserService", "Service"),
        ImportedSymbol("AdminUser", None),
    )


def test_star_and_multiline_imports(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/services/__init__.py")
    create_file(tmp_path, "app/services/user_service.py")
    create_file(
        tmp_path,
        "app/main.py",
        (
            "from app.services import *\n"
            "from app.services.user_service import (\n"
            "    UserService,\n"
            "    AdminUser as Admin,\n"
            ")\n"
        ),
    )

    res = resolve_repo_file(tmp_path, "app/main.py")

    assert res.unresolved_imports == ()
    assert len(res.resolved_imports) == 2

    star_imp, multi_imp = res.resolved_imports
    assert star_imp.target_module == "app.services"
    assert star_imp.target_file == "app/services/__init__.py"
    assert star_imp.imported_symbols == (ImportedSymbol("*"),)
    assert "Star import" in (star_imp.note or "")

    assert multi_imp.target_module == "app.services.user_service"
    assert multi_imp.imported_symbols == (
        ImportedSymbol("UserService"),
        ImportedSymbol("AdminUser", "Admin"),
    )


# ============================================================
# 2. Relative & Parent-Relative Imports
# ============================================================


def test_relative_and_parent_relative_imports(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/database/__init__.py")
    create_file(tmp_path, "app/database/connection.py")
    create_file(tmp_path, "app/services/__init__.py")
    create_file(tmp_path, "app/services/models/__init__.py")
    create_file(tmp_path, "app/services/models/user.py")
    create_file(
        tmp_path,
        "app/services/user_service.py",
        (
            "from . import models\n"
            "from .models.user import User\n"
            "from ..database import connection\n"
            "from .. import database\n"
        ),
    )
    create_file(
        tmp_path,
        "app/services/__init__.py",
        "from .user_service import UserService\n",
    )

    res = resolve_repo_file(tmp_path, "app/services/user_service.py")
    assert res.unresolved_imports == ()
    assert [r.target_module for r in res.resolved_imports] == [
        "app.services.models",
        "app.services.models.user",
        "app.database.connection",
        "app.database",
    ]
    assert [r.relative_level for r in res.resolved_imports] == [1, 1, 2, 2]

    init_res = resolve_repo_file(tmp_path, "app/services/__init__.py")
    assert init_res.unresolved_imports == ()
    assert init_res.resolved_imports[0].target_module == "app.services.user_service"
    assert init_res.resolved_imports[0].target_file == "app/services/user_service.py"


def test_invalid_relative_imports_are_reported_unresolved(tmp_path: Path):
    create_file(tmp_path, "main.py", "from .sibling import x\n")
    create_file(tmp_path, "app/__init__.py")
    create_file(
        tmp_path,
        "app/mod.py",
        (
            "from ..outside import something\n"
            "from .missing import missing_symbol\n"
        ),
    )

    main_res = resolve_repo_file(tmp_path, "main.py")
    assert main_res.resolved_imports == ()
    assert len(main_res.unresolved_imports) == 1
    assert main_res.unresolved_imports[0].status == ResolutionStatus.UNRESOLVED

    mod_res = resolve_repo_file(tmp_path, "app/mod.py")
    assert mod_res.resolved_imports == ()
    assert len(mod_res.unresolved_imports) == 2
    assert "hierarchy" in mod_res.unresolved_imports[0].reason.lower()
    assert "not found" in mod_res.unresolved_imports[1].reason.lower()


def test_namespace_package_missing_submodule_is_unresolved(tmp_path: Path):
    create_file(tmp_path, "ns/mod.py", "from . import missing\n")

    res = resolve_repo_file(tmp_path, "ns/mod.py")
    assert res.resolved_imports == ()
    assert len(res.unresolved_imports) == 1
    assert res.unresolved_imports[0].target_module == "ns.missing"


# ============================================================
# 3. Internal Shadowing Stdlib, Missing, Self & Ambiguous
# ============================================================


def test_internal_module_takes_precedence_over_stdlib(tmp_path: Path):
    create_file(tmp_path, "typing.py", "# shadows stdlib typing\n")
    create_file(tmp_path, "main.py", "import typing\nimport pathlib\n")

    res = resolve_repo_file(tmp_path, "main.py")
    assert res.unresolved_imports == ()
    assert res.resolved_imports[0].dependency_kind == DependencyKind.INTERNAL
    assert res.resolved_imports[0].target_file == "typing.py"
    assert res.resolved_imports[1].dependency_kind == DependencyKind.STANDARD_LIBRARY


def test_self_import_is_resolved_cleanly(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/node.py", "import app.node\nfrom . import node\n")

    res = resolve_repo_file(tmp_path, "app/node.py")
    assert res.unresolved_imports == ()
    assert all(r.target_module == "app.node" for r in res.resolved_imports)
    assert all(r.target_file == "app/node.py" for r in res.resolved_imports)


def test_missing_internal_submodule_and_unknown_package_are_unresolved(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(
        tmp_path,
        "app/main.py",
        "from app.missing_sub import Thing\nimport nonexistent_lib\n",
    )

    res = resolve_repo_file(tmp_path, "app/main.py")
    assert res.resolved_imports == ()
    assert len(res.unresolved_imports) == 2
    assert res.unresolved_imports[0].target_module == "app.missing_sub"
    assert res.unresolved_imports[1].target_module == "nonexistent_lib"


def test_ambiguous_cross_root_import_reports_candidates_without_guessing(
    tmp_path: Path,
):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/utils.py")
    create_file(tmp_path, "src/app/__init__.py")
    create_file(tmp_path, "src/app/utils.py")
    create_file(tmp_path, "runner.py", "from app.utils import helper\n")

    # runner.py is at root; discovery infers ("", "src")
    res = resolve_repo_file(tmp_path, "runner.py")
    assert len(res.resolved_imports) == 1
    assert len(res.unresolved_imports) == 1

    amb = res.resolved_imports[0]
    assert amb.status == ResolutionStatus.AMBIGUOUS
    assert amb.target_file is None
    assert amb.candidate_files == ("app/utils.py", "src/app/utils.py")


# ============================================================
# 4. Static Manifest Loading & Distribution vs Import Name
# ============================================================


def test_manifest_loader_reads_all_static_formats_without_executing_setup_py(
    tmp_path: Path,
):
    create_file(
        tmp_path,
        "pyproject.toml",
        (
            "[project]\n"
            'dependencies = ["Pillow>=10.0", "PyYAML~=6.0"]\n'
            "[project.optional-dependencies]\n"
            'dev = ["httpx>=0.27"]\n'
            "[tool.poetry.dependencies]\n"
            'python = "^3.11"\n'
            'pydantic-settings = "^2.0"\n'
        ),
    )
    create_file(
        tmp_path,
        "requirements.txt",
        (
            "# comment\n"
            "-r requirements-dev.txt\n"
            "requests==2.32.0 ; python_version >= '3.10'\n"
            "scikit-learn>=1.4 # inline comment\n"
        ),
    )
    create_file(
        tmp_path,
        "setup.cfg",
        (
            "[options]\n"
            "install_requires =\n"
            "    beautifulsoup4>=4.12\n"
        ),
    )
    create_file(
        tmp_path,
        "setup.py",
        (
            "raise RuntimeError('setup.py must NEVER be executed!')\n"
            "from setuptools import setup\n"
            "REQS = ['python-dotenv>=1.0']\n"
            "setup(name='demo', install_requires=REQS, extras_require={'test': ['attrs']})\n"
        ),
    )

    deps = StaticManifestLoader().load(tmp_path)
    by_dist = {d.distribution_name: d for d in deps}

    assert set(by_dist) == {
        "attrs",
        "beautifulsoup4",
        "httpx",
        "pillow",
        "pydantic-settings",
        "python-dotenv",
        "pyyaml",
        "requests",
        "scikit-learn",
    }
    assert by_dist["pillow"].raw_name == "Pillow"
    assert by_dist["pillow"].source_manifest == "pyproject.toml"
    assert by_dist["python-dotenv"].source_manifest == "setup.py"


def test_external_import_keeps_import_name_separate_from_distribution_name(
    tmp_path: Path,
):
    create_file(
        tmp_path,
        "pyproject.toml",
        '[project]\ndependencies = ["Pillow>=10.0", "PyYAML>=6.0"]\n',
    )
    create_file(
        tmp_path,
        "main.py",
        "from PIL import Image\nimport yaml\n",
    )

    res = resolve_repo_file(tmp_path, "main.py")
    assert res.unresolved_imports == ()
    assert len(res.resolved_imports) == 2

    pil_imp, yaml_imp = res.resolved_imports
    assert pil_imp.target_module == "PIL"
    assert pil_imp.matched_distribution == "pillow"
    assert pil_imp.dependency_kind == DependencyKind.EXTERNAL

    assert yaml_imp.target_module == "yaml"
    assert yaml_imp.matched_distribution == "pyyaml"
    assert yaml_imp.dependency_kind == DependencyKind.EXTERNAL


def test_installed_metadata_fallback_when_enabled(tmp_path: Path):
    create_file(tmp_path, "main.py", "import pytest\nimport nonexistent_xyz_999\n")

    resolver = PythonImportResolver(use_installed_metadata=True)
    res = resolve_repo_file(tmp_path, "main.py", resolver=resolver)

    assert len(res.resolved_imports) == 1
    assert res.resolved_imports[0].target_module == "pytest"
    assert res.resolved_imports[0].dependency_kind == DependencyKind.EXTERNAL

    assert len(res.unresolved_imports) == 1
    assert res.unresolved_imports[0].target_module == "nonexistent_xyz_999"


# ============================================================
# 5. Dynamic Import Detection (Existing ParseResult Tree)
# ============================================================


def test_dynamic_imports_static_and_nonstatic_detection(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py")
    create_file(tmp_path, "app/services/__init__.py")
    create_file(tmp_path, "app/services/user_service.py")
    create_file(tmp_path, "requirements.txt", "requests>=2.31\n")
    create_file(
        tmp_path,
        "app/loader.py",
        (
            "import importlib\n"
            "import importlib as il\n"
            "from importlib import import_module as load_mod\n"
            "\n"
            "a = importlib.import_module('app.services.user_service')\n"
            "b = il.import_module('requests')\n"
            "c = load_mod('json')\n"
            "d = load_mod('.user_service', package='app.services')\n"
            "e = __import__('app.services.user_service')\n"
            "f = importlib.import_module(dynamic_var)\n"
            "g = load_mod(f'app.{name}')\n"
        ),
    )

    res = resolve_repo_file(tmp_path, "app/loader.py", include_parse_tree=True)

    # 3 static import statements + 5 statically resolved dynamic calls
    resolved_targets = [
        (r.target_module, r.dependency_kind, r.status, r.target_file)
        for r in res.resolved_imports
    ]
    assert ("app.services.user_service", DependencyKind.INTERNAL, ResolutionStatus.RESOLVED, "app/services/user_service.py") in resolved_targets
    assert ("requests", DependencyKind.EXTERNAL, ResolutionStatus.RESOLVED, None) in resolved_targets
    assert ("json", DependencyKind.STANDARD_LIBRARY, ResolutionStatus.RESOLVED, None) in resolved_targets
    assert ("<dynamic>", DependencyKind.DYNAMIC, ResolutionStatus.DYNAMIC, None) in resolved_targets

    # Dynamic relative `.user_service` with `package='app.services'`
    assert resolved_targets.count(
        ("app.services.user_service", DependencyKind.INTERNAL, ResolutionStatus.RESOLVED, "app/services/user_service.py")
    ) == 3

    dynamic_unresolved = [
        u for u in res.unresolved_imports if u.status == ResolutionStatus.DYNAMIC
    ]
    assert len(dynamic_unresolved) == 2


# ============================================================
# 6. Malformed & Incomplete Import Metadata
# ============================================================


def test_malformed_and_incomplete_import_metadata_handled_gracefully(tmp_path: Path):
    create_file(tmp_path, "main.py", "")
    discovery = PythonModuleDiscovery().discover(tmp_path)
    resolver = PythonImportResolver(use_installed_metadata=False)

    malformed = [
        ImportStatement(statement="", start_line=1, end_line=1, start_byte=0, end_byte=0),
        ImportStatement(statement="from app import", start_line=2, end_line=2, start_byte=1, end_byte=16),
        ImportStatement(statement="x = 1", start_line=3, end_line=3, start_byte=17, end_byte=22),
    ]

    res = resolver.resolve_file_imports(
        source_file="main.py",
        imports=malformed,
        discovery=discovery,
    )

    assert res.resolved_imports == ()
    assert len(res.unresolved_imports) == 3
    assert all(u.status == ResolutionStatus.UNRESOLVED for u in res.unresolved_imports)

