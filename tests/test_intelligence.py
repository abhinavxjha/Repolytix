from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import pytest

from app.analysis import DependencyAnalyzer
from app.chunking import SemanticCodeChunker
from app.intelligence import (
    ArchitectureMapper,
    CodeIntelligenceAssistant,
    ImpactAnalyzer,
    RepositoryHealthAnalyzer,
    RiskLevel,
)
from app.rag import LLMMessage, LLMResponse


class StubLLM:
    @property
    def provider_name(self) -> str:
        return "stub"

    @property
    def model_name(self) -> str:
        return "stub-v1"

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.1,
        max_tokens: int = 800,
    ) -> LLMResponse:
        return LLMResponse(
            content="Looks risky due to blast radius.",
            model_name=self.model_name,
            provider_name=self.provider_name,
        )


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_architecture_impact_health_and_pr_review(tmp_path: Path):
    create_file(tmp_path, "app/__init__.py", "")
    create_file(tmp_path, "app/db.py", "def connect():\n    return True\n")
    create_file(
        tmp_path,
        "app/user_service.py",
        "from .db import connect\nfrom .auth_service import verify\n\ndef get_user():\n    return connect(), verify()\n",
    )
    create_file(
        tmp_path,
        "app/auth_service.py",
        "from .user_service import get_user\n\ndef verify():\n    return True\n",
    )
    create_file(
        tmp_path,
        "app/api.py",
        "from .user_service import get_user\n\ndef endpoint():\n    return get_user()\n",
    )
    create_file(tmp_path, "app/isolated.py", "def standalone():\n    return 0\n")

    dep = DependencyAnalyzer(use_installed_metadata=False).analyze(tmp_path)
    chunks = SemanticCodeChunker().chunk_repository(tmp_path, dependency_result=dep)

    arch = ArchitectureMapper().analyze(dep)
    assert "app.isolated" in arch.isolated_modules
    assert "app.api" in arch.entry_points
    assert "app.db" in arch.leaf_modules
    assert arch.hub_modules[0].fan_in >= 1
    assert "app.isolated" in json.loads(json.dumps(arch.to_dict()))["isolated_modules"]

    impact = ImpactAnalyzer().analyze(dep, ["app/db.py"])
    assert "app.user_service" in {m.node_id for m in impact.direct_dependents}
    assert "app.api" in {m.node_id for m in impact.indirect_dependents}
    assert impact.risk_level in {RiskLevel.HIGH, RiskLevel.CRITICAL}
    assert len(impact.affected_cycles) == 1

    health = RepositoryHealthAnalyzer().analyze(dep, chunk_result=chunks)
    assert 0.0 <= health.score < 100.0
    assert any(f.code == "CIRCULAR_DEPENDENCY" for f in health.findings)
    assert any(f.code == "LOW_DOCSTRING_COVERAGE" for f in health.findings)

    assistant = CodeIntelligenceAssistant(llm_provider=StubLLM())
    review = assistant.review_pull_request(
        dep,
        ["app/db.py"],
        diff_text="- return True\n+ return False",
        chunk_result=chunks,
    )
    assert review.ai_summary == "Looks risky due to blast radius."
    assert review.impact.total_impacted_modules == impact.total_impacted_modules
    assert assistant.explain_code("def x(): return 1")
    assert assistant.generate_documentation("def x(): return 1", symbol_name="x")

    with pytest.raises(RuntimeError):
        CodeIntelligenceAssistant().explain_code("def x(): pass")
