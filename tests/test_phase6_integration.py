from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

from app.analysis import DependencyAnalyzer
from app.chunking import SemanticCodeChunker
from app.indexing import (
    EmbeddingConfig,
    EmbeddingService,
    InMemoryVectorStore,
    RepositoryIndexer,
    SQLiteMetadataStore,
    normalize_vector,
)
from app.retrieval import (
    RetrievalConfig,
    RetrievalEngine,
    RetrievalFilter,
    RetrievalMode,
)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingEmbedder:
    def __init__(self, model_name: str = "hash-p6", dim: int = 48) -> None:
        self._model_name = model_name
        self._dim = dim

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            buckets = [0.0] * self._dim
            for token in _TOKEN_RE.findall(text.lower()):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self._dim
                buckets[idx] += 1.0
            vectors.append(normalize_vector(buckets) if normalize else tuple(buckets))
        return vectors


def create_file(root: Path, relative_path: str, content: str = "") -> Path:
    file_path = root / relative_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(content, encoding="utf-8")
    return file_path


def test_full_phase1_to_phase6_hybrid_dependency_aware_retrieval(tmp_path: Path):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"

    create_file(repo_a, "app/__init__.py", "")
    create_file(
        repo_a,
        "app/db.py",
        "def fetch_user_record(user_id: int):\n    return {'id': user_id}\n",
    )
    create_file(
        repo_a,
        "app/auth.py",
        (
            "from .db import fetch_user_record\n"
            "\n"
            "def verify_jwt_token(token: str, user_id: int):\n"
            "    user = fetch_user_record(user_id)\n"
            "    return bool(token) and user is not None\n"
        ),
    )
    create_file(
        repo_a,
        "app/routes.py",
        (
            "from .auth import verify_jwt_token\n"
            "\n"
            "def login_endpoint(token: str, user_id: int):\n"
            "    return verify_jwt_token(token, user_id)\n"
        ),
    )
    create_file(
        repo_b,
        "other/secret.py",
        "def verify_jwt_token_other():\n    return 'wrong-repo'\n",
    )

    # Run Phases 3 -> 4 -> 5
    dep_a = DependencyAnalyzer(use_installed_metadata=False).analyze(repo_a)
    chunks_a = SemanticCodeChunker().chunk_repository(repo_a, dependency_result=dep_a)
    dep_b = DependencyAnalyzer(use_installed_metadata=False).analyze(repo_b)
    chunks_b = SemanticCodeChunker().chunk_repository(repo_b, dependency_result=dep_b)

    service = EmbeddingService(HashingEmbedder(), EmbeddingConfig(model_name="hash-p6"))
    vector_store = InMemoryVectorStore()

    with SQLiteMetadataStore(":memory:") as metadata_store:
        indexer = RepositoryIndexer(service, vector_store, metadata_store)
        idx_a = indexer.index_chunking_result("repo-a", chunks_a, repository_root=repo_a)
        idx_b = indexer.index_chunking_result("repo-b", chunks_b, repository_root=repo_b)

        # Phase 6: RetrievalEngine wired with Phase 3 graph + Phase 4 chunks + Phase 5 stores
        engine = RetrievalEngine(
            embedding_service=service,
            vector_store=vector_store,
        )
        engine.register_repository(idx_a.repository_id, chunks_a.chunks, dependency_graph=dep_a.graph)
        engine.register_repository(idx_b.repository_id, chunks_b.chunks, dependency_graph=dep_b.graph)

        cfg = RetrievalConfig(
            mode=RetrievalMode.HYBRID,
            top_k=1,
            enable_dependency_expansion=True,
            include_reverse_dependencies=True,
            expansion_seed_count=1,
        )
        result = engine.retrieve("repo-a", "verify_jwt_token", config=cfg)

        # Primary hit is auth.py::verify_jwt_token (and never leaks repo-b).
        assert len(result.hits) == 1
        assert result.hits[0].file_path == "app/auth.py"
        assert result.hits[0].qualified_name == "verify_jwt_token"
        assert all(h.file_path != "other/secret.py" for h in result.all_hits)

        # Dependency expansion pulls both outgoing (`app.db`) and incoming (`app.routes`).
        reasons = {h.relation_reason for h in result.context_hits}
        assert "depends_on:app.db" in reasons
        assert "imported_by:app.routes" in reasons

        # Filtering restricts hits accurately.
        filtered = engine.retrieve(
            "repo-a",
            "verify_jwt_token",
            config=RetrievalConfig(mode=RetrievalMode.HYBRID, top_k=5, enable_dependency_expansion=False),
            retrieval_filter=RetrievalFilter(file_path="app/routes.py"),
        )
        assert all(h.file_path == "app/routes.py" for h in filtered.hits)

        # Determinism & JSON serialization (ignoring elapsed_ms timing).
        repeat = engine.retrieve("repo-a", "verify_jwt_token", config=cfg)
        d1 = result.to_dict()
        d2 = repeat.to_dict()
        d1["statistics"].pop("elapsed_ms")
        d2["statistics"].pop("elapsed_ms")
        assert d1 == d2
        assert json.loads(json.dumps(result.to_dict()))["repository_id"] == "repo-a"

        # Incremental update removes deleted chunk from retrieval immediately.
        deleted_id = result.hits[0].chunk_id
        engine.update_chunks("repo-a", deleted_chunk_ids=[deleted_id])
        after_delete = engine.retrieve(
            "repo-a",
            "verify_jwt_token",
            config=RetrievalConfig(mode=RetrievalMode.KEYWORD, top_k=5),
        )
        assert all(h.chunk_id != deleted_id for h in after_delete.hits)

