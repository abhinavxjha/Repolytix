from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

from app.analysis import DependencyAnalyzer
from app.indexing import (
    EmbeddingConfig,
    EmbeddingService,
    InMemoryVectorStore,
    RepositoryIndexer,
    SQLiteMetadataStore,
    derive_repository_id,
    normalize_vector,
)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class SpyHashingEmbedder:
    """Deterministic embedder counting exactly how many texts are encoded."""

    def __init__(self, model_name: str = "hash-v1", dim: int = 32) -> None:
        self._model_name = model_name
        self._dim = dim
        self.total_embedded_texts = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        self.total_embedded_texts += len(texts)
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


def test_full_phase1_to_phase5_incremental_indexing_and_search(tmp_path: Path):
    repo_dir = tmp_path / "demo_repo"
    create_file(repo_dir, "app/__init__.py", "")
    create_file(
        repo_dir,
        "app/auth.py",
        "def verify_jwt_token(token: str):\n    return token.startswith('jwt')\n",
    )
    create_file(
        repo_dir,
        "app/billing.py",
        "def charge_credit_card(amount: int):\n    return amount > 0\n",
    )

    db_path = tmp_path / "meta.db"
    embedder = SpyHashingEmbedder(model_name="hash-v1", dim=32)
    vector_store = InMemoryVectorStore()

    with SQLiteMetadataStore(db_path) as metadata_store:
        service = EmbeddingService(embedder, EmbeddingConfig(model_name="hash-v1"))
        indexer = RepositoryIndexer(service, vector_store, metadata_store)

        dep_res = DependencyAnalyzer(use_installed_metadata=False).analyze(repo_dir)
        first = indexer.index_repository(repo_dir, dependency_result=dep_res)

        assert first.statistics.added_chunks == 2
        assert first.statistics.embedded_chunks == 2
        assert first.statistics.unchanged_chunks == 0
        assert first.statistics.deleted_chunks == 0
        assert vector_store.count(first.repository_id) == 2
        assert metadata_store.count_chunks(first.repository_id) == 2

        # Serialization check
        assert json.loads(json.dumps(first.to_dict()))["repository_id"] == first.repository_id

        # Semantic search finds the auth chunk first
        hits = indexer.search(first.repository_id, "verify jwt token", top_k=2)
        assert hits[0].metadata["file_path"] == "app/auth.py"

        # 2. Re-index with NO changes -> zero re-embeddings!
        embedded_before = embedder.total_embedded_texts
        second = indexer.index_repository(repo_dir, dependency_result=dep_res)
        assert not second.diff.has_changes
        assert second.statistics.embedded_chunks == 0
        assert second.statistics.unchanged_chunks == 2
        assert embedder.total_embedded_texts == embedded_before

        # 3. Modify auth.py, add search.py, delete billing.py
        create_file(
            repo_dir,
            "app/auth.py",
            "def verify_jwt_token(token: str):\n    return bool(token) and token.startswith('jwt')\n",
        )
        create_file(
            repo_dir,
            "app/search.py",
            "def search_documents(query: str):\n    return [query]\n",
        )
        (repo_dir / "app/billing.py").unlink()

        dep_res_updated = DependencyAnalyzer(use_installed_metadata=False).analyze(repo_dir)
        third = indexer.index_repository(repo_dir, dependency_result=dep_res_updated)

        assert third.statistics.added_chunks == 2  # modified auth (new byte span) + new search
        assert third.statistics.deleted_chunks == 2  # old auth + deleted billing
        assert third.statistics.total_indexed_chunks == 2
        assert vector_store.count(first.repository_id) == 2
        assert metadata_store.count_chunks(first.repository_id) == 2
        assert metadata_store.get_chunk_ids_for_file(first.repository_id, "app/billing.py") == ()

        # 4. Change embedding model -> triggers full rebuild with new dimension!
        new_embedder = SpyHashingEmbedder(model_name="hash-v2", dim=48)
        new_service = EmbeddingService(new_embedder, EmbeddingConfig(model_name="hash-v2"))
        new_indexer = RepositoryIndexer(new_service, vector_store, metadata_store)

        rebuilt = new_indexer.index_repository(repo_dir, dependency_result=dep_res_updated)
        assert rebuilt.statistics.model_changed is True
        assert rebuilt.statistics.full_rebuild is True
        assert rebuilt.embedding_dimension == 48
        assert rebuilt.statistics.embedded_chunks == 2


def test_reindex_restores_missing_vectors_after_restart(tmp_path: Path):
    repo = tmp_path / "repo"
    create_file(repo, "example.py", "def welcome():\n    return 'hello'\n")
    service = EmbeddingService(SpyHashingEmbedder(), EmbeddingConfig(model_name="hash-v1"))
    db = tmp_path / "index.db"
    with SQLiteMetadataStore(db) as metadata:
        RepositoryIndexer(service, InMemoryVectorStore(), metadata).index_repository(repo)
    with SQLiteMetadataStore(db) as metadata:
        indexer = RepositoryIndexer(service, InMemoryVectorStore(), metadata)
        result = indexer.index_repository(repo)
        assert result.statistics.full_rebuild
        assert indexer.search(result.repository_id, "welcome")[0].metadata["file_path"] == "example.py"
        assert indexer.index_repository(repo).statistics.embedded_chunks == 0


def test_repository_isolation_and_deletions(tmp_path: Path):
    repo_a = tmp_path / "repo_a"
    repo_b = tmp_path / "repo_b"
    create_file(repo_a, "alpha.py", "def alpha_func():\n    return 'alpha'\n")
    create_file(repo_a, "extra.py", "def extra_func():\n    return 'extra'\n")
    create_file(repo_b, "beta.py", "def beta_func():\n    return 'beta'\n")

    embedder = SpyHashingEmbedder()
    service = EmbeddingService(embedder, EmbeddingConfig(model_name="hash-v1"))
    vector_store = InMemoryVectorStore()

    with SQLiteMetadataStore(":memory:") as metadata_store:
        indexer = RepositoryIndexer(service, vector_store, metadata_store)
        res_a = indexer.index_repository(repo_a)
        res_b = indexer.index_repository(repo_b)

        assert res_a.repository_id != res_b.repository_id
        assert derive_repository_id(repo_a) == res_a.repository_id

        # Searching repo_a never leaks repo_b chunks.
        hits_a = indexer.search(res_a.repository_id, "beta_func", top_k=5)
        assert all(h.metadata["repository_id"] == res_a.repository_id for h in hits_a)

        # Single-file deletion removes only extra.py from repo_a.
        deleted_count = indexer.delete_file(res_a.repository_id, "extra.py")
        assert deleted_count == 1
        assert vector_store.count(res_a.repository_id) == 1
        meta_a = indexer.get_repository_metadata(res_a.repository_id)
        assert meta_a is not None
        assert meta_a.chunk_count == 1
        assert vector_store.count(res_b.repository_id) == 1

        # Deleting repo_a leaves repo_b intact.
        indexer.delete_repository(res_a.repository_id)
        assert vector_store.count(res_a.repository_id) == 0
        assert indexer.get_repository_metadata(res_a.repository_id) is None
        assert vector_store.count(res_b.repository_id) == 1
        meta_b = indexer.get_repository_metadata(res_b.repository_id)
        assert meta_b is not None
        assert meta_b.chunk_count == 1

