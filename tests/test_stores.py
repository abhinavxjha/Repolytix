from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest

from app.chunking.models import ChunkKind, CodeChunk
from app.indexing import (
    ChromaVectorStore,
    InMemoryVectorStore,
    RepositoryIndexMetadata,
    SQLiteMetadataStore,
    StoredChunkMetadata,
    VectorRecord,
    VectorStoreError,
    flatten_chunk_metadata,
    sanitize_collection_name,
)


def make_chunk(chunk_id: str, file_path: str = "app/mod.py") -> CodeChunk:
    content = "def run():\n    return 1\n"
    return CodeChunk(
        chunk_id=chunk_id,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        file_path=file_path,
        language="python",
        module_name="app.mod",
        kind=ChunkKind.FUNCTION,
        content=content,
        embedding_text=content,
        start_line=1,
        end_line=2,
        start_byte=0,
        end_byte=len(content.encode("utf-8")),
        symbol_name="run",
        qualified_name="run",
        symbol_kind="function",
        decorators=("@cached",),
        internal_dependencies=("app.helper",),
        external_dependencies=("requests",),
    )


def test_sanitize_collection_name_rules_and_collision_resistance():
    n1 = sanitize_collection_name("owner/repo-one")
    n2 = sanitize_collection_name("owner/repo_one")
    long_name = sanitize_collection_name("org/" + ("very-long-name-" * 10))
    symbols_only = sanitize_collection_name("///...")

    assert n1 != n2
    for name in (n1, n2, long_name, symbols_only):
        assert 3 <= len(name) <= 63
        assert name[0].isalnum() and name[-1].isalnum()
        assert ".." not in name

    with pytest.raises(VectorStoreError):
        sanitize_collection_name("   ")


def test_flatten_chunk_metadata_produces_chroma_scalars_without_none():
    meta = flatten_chunk_metadata("repo-1", make_chunk("c1"))
    assert all(isinstance(v, (str, int, float, bool)) for v in meta.values())
    assert meta["repository_id"] == "repo-1"
    assert meta["internal_dependencies"] == "app.helper"
    assert meta["external_dependencies"] == "requests"
    assert meta["decorators"] == "@cached"
    assert "parent_symbol" not in meta  # None omitted


def test_in_memory_vector_store_isolation_filtering_and_deletion():
    store = InMemoryVectorStore()
    store.upsert(
        "repo-a",
        [
            VectorRecord("c1", (1.0, 0.0), "doc a1", {"file_path": "a.py", "kind": "function"}),
            VectorRecord("c2", (0.0, 1.0), "doc a2", {"file_path": "b.py", "kind": "class"}),
        ],
    )
    store.upsert(
        "repo-b",
        [
            VectorRecord("c1", (1.0, 0.0), "doc b1", {"file_path": "b_only.py", "kind": "function"}),
        ],
    )

    assert store.count("repo-a") == 2
    assert store.count("repo-b") == 1
    assert store.list_ids("repo-a") == ("c1", "c2")

    hits_a = store.query("repo-a", (1.0, 0.0), top_k=5)
    assert [h.chunk_id for h in hits_a] == ["c1", "c2"]
    assert all(h.document.startswith("doc a") for h in hits_a)

    filtered = store.query("repo-a", (1.0, 0.0), top_k=5, filters={"kind": "class"})
    assert [h.chunk_id for h in filtered] == ["c2"]

    store.delete_ids("repo-a", ["c2"])
    assert store.list_ids("repo-a") == ("c1",)
    assert store.count("repo-b") == 1

    store.delete_repository("repo-a")
    assert store.count("repo-a") == 0
    assert store.count("repo-b") == 1


def test_chroma_vector_store_mocked_contract():
    class FakeCollection:
        def __init__(self, name, metadata=None):
            self.name = name
            self.metadata = metadata
            self.rows = {}

        def upsert(self, ids, embeddings, documents, metadatas):
            for cid, emb, doc, meta in zip(ids, embeddings, documents, metadatas):
                self.rows[cid] = (emb, doc, meta)

        def delete(self, ids):
            for cid in ids:
                self.rows.pop(cid, None)

        def count(self):
            return len(self.rows)

        def get(self, include=None):
            return {"ids": list(self.rows.keys())}

        def query(self, query_embeddings, n_results, include, where=None):
            self.last_where = where
            return {
                "ids": [["c1"]],
                "documents": [["doc1"]],
                "metadatas": [[{"file_path": "a.py", "kind": "function"}]],
                "distances": [[0.2]],
            }

    class FakeClient:
        def __init__(self):
            self.collections = {}

        def get_or_create_collection(self, name, metadata=None):
            if name not in self.collections:
                self.collections[name] = FakeCollection(name, metadata)
            return self.collections[name]

        def get_collection(self, name):
            if name not in self.collections:
                raise KeyError(name)
            return self.collections[name]

        def delete_collection(self, name):
            if name not in self.collections:
                raise KeyError(name)
            del self.collections[name]

    client = FakeClient()
    store = ChromaVectorStore(client=client)

    assert store.count("repo-x") == 0
    assert store.query("repo-x", (1.0, 0.0)) == ()
    store.delete_repository("repo-x")  # idempotent

    store.upsert(
        "repo-x",
        [
            VectorRecord(
                "c1",
                (1.0, 0.0),
                "doc1",
                {"file_path": "a.py", "kind": "function", "optional": None},
            )
        ],
    )
    assert store.count("repo-x") == 1
    assert store.list_ids("repo-x") == ("c1",)

    hits = store.query(
        "repo-x",
        (1.0, 0.0),
        top_k=3,
        filters={"file_path": "a.py", "kind": "function"},
    )
    assert len(hits) == 1
    assert math.isclose(hits[0].score, 0.8)  # 1.0 - cosine distance 0.2

    col = client.get_collection(sanitize_collection_name("repo-x"))
    assert col.last_where == {"$and": [{"file_path": "a.py"}, {"kind": "function"}]}

    store.delete_ids("repo-x", ["c1"])
    assert store.count("repo-x") == 0

    store.delete_repository("repo-x")
    assert store.count("repo-x") == 0

    with patch.dict(sys.modules, {"chromadb": None}):
        missing = ChromaVectorStore()
        with pytest.raises(VectorStoreError, match="chromadb is not installed"):
            missing.count("repo-x")


def test_sqlite_metadata_store_persistence_isolation_and_cascade(tmp_path: Path):
    db_path = tmp_path / "index.db"

    with SQLiteMetadataStore(db_path) as store:
        store.upsert_repository(
            RepositoryIndexMetadata(
                repository_id="repo-1",
                repository_root="/tmp/r1",
                embedding_model="model-a",
                embedding_dimension=8,
                chunk_count=1,
                last_indexed_at="2026-01-01T00:00:00+00:00",
            )
        )
        store.upsert_repository(
            RepositoryIndexMetadata(
                repository_id="repo-2",
                repository_root="/tmp/r2",
                embedding_model="model-a",
                embedding_dimension=8,
                chunk_count=1,
                last_indexed_at="2026-01-01T00:00:00+00:00",
            )
        )
        chunk_row = StoredChunkMetadata(
            repository_id="repo-1",
            chunk_id="cid-1",
            file_path="app/a.py",
            language="python",
            module_name="app.a",
            kind="function",
            content_hash="h1",
            embedding_text_hash="eh1",
            start_line=1,
            end_line=3,
            start_byte=0,
            end_byte=20,
            symbol_name="a",
            qualified_name="a",
            embedding_model="model-a",
            extra={"decorators": "@x"},
        )
        store.upsert_chunks("repo-1", [chunk_row])
        store.upsert_chunks(
            "repo-2",
            [replace(chunk_row, repository_id="repo-2", file_path="b.py")],
        )

    # Reopen from disk and confirm persistence + isolation.
    with SQLiteMetadataStore(db_path) as reopened:
        assert [r.repository_id for r in reopened.list_repositories()] == ["repo-1", "repo-2"]
        assert reopened.get_chunk_ids_for_file("repo-1", "app\\a.py") == ("cid-1",)
        assert reopened.get_chunks("repo-1")["cid-1"].extra == {"decorators": "@x"}

        reopened.delete_repository("repo-1")
        assert reopened.get_repository("repo-1") is None
        assert reopened.count_chunks("repo-1") == 0
        assert reopened.count_chunks("repo-2") == 1
