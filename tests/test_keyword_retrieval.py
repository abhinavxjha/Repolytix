from __future__ import annotations

import hashlib

import pytest

from app.chunking.models import ChunkKind, CodeChunk
from app.retrieval import (
    BM25KeywordIndex,
    QueryExpander,
    RetrievalError,
    RetrievalFilter,
    tokenize_code,
)


def make_chunk(
    chunk_id: str,
    file_path: str,
    symbol_name: str,
    content: str,
    *,
    kind: ChunkKind = ChunkKind.FUNCTION,
    module_name: str | None = None,
    docstring: str | None = None,
    start_line: int = 1,
    end_line: int = 5,
    is_partial: bool = False,
    duplicate_of: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        file_path=file_path,
        language="python",
        module_name=module_name,
        kind=kind,
        content=content,
        embedding_text=f"# File: {file_path}\n{content}",
        start_line=start_line,
        end_line=end_line,
        start_byte=0,
        end_byte=len(content.encode("utf-8")),
        symbol_name=symbol_name,
        qualified_name=symbol_name,
        symbol_kind=kind.value,
        signature=f"def {symbol_name}():",
        docstring=docstring,
        is_partial=is_partial,
        duplicate_of=duplicate_of,
    )


def test_tokenize_code_handles_snake_camel_acronyms_and_stopwords():
    assert tokenize_code("") == []
    assert "httpserver" in tokenize_code("HTTPServer")
    assert "http" in tokenize_code("HTTPServer")
    assert "server" in tokenize_code("HTTPServer")

    tokens = tokenize_code("where does verify_jwt_token check getUserAuthToken?")
    assert "where" not in tokens
    assert "does" not in tokens
    assert "verify_jwt_token" in tokens
    assert "verify" in tokens
    assert "jwt" in tokens
    assert "token" in tokens
    assert "getuserauthtoken" in tokens
    assert "user" in tokens
    assert "auth" in tokens


def test_query_expander_deterministic_and_custom_synonyms():
    expander = QueryExpander(
        synonyms={"cache": ("redis", "memoize", "ttl")},
        max_expansions_per_term=2,
    )
    originals, expanded = expander.expand(["auth", "cache", "auth"])

    assert originals == ("auth", "cache")
    assert len(expanded) == 4
    assert "authenticate" in expanded
    assert "redis" in expanded
    assert "memoize" in expanded
    assert "ttl" not in expanded  # capped at max_expansions_per_term=2


def test_bm25_field_weighting_ranks_symbol_above_body_mention():
    index = BM25KeywordIndex()
    chunks = [
        make_chunk(
            "body_hit",
            "app/misc.py",
            "process_order",
            "def process_order():\n    # helper mentions auth once\n    auth = True\n    return auth\n",
        ),
        make_chunk(
            "symbol_hit",
            "app/auth.py",
            "authenticate_user",
            "def authenticate_user(token):\n    return bool(token)\n",
            module_name="app.auth",
        ),
    ]
    index.index_chunks("repo-1", chunks)

    hits, expanded = index.search("repo-1", "auth", top_k=5, expander=QueryExpander())
    assert hits[0][0].chunk_id == "symbol_hit"
    assert hits[0][1] > hits[1][1]
    assert "authenticate" in expanded


def test_bm25_filtering_isolation_and_deletion():
    index = BM25KeywordIndex()
    index.index_chunks(
        "repo-a",
        [
            make_chunk("a1", "app/services/db.py", "connect_db", "def connect_db(): pass"),
            make_chunk(
                "a2",
                "app/models/db.py",
                "DBModel",
                "class DBModel: pass",
                kind=ChunkKind.CLASS,
            ),
            make_chunk(
                "a3",
                "app/services/dup.py",
                "connect_db_dup",
                "def connect_db(): pass",
                duplicate_of="a1",
            ),
        ],
    )
    index.index_chunks(
        "repo-b",
        [make_chunk("b1", "other/db.py", "connect_db", "def connect_db(): pass")],
    )

    # Prefix + kind filter excludes duplicate & non-matching class.
    flt = RetrievalFilter(file_path_prefix="app/services/", kinds=("function",))
    hits, _ = index.search("repo-a", "connect_db", top_k=10, retrieval_filter=flt)
    assert [c.chunk_id for c, _ in hits] == ["a1"]

    # Strict repo isolation.
    hits_b, _ = index.search("repo-b", "connect_db", top_k=10)
    assert [c.chunk_id for c, _ in hits_b] == ["b1"]

    index.remove_ids("repo-a", ["a1"])
    assert index.count("repo-a") == 2

    index.delete_repository("repo-a")
    assert index.count("repo-a") == 0
    assert index.count("repo-b") == 1

    with pytest.raises(RetrievalError):
        index.search("repo-b", "   ")

