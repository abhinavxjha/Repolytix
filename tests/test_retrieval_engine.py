from __future__ import annotations

import hashlib
import re
from typing import Sequence

import pytest

from app.analysis.models import (
    DependencyEdge,
    DependencyGraph,
    DependencyKind,
    DependencyNode,
    ResolutionStatus,
)
from app.chunking.models import ChunkKind, CodeChunk
from app.indexing import (
    EmbeddingConfig,
    EmbeddingService,
    InMemoryVectorStore,
    VectorRecord,
    flatten_chunk_metadata,
    normalize_vector,
)
from app.retrieval import (
    FusionMethod,
    RetrievalConfig,
    RetrievalEngine,
    RetrievalError,
    RetrievalFilter,
    RetrievalMode,
)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingEmbedder:
    def __init__(self, model_name: str = "hash-test", dim: int = 32) -> None:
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


def make_chunk(
    chunk_id: str,
    file_path: str,
    module_name: str,
    content: str,
    *,
    kind: ChunkKind = ChunkKind.FUNCTION,
    symbol_name: str | None = None,
    qualified_name: str | None = None,
    parent_symbol: str | None = None,
    parent_chunk_id: str | None = None,
    child_chunk_ids: tuple[str, ...] = (),
    start_line: int = 1,
    end_line: int = 5,
    content_hash: str | None = None,
) -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        content_hash=content_hash or hashlib.sha256(content.encode("utf-8")).hexdigest(),
        file_path=file_path,
        language="python",
        module_name=module_name,
        kind=kind,
        content=content,
        embedding_text=f"# File: {file_path}\n# Module: {module_name}\n{content}",
        start_line=start_line,
        end_line=end_line,
        start_byte=0,
        end_byte=len(content.encode("utf-8")),
        symbol_name=symbol_name,
        qualified_name=qualified_name or symbol_name,
        symbol_kind=kind.value,
        parent_symbol=parent_symbol,
        parent_chunk_id=parent_chunk_id,
        child_chunk_ids=child_chunk_ids,
    )


def _setup_engine(repo_id: str, chunks: Sequence[CodeChunk], graph: DependencyGraph | None = None):
    service = EmbeddingService(HashingEmbedder(), EmbeddingConfig(model_name="hash-test"))
    store = InMemoryVectorStore()
    embedded = service.embed_chunks(chunks)
    store.upsert(
        repo_id,
        [
            VectorRecord(
                chunk_id=c.chunk_id,
                vector=e.vector,
                document=c.embedding_text,
                metadata=flatten_chunk_metadata(repo_id, c),
            )
            for c, e in zip(chunks, embedded)
        ],
    )
    engine = RetrievalEngine(embedding_service=service, vector_store=store)
    engine.register_repository(repo_id, chunks, dependency_graph=graph)
    return engine


def test_hybrid_rrf_and_weighted_fusion_modes():
    chunks = [
        make_chunk("auth", "app/auth.py", "app.auth", "def verify_token(tok): return jwt_decode(tok)", symbol_name="verify_token"),
        make_chunk("bill", "app/billing.py", "app.billing", "def charge_card(amt): return amt > 0", symbol_name="charge_card"),
        make_chunk("db", "app/db.py", "app.db", "def connect_db(url): return create_pool(url)", symbol_name="connect_db"),
    ]
    engine = _setup_engine("repo-1", chunks)

    rrf_res = engine.retrieve(
        "repo-1",
        "verify_token",
        config=RetrievalConfig(
            mode=RetrievalMode.HYBRID,
            fusion_method=FusionMethod.RRF,
            top_k=3,
            enable_related_symbols=False,
            enable_dependency_expansion=False,
        ),
    )
    assert rrf_res.hits[0].chunk_id == "auth"
    assert rrf_res.hits[0].semantic_rank is not None
    assert rrf_res.hits[0].keyword_rank is not None
    assert rrf_res.statistics.fusion_method == FusionMethod.RRF

    weighted_res = engine.retrieve(
        "repo-1",
        "verify_token",
        config=RetrievalConfig(
            mode=RetrievalMode.HYBRID,
            fusion_method=FusionMethod.WEIGHTED,
            top_k=3,
            enable_related_symbols=False,
            enable_dependency_expansion=False,
        ),
    )
    assert weighted_res.hits[0].chunk_id == "auth"
    assert weighted_res.statistics.fusion_method == FusionMethod.WEIGHTED

    sem_res = engine.retrieve(
        "repo-1",
        "charge_card",
        config=RetrievalConfig(mode=RetrievalMode.SEMANTIC, top_k=2),
    )
    assert sem_res.hits[0].chunk_id == "bill"
    assert sem_res.statistics.keyword_candidates == 0

    kw_res = engine.retrieve(
        "repo-1",
        "connect_db",
        config=RetrievalConfig(mode=RetrievalMode.KEYWORD, top_k=2),
    )
    assert kw_res.hits[0].chunk_id == "db"
    assert kw_res.statistics.semantic_candidates == 0


def test_content_and_overlapping_span_deduplication():
    dup_content = "def shared_helper(x):\n    return x * 2\n"
    chunks = [
        make_chunk("c1", "app/a.py", "app.a", dup_content, symbol_name="shared_helper", start_line=1, end_line=10),
        make_chunk("c2", "app/b.py", "app.b", dup_content, symbol_name="shared_helper", start_line=1, end_line=10),
        # Heavily overlapping span in the same file (different content hash).
        make_chunk("c3", "app/a.py", "app.a", "def shared_helper_inner(): return 1", symbol_name="shared_helper_inner", start_line=2, end_line=9),
    ]
    engine = _setup_engine("repo-1", chunks)

    res = engine.retrieve(
        "repo-1",
        "shared_helper",
        config=RetrievalConfig(
            mode=RetrievalMode.KEYWORD,
            top_k=5,
            deduplicate_by_content=True,
            deduplicate_overlapping_spans=True,
            overlap_threshold=0.8,
            enable_related_symbols=False,
        ),
    )
    assert len(res.hits) == 1
    assert res.hits[0].chunk_id == "c1"
    assert res.statistics.deduplicated_content_count == 1
    assert res.statistics.deduplicated_overlap_count == 1


def test_related_symbol_and_dependency_aware_expansion():
    cls_summary = make_chunk(
        "cls_sum",
        "app/service.py",
        "app.service",
        "class OrderService:\n    '''Handles orders.'''",
        kind=ChunkKind.CLASS_SUMMARY,
        symbol_name="OrderService",
        qualified_name="OrderService",
        child_chunk_ids=("m_create", "m_cancel"),
        start_line=1,
        end_line=2,
    )
    m_create = make_chunk(
        "m_create",
        "app/service.py",
        "app.service",
        "def create_order(self): return self.db.insert()",
        kind=ChunkKind.METHOD,
        symbol_name="create_order",
        qualified_name="OrderService.create_order",
        parent_symbol="OrderService",
        parent_chunk_id="cls_sum",
        start_line=4,
        end_line=6,
    )
    m_cancel = make_chunk(
        "m_cancel",
        "app/service.py",
        "app.service",
        "def cancel_order(self): return self.db.delete()",
        kind=ChunkKind.METHOD,
        symbol_name="cancel_order",
        qualified_name="OrderService.cancel_order",
        parent_symbol="OrderService",
        parent_chunk_id="cls_sum",
        start_line=8,
        end_line=10,
    )
    db_chunk = make_chunk(
        "db_fn",
        "app/db.py",
        "app.db",
        "def get_connection(): return 'conn'",
        symbol_name="get_connection",
        start_line=1,
        end_line=2,
    )
    api_chunk = make_chunk(
        "api_fn",
        "app/api.py",
        "app.api",
        "def endpoint(): return OrderService().create_order()",
        symbol_name="endpoint",
        start_line=1,
        end_line=2,
    )

    graph = DependencyGraph(
        nodes=(
            DependencyNode("app.api", "app.api", "app/api.py", DependencyKind.INTERNAL, "python", True),
            DependencyNode("app.service", "app.service", "app/service.py", DependencyKind.INTERNAL, "python", True),
            DependencyNode("app.db", "app.db", "app/db.py", DependencyKind.INTERNAL, "python", True),
        ),
        edges=(
            DependencyEdge("app.api", "app.service", "app/api.py", "app.api", "app/service.py", "app.service", DependencyKind.INTERNAL, ResolutionStatus.RESOLVED, ()),
            DependencyEdge("app.service", "app.db", "app/service.py", "app.service", "app/db.py", "app.db", DependencyKind.INTERNAL, ResolutionStatus.RESOLVED, ()),
        ),
        adjacency={
            "app.api": ("app.service",),
            "app.service": ("app.db",),
            "app.db": (),
        },
    )

    engine = _setup_engine(
        "repo-1",
        [cls_summary, m_create, m_cancel, db_chunk, api_chunk],
        graph=graph,
    )

    res = engine.retrieve(
        "repo-1",
        "create_order",
        config=RetrievalConfig(
            mode=RetrievalMode.HYBRID,
            top_k=1,
            enable_related_symbols=True,
            max_related_per_seed=2,
            enable_dependency_expansion=True,
            include_reverse_dependencies=True,
            max_dependency_chunks=4,
            expansion_seed_count=1,
        ),
    )

    assert [h.chunk_id for h in res.hits] == ["m_create"]
    context_by_id = {h.chunk_id: h for h in res.context_hits}

    assert "cls_sum" in context_by_id
    assert context_by_id["cls_sum"].retrieval_source == "related_symbol"
    assert "parent_of:" in (context_by_id["cls_sum"].relation_reason or "")

    assert "m_cancel" in context_by_id
    assert "sibling_of:" in (context_by_id["m_cancel"].relation_reason or "")

    assert "db_fn" in context_by_id
    assert context_by_id["db_fn"].retrieval_source == "dependency"
    assert context_by_id["db_fn"].relation_reason == "depends_on:app.db"

    assert "api_fn" in context_by_id
    assert context_by_id["api_fn"].relation_reason == "imported_by:app.api"

    assert len(res.all_hits) == len(res.hits) + len(res.context_hits)


def test_keyword_only_engine_and_error_guards():
    engine = RetrievalEngine()
    chunk = make_chunk("x1", "x.py", "x", "def compute(): return 1", symbol_name="compute")
    engine.register_repository("repo-1", [chunk])

    # Hybrid mode falls back cleanly to keyword when no semantic store is attached.
    res = engine.retrieve("repo-1", "compute", config=RetrievalConfig(mode=RetrievalMode.HYBRID))
    assert [h.chunk_id for h in res.hits] == ["x1"]

    with pytest.raises(RetrievalError, match="embedding_service and vector_store"):
        engine.retrieve("repo-1", "compute", config=RetrievalConfig(mode=RetrievalMode.SEMANTIC))

    with pytest.raises(ValueError):
        RetrievalConfig(top_k=0)
    with pytest.raises(ValueError):
        RetrievalConfig(semantic_weight=0.0, keyword_weight=0.0)
    with pytest.raises(ValueError):
        RetrievalConfig(overlap_threshold=1.5)

    # Filter with no matching chunk returns empty cleanly.
    empty = engine.retrieve(
        "repo-1",
        "compute",
        retrieval_filter=RetrievalFilter(file_path="missing.py"),
    )
    assert empty.hits == ()
    assert empty.context_hits == ()
