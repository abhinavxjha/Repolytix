from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from app.analysis.models import DependencyGraph, DependencyKind, ResolutionStatus
from app.chunking.models import ChunkKind, CodeChunk
from app.indexing.embeddings import EmbeddingService
from app.indexing.vector_store import VectorStore
from app.retrieval.keyword import (
    BM25KeywordIndex,
    QueryExpander,
    chunk_matches_filter,
    tokenize_code,
)
from app.retrieval.models import (
    FusionMethod,
    RetrievalConfig,
    RetrievalError,
    RetrievalFilter,
    RetrievalHit,
    RetrievalMode,
    RetrievalResult,
    RetrievalStatistics,
)


@dataclass(slots=True)
class _CandidateState:
    chunk: CodeChunk
    document: str
    semantic_score: float | None = None
    keyword_score: float | None = None
    semantic_rank: int | None = None
    keyword_rank: int | None = None
    fused_score: float = 0.0


@dataclass(slots=True)
class _RepoGraphIndex:
    outgoing: dict[str, tuple[str, ...]]
    incoming: dict[str, tuple[str, ...]]
    file_to_node_ids: dict[str, tuple[str, ...]]
    module_to_node_ids: dict[str, tuple[str, ...]]
    chunks_by_module: dict[str, tuple[CodeChunk, ...]]
    chunks_by_file: dict[str, tuple[CodeChunk, ...]]
    siblings_by_parent: dict[tuple[str, str], tuple[CodeChunk, ...]]


class RetrievalEngine:
    """
    Hybrid code retrieval engine combining vector similarity, field-weighted
    BM25 keyword search, query expansion, RRF/weighted fusion, content and
    span deduplication, related-symbol lookup, and dependency-aware expansion.
    """

    def __init__(
        self,
        embedding_service: EmbeddingService | None = None,
        vector_store: VectorStore | None = None,
        keyword_index: BM25KeywordIndex | None = None,
        query_expander: QueryExpander | None = None,
        default_config: RetrievalConfig | None = None,
    ) -> None:
        self._embedding_service = embedding_service
        self._vector_store = vector_store
        self._keyword_index = keyword_index or BM25KeywordIndex()
        self._query_expander = query_expander or QueryExpander()
        self._default_config = default_config or RetrievalConfig()
        self._dependency_graphs: dict[str, DependencyGraph] = {}
        self._repo_graph_indexes: dict[str, _RepoGraphIndex] = {}

    # --------------------------------------------------------
    # Repository Registration & Synchronization
    # --------------------------------------------------------

    def register_repository(
        self,
        repository_id: str,
        chunks: Sequence[CodeChunk],
        dependency_graph: DependencyGraph | None = None,
    ) -> None:
        """Register chunks (and optional Phase 3 dependency graph) for a repo."""
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise RetrievalError("repository_id must be a non-empty string.")
        repo_id = repository_id.strip()

        self._keyword_index.delete_repository(repo_id)
        self._keyword_index.index_chunks(repo_id, chunks)

        if dependency_graph is not None:
            self._dependency_graphs[repo_id] = dependency_graph
        else:
            self._dependency_graphs.pop(repo_id, None)

        self._rebuild_repo_index(repo_id)

    def update_chunks(
        self,
        repository_id: str,
        chunks: Sequence[CodeChunk] = (),
        deleted_chunk_ids: Sequence[str] = (),
        dependency_graph: DependencyGraph | None = None,
    ) -> None:
        """Incrementally update keyword & structural indexes for a repository."""
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise RetrievalError("repository_id must be a non-empty string.")
        repo_id = repository_id.strip()

        if deleted_chunk_ids:
            self._keyword_index.remove_ids(repo_id, deleted_chunk_ids)
        if chunks:
            self._keyword_index.index_chunks(repo_id, chunks)
        if dependency_graph is not None:
            self._dependency_graphs[repo_id] = dependency_graph

        self._rebuild_repo_index(repo_id)

    def delete_repository(self, repository_id: str) -> None:
        """Remove all retrieval index state for a repository."""
        self._keyword_index.delete_repository(repository_id)
        self._dependency_graphs.pop(repository_id, None)
        self._repo_graph_indexes.pop(repository_id, None)

    # --------------------------------------------------------
    # Retrieval Entry Point
    # --------------------------------------------------------

    def overview_hits(self, repository_id: str) -> tuple[RetrievalHit, ...]:
        """Anchor broad architecture questions in actual project documentation and entry points."""
        index = self._repo_graph_indexes.get(repository_id)
        if not index:
            return ()
        priorities = ("readme.md", "readme.rst", "readme", "main.rs", "main.go", "main.py",
                      "main.java", "program.cs", "main.cpp", "main.c", "main.dart", "app.py",
                      "main.ts", "index.ts", "index.js", "index.php", "lib.rs", "app.tsx",
                      "cargo.toml", "go.mod", "package.json", "pyproject.toml", "pom.xml")
        candidates = []
        for path, chunks in index.chunks_by_file.items():
            name = path.rsplit("/", 1)[-1].lower()
            if chunks and name in priorities:
                candidates.append((path.count("/") + priorities.index(name) / 10, path))
        return tuple(self._to_hit(_CandidateState(index.chunks_by_file[path][0], ""), "file", None)
                     for _, path in sorted(candidates)[:4])

    def file_hits(self, repository_id: str, file_path: str) -> tuple[RetrievalHit, ...]:
        """Read one exact path in source order, only from the registered index."""
        index = self._repo_graph_indexes.get(repository_id)
        if index is None:
            return ()
        return tuple(
            self._to_hit(_CandidateState(chunk, ""), "file", None)
            for chunk in index.chunks_by_file.get(file_path, ())
        )

    def retrieve(
        self,
        repository_id: str,
        query: str,
        config: RetrievalConfig | None = None,
        retrieval_filter: RetrievalFilter | None = None,
    ) -> RetrievalResult:
        """Execute isolated code retrieval for `query` inside `repository_id`."""
        start_time = time.perf_counter()

        if not isinstance(repository_id, str) or not repository_id.strip():
            raise RetrievalError("repository_id must be a non-empty string.")
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("Query must be a non-empty string.")

        repo_id = repository_id.strip()
        cfg = config or self._default_config
        candidate_pool = max(
            cfg.top_k * cfg.candidate_multiplier,
            cfg.min_candidate_pool,
        )

        # Validate semantic availability when required.
        use_semantic = cfg.mode in (RetrievalMode.SEMANTIC, RetrievalMode.HYBRID)
        use_keyword = cfg.mode in (RetrievalMode.KEYWORD, RetrievalMode.HYBRID)

        if cfg.mode == RetrievalMode.SEMANTIC and (
            self._embedding_service is None or self._vector_store is None
        ):
            raise RetrievalError(
                "Semantic retrieval requires both embedding_service and vector_store."
            )

        if (
            cfg.mode == RetrievalMode.HYBRID
            and (self._embedding_service is None or self._vector_store is None)
        ):
            use_semantic = False

        # 1. Run semantic search.
        semantic_matches: list[tuple[str, float, str]] = []
        if use_semantic and self._embedding_service is not None and self._vector_store is not None:
            query_vector = self._embedding_service.embed_query(query)
            eq_filters = (
                retrieval_filter.to_vector_equality_filters()
                if retrieval_filter is not None
                else None
            )
            raw_hits = self._vector_store.query(
                repository_id=repo_id,
                query_vector=query_vector,
                top_k=candidate_pool,
                filters=eq_filters or None,
            )
            for hit in raw_hits:
                chunk = self._keyword_index.get_chunk(repo_id, hit.chunk_id)
                if chunk is None:
                    continue
                if not chunk_matches_filter(chunk, retrieval_filter):
                    continue
                semantic_matches.append((hit.chunk_id, hit.score, hit.document))

        # 2. Run BM25 keyword search (with optional query expansion).
        keyword_matches: tuple[tuple[CodeChunk, float], ...] = ()
        expanded_terms: tuple[str, ...] = ()
        if use_keyword:
            expander = self._query_expander if cfg.enable_query_expansion else None
            keyword_matches, expanded_terms = self._keyword_index.search(
                repository_id=repo_id,
                query=query,
                top_k=candidate_pool,
                retrieval_filter=retrieval_filter,
                expander=expander,
                expansion_weight=cfg.expansion_term_weight,
            )
        elif cfg.enable_query_expansion:
            _, expanded_terms = self._query_expander.expand(tokenize_code(query))

        # 3. Merge and rank candidates.
        candidates = self._merge_candidates(
            repo_id=repo_id,
            semantic_matches=semantic_matches,
            keyword_matches=keyword_matches,
        )
        self._score_candidates(
            candidates=candidates,
            query=query,
            config=cfg,
            use_semantic=bool(semantic_matches),
            use_keyword=bool(keyword_matches),
        )

        ranked = sorted(
            candidates.values(),
            key=lambda c: (-c.fused_score, c.chunk.chunk_id),
        )

        # 4. Deduplicate content & overlapping spans.
        deduped, content_dedup_count, overlap_dedup_count = self._deduplicate(
            ranked=ranked,
            config=cfg,
        )

        primary_candidates = deduped[: cfg.top_k]
        primary_hits = tuple(
            self._to_hit(state, retrieval_source="primary", relation_reason=None)
            for state in primary_candidates
        )

        # 5. Context expansion: related symbols + dependency graph neighbors.
        excluded_ids = {h.chunk_id for h in primary_hits}
        excluded_hashes = {h.content_hash for h in primary_hits if h.content_hash}

        related_hits: list[RetrievalHit] = []
        if cfg.enable_related_symbols and primary_candidates:
            related_hits = self._expand_related_symbols(
                repo_id=repo_id,
                seeds=primary_candidates[: cfg.expansion_seed_count],
                excluded_ids=excluded_ids,
                excluded_hashes=excluded_hashes,
                retrieval_filter=retrieval_filter,
                config=cfg,
            )

        dependency_hits: list[RetrievalHit] = []
        if (
            cfg.enable_dependency_expansion
            and primary_candidates
            and repo_id in self._dependency_graphs
        ):
            dependency_hits = self._expand_dependencies(
                repo_id=repo_id,
                seeds=primary_candidates[: cfg.expansion_seed_count],
                excluded_ids=excluded_ids,
                excluded_hashes=excluded_hashes,
                retrieval_filter=retrieval_filter,
                config=cfg,
            )

        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        stats = RetrievalStatistics(
            mode=cfg.mode,
            fusion_method=cfg.fusion_method,
            semantic_candidates=len(semantic_matches),
            keyword_candidates=len(keyword_matches),
            fused_candidates=len(candidates),
            deduplicated_content_count=content_dedup_count,
            deduplicated_overlap_count=overlap_dedup_count,
            primary_hits=len(primary_hits),
            related_symbol_hits=len(related_hits),
            dependency_hits=len(dependency_hits),
            elapsed_ms=elapsed_ms,
        )

        return RetrievalResult(
            repository_id=repo_id,
            query=query,
            expanded_terms=expanded_terms,
            hits=primary_hits,
            context_hits=tuple([*related_hits, *dependency_hits]),
            statistics=stats,
        )

    # --------------------------------------------------------
    # Candidate Merging, Fusion & Ranking
    # --------------------------------------------------------

    def _merge_candidates(
        self,
        repo_id: str,
        semantic_matches: Sequence[tuple[str, float, str]],
        keyword_matches: Sequence[tuple[CodeChunk, float]],
    ) -> dict[str, _CandidateState]:
        candidates: dict[str, _CandidateState] = {}

        for rank, (chunk_id, score, document) in enumerate(semantic_matches, start=1):
            chunk = self._keyword_index.get_chunk(repo_id, chunk_id)
            if chunk is None:
                continue
            candidates[chunk_id] = _CandidateState(
                chunk=chunk,
                document=document or chunk.embedding_text,
                semantic_score=score,
                semantic_rank=rank,
            )

        for rank, (chunk, score) in enumerate(keyword_matches, start=1):
            existing = candidates.get(chunk.chunk_id)
            if existing is None:
                candidates[chunk.chunk_id] = _CandidateState(
                    chunk=chunk,
                    document=chunk.embedding_text,
                    keyword_score=score,
                    keyword_rank=rank,
                )
            else:
                existing.keyword_score = score
                existing.keyword_rank = rank

        return candidates

    @staticmethod
    def _score_candidates(
        candidates: dict[str, _CandidateState],
        query: str,
        config: RetrievalConfig,
        use_semantic: bool,
        use_keyword: bool,
    ) -> None:
        if not candidates:
            return

        query_lower = query.strip().lower()

        if config.mode == RetrievalMode.SEMANTIC or (use_semantic and not use_keyword):
            for state in candidates.values():
                state.fused_score = state.semantic_score or 0.0
        elif config.mode == RetrievalMode.KEYWORD or (use_keyword and not use_semantic):
            for state in candidates.values():
                state.fused_score = state.keyword_score or 0.0
        elif config.fusion_method == FusionMethod.RRF:
            for state in candidates.values():
                score = 0.0
                if state.semantic_rank is not None:
                    score += config.semantic_weight / (config.rrf_k + state.semantic_rank)
                if state.keyword_rank is not None:
                    score += config.keyword_weight / (config.rrf_k + state.keyword_rank)
                state.fused_score = score
        else:
            sem_scores = [
                s.semantic_score for s in candidates.values() if s.semantic_score is not None
            ]
            kw_scores = [
                s.keyword_score for s in candidates.values() if s.keyword_score is not None
            ]
            sem_norm = _build_normalizer(sem_scores)
            kw_norm = _build_normalizer(kw_scores)

            for state in candidates.values():
                s_val = (
                    sem_norm(state.semantic_score)
                    if state.semantic_score is not None
                    else 0.0
                )
                k_val = (
                    kw_norm(state.keyword_score)
                    if state.keyword_score is not None
                    else 0.0
                )
                state.fused_score = (
                    config.semantic_weight * s_val + config.keyword_weight * k_val
                )

        if config.exact_symbol_boost > 0.0:
            for state in candidates.values():
                sym = (state.chunk.symbol_name or "").lower()
                qname = (state.chunk.qualified_name or "").lower()
                if query_lower and (query_lower == sym or query_lower == qname):
                    state.fused_score += config.exact_symbol_boost

    # --------------------------------------------------------
    # Context Deduplication
    # --------------------------------------------------------

    @staticmethod
    def _deduplicate(
        ranked: Sequence[_CandidateState],
        config: RetrievalConfig,
    ) -> tuple[list[_CandidateState], int, int]:
        kept: list[_CandidateState] = []
        seen_hashes: set[str] = set()
        kept_spans_by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)

        content_dedup_count = 0
        overlap_dedup_count = 0

        for state in ranked:
            chunk = state.chunk

            if config.deduplicate_by_content and chunk.content_hash:
                if chunk.content_hash in seen_hashes:
                    content_dedup_count += 1
                    continue

            if config.deduplicate_overlapping_spans:
                span = (chunk.start_line, chunk.end_line)
                if _is_overlapping_span(
                    span,
                    kept_spans_by_file[chunk.file_path],
                    config.overlap_threshold,
                ):
                    overlap_dedup_count += 1
                    continue

            kept.append(state)
            if chunk.content_hash:
                seen_hashes.add(chunk.content_hash)
            kept_spans_by_file[chunk.file_path].append(
                (chunk.start_line, chunk.end_line)
            )

        return kept, content_dedup_count, overlap_dedup_count

    # --------------------------------------------------------
    # Related Symbol & Dependency-Aware Expansion
    # --------------------------------------------------------

    def _expand_related_symbols(
        self,
        repo_id: str,
        seeds: Sequence[_CandidateState],
        excluded_ids: set[str],
        excluded_hashes: set[str],
        retrieval_filter: RetrievalFilter | None,
        config: RetrievalConfig,
    ) -> list[RetrievalHit]:
        if config.max_related_chunks <= 0 or config.max_related_per_seed <= 0:
            return []

        repo_index = self._repo_graph_indexes.get(repo_id)
        if repo_index is None:
            return []

        expanded: list[RetrievalHit] = []

        for seed_state in seeds:
            if len(expanded) >= config.max_related_chunks:
                break

            seed = seed_state.chunk
            seed_added = 0
            label = seed.qualified_name or seed.symbol_name or seed.file_path
            candidates: list[tuple[CodeChunk, str]] = []

            if seed.parent_chunk_id:
                parent_chunk = self._keyword_index.get_chunk(repo_id, seed.parent_chunk_id)
                if parent_chunk is not None:
                    candidates.append((parent_chunk, f"parent_of:{label}"))

            for child_id in seed.child_chunk_ids:
                child_chunk = self._keyword_index.get_chunk(repo_id, child_id)
                if child_chunk is not None:
                    candidates.append((child_chunk, f"child_of:{label}"))

            if seed.parent_symbol:
                siblings = repo_index.siblings_by_parent.get(
                    (seed.file_path, seed.parent_symbol), ()
                )
                for sib in siblings:
                    if sib.chunk_id != seed.chunk_id:
                        candidates.append((sib, f"sibling_of:{label}"))

            for cand_chunk, reason in candidates:
                if (
                    len(expanded) >= config.max_related_chunks
                    or seed_added >= config.max_related_per_seed
                ):
                    break
                if cand_chunk.chunk_id in excluded_ids:
                    continue
                if cand_chunk.content_hash in excluded_hashes:
                    continue
                if not chunk_matches_filter(cand_chunk, retrieval_filter):
                    continue

                excluded_ids.add(cand_chunk.chunk_id)
                if cand_chunk.content_hash:
                    excluded_hashes.add(cand_chunk.content_hash)

                expanded.append(
                    self._to_hit(
                        _CandidateState(
                            chunk=cand_chunk,
                            document=cand_chunk.embedding_text,
                            fused_score=seed_state.fused_score * 0.5,
                        ),
                        retrieval_source="related_symbol",
                        relation_reason=reason,
                    )
                )
                seed_added += 1

        return expanded

    def _expand_dependencies(
        self,
        repo_id: str,
        seeds: Sequence[_CandidateState],
        excluded_ids: set[str],
        excluded_hashes: set[str],
        retrieval_filter: RetrievalFilter | None,
        config: RetrievalConfig,
    ) -> list[RetrievalHit]:
        if config.max_dependency_chunks <= 0:
            return []

        repo_index = self._repo_graph_indexes.get(repo_id)
        if repo_index is None:
            return []

        expanded: list[RetrievalHit] = []
        visited_neighbor_nodes: set[str] = set()

        for seed_state in seeds:
            if len(expanded) >= config.max_dependency_chunks:
                break

            seed = seed_state.chunk
            node_ids: list[str] = []
            if seed.module_name and seed.module_name in repo_index.module_to_node_ids:
                node_ids.extend(repo_index.module_to_node_ids[seed.module_name])
            elif seed.file_path in repo_index.file_to_node_ids:
                node_ids.extend(repo_index.file_to_node_ids[seed.file_path])

            neighbors: list[tuple[str, str]] = []
            for node_id in sorted(set(node_ids)):
                for target_id in repo_index.outgoing.get(node_id, ()):
                    neighbors.append((target_id, f"depends_on:{target_id}"))
                if config.include_reverse_dependencies:
                    for source_id in repo_index.incoming.get(node_id, ()):
                        neighbors.append((source_id, f"imported_by:{source_id}"))

            for neighbor_id, reason in neighbors:
                if len(expanded) >= config.max_dependency_chunks:
                    break
                if neighbor_id in visited_neighbor_nodes:
                    continue
                visited_neighbor_nodes.add(neighbor_id)

                neighbor_chunks = self._chunks_for_graph_node(repo_index, neighbor_id)
                chosen = self._select_representative_chunk(
                    neighbor_chunks,
                    excluded_ids=excluded_ids,
                    excluded_hashes=excluded_hashes,
                    retrieval_filter=retrieval_filter,
                )
                if chosen is None:
                    continue

                excluded_ids.add(chosen.chunk_id)
                if chosen.content_hash:
                    excluded_hashes.add(chosen.content_hash)

                expanded.append(
                    self._to_hit(
                        _CandidateState(
                            chunk=chosen,
                            document=chosen.embedding_text,
                            fused_score=seed_state.fused_score * 0.4,
                        ),
                        retrieval_source="dependency",
                        relation_reason=reason,
                    )
                )

        return expanded

    @staticmethod
    def _chunks_for_graph_node(
        repo_index: _RepoGraphIndex,
        node_id: str,
    ) -> tuple[CodeChunk, ...]:
        if node_id in repo_index.chunks_by_module:
            return repo_index.chunks_by_module[node_id]
        if node_id in repo_index.chunks_by_file:
            return repo_index.chunks_by_file[node_id]
        return ()

    @staticmethod
    def _select_representative_chunk(
        chunks: Sequence[CodeChunk],
        excluded_ids: set[str],
        excluded_hashes: set[str],
        retrieval_filter: RetrievalFilter | None,
    ) -> CodeChunk | None:
        priority = {
            ChunkKind.CLASS_SUMMARY: 0,
            ChunkKind.CLASS: 1,
            ChunkKind.FUNCTION: 2,
            ChunkKind.METHOD: 3,
            ChunkKind.MODULE_HEADER: 4,
            ChunkKind.MODULE_CODE: 5,
        }
        eligible = [
            c
            for c in chunks
            if c.chunk_id not in excluded_ids
            and c.content_hash not in excluded_hashes
            and chunk_matches_filter(c, retrieval_filter)
        ]
        if not eligible:
            return None
        eligible.sort(
            key=lambda c: (priority.get(c.kind, 99), c.start_line, c.chunk_id)
        )
        return eligible[0]

    # --------------------------------------------------------
    # Internal Structural Index Builder
    # --------------------------------------------------------

    def _rebuild_repo_index(self, repository_id: str) -> None:
        chunks = self._keyword_index.get_all_chunks(repository_id)
        by_module: dict[str, list[CodeChunk]] = defaultdict(list)
        by_file: dict[str, list[CodeChunk]] = defaultdict(list)
        by_parent: dict[tuple[str, str], list[CodeChunk]] = defaultdict(list)

        for chunk in chunks:
            if chunk.module_name:
                by_module[chunk.module_name].append(chunk)
            by_file[chunk.file_path].append(chunk)
            if chunk.parent_symbol:
                by_parent[(chunk.file_path, chunk.parent_symbol)].append(chunk)

        outgoing: dict[str, set[str]] = defaultdict(set)
        incoming: dict[str, set[str]] = defaultdict(set)
        file_to_nodes: dict[str, set[str]] = defaultdict(set)
        module_to_nodes: dict[str, set[str]] = defaultdict(set)

        graph = self._dependency_graphs.get(repository_id)
        if graph is not None:
            for node in graph.nodes:
                if not node.is_internal:
                    continue
                if node.file_path:
                    file_to_nodes[node.file_path].add(node.node_id)
                module_to_nodes[node.name].add(node.node_id)

            for edge in graph.edges:
                if (
                    edge.dependency_kind != DependencyKind.INTERNAL
                    or edge.resolution_status != ResolutionStatus.RESOLVED
                    or edge.source_id == edge.target_id
                ):
                    continue
                outgoing[edge.source_id].add(edge.target_id)
                incoming[edge.target_id].add(edge.source_id)

        self._repo_graph_indexes[repository_id] = _RepoGraphIndex(
            outgoing={k: tuple(sorted(v)) for k, v in outgoing.items()},
            incoming={k: tuple(sorted(v)) for k, v in incoming.items()},
            file_to_node_ids={k: tuple(sorted(v)) for k, v in file_to_nodes.items()},
            module_to_node_ids={k: tuple(sorted(v)) for k, v in module_to_nodes.items()},
            chunks_by_module={
                k: tuple(sorted(v, key=lambda c: (c.start_line, c.start_byte, c.chunk_id)))
                for k, v in by_module.items()
            },
            chunks_by_file={
                k: tuple(sorted(v, key=lambda c: (c.start_line, c.start_byte, c.chunk_id)))
                for k, v in by_file.items()
            },
            siblings_by_parent={
                k: tuple(sorted(v, key=lambda c: (c.start_line, c.start_byte, c.chunk_id)))
                for k, v in by_parent.items()
            },
        )

    @staticmethod
    def _to_hit(
        state: _CandidateState,
        retrieval_source: str,
        relation_reason: str | None,
    ) -> RetrievalHit:
        chunk = state.chunk
        return RetrievalHit(
            chunk_id=chunk.chunk_id,
            score=state.fused_score,
            file_path=chunk.file_path,
            module_name=chunk.module_name,
            kind=chunk.kind.value,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            document=state.document,
            symbol_name=chunk.symbol_name,
            qualified_name=chunk.qualified_name,
            parent_symbol=chunk.parent_symbol,
            content_hash=chunk.content_hash,
            semantic_score=state.semantic_score,
            keyword_score=state.keyword_score,
            semantic_rank=state.semantic_rank,
            keyword_rank=state.keyword_rank,
            retrieval_source=retrieval_source,
            relation_reason=relation_reason,
            internal_dependencies=chunk.internal_dependencies,
            external_dependencies=chunk.external_dependencies,
        )


def _build_normalizer(scores: Sequence[float]):
    if not scores:
        return lambda _v: 0.0
    min_s = min(scores)
    max_s = max(scores)
    span = max_s - min_s
    if span == 0.0:
        return lambda _v: 1.0
    return lambda v: (v - min_s) / span


def _is_overlapping_span(
    candidate: tuple[int, int],
    existing_spans: Sequence[tuple[int, int]],
    threshold: float,
) -> bool:
    cand_start, cand_end = candidate
    cand_len = max(1, cand_end - cand_start + 1)

    for ex_start, ex_end in existing_spans:
        overlap_start = max(cand_start, ex_start)
        overlap_end = min(cand_end, ex_end)
        if overlap_end < overlap_start:
            continue
        overlap_len = overlap_end - overlap_start + 1
        ex_len = max(1, ex_end - ex_start + 1)
        ratio = overlap_len / min(cand_len, ex_len)
        if ratio >= threshold:
            return True

    return False

