from __future__ import annotations

import threading
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.analysis import DependencyAnalysisResult, DependencyAnalyzer
from app.ingestion.catalog import snapshot
from app.api.jobs import BackgroundJobManager
from app.api.models import (
    BackendConfig,
    BadRequestError,
    ConflictError,
    JobRecord,
    JobStatus,
    NotFoundError,
    RepositoryRecord,
)
from app.api.security import SlidingWindowRateLimiter
from app.chunking import SemanticCodeChunker
from app.indexing import RepositoryIndexer, derive_repository_id
from app.ingestion.repository import RepositoryError, RepositoryManager
from app.rag import (
    ConversationHistory,
    RAGConfig,
    RAGPipeline,
    create_llm_provider,
    get_provider_rag_profile,
    list_supported_providers,
)
from app.retrieval import (
    FusionMethod,
    RetrievalConfig,
    RetrievalEngine,
    RetrievalFilter,
    RetrievalMode,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class RepolytixBackendService:
    """
    Framework-independent backend orchestrating repository submission,
    background indexing, dependency graph retrieval, hybrid code search,
    grounded RAG Q&A with default or user-provided LLM keys, and rate limiting.
    """

    def __init__(
        self,
        *,
        repository_manager: RepositoryManager,
        dependency_analyzer: DependencyAnalyzer,
        chunker: SemanticCodeChunker,
        indexer: RepositoryIndexer,
        retrieval_engine: RetrievalEngine,
        rag_pipeline: RAGPipeline | None = None,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        job_manager: BackgroundJobManager | None = None,
        config: BackendConfig | None = None,
        embedding_backend: str | None = None,
        vector_store_backend: str | None = None,
    ) -> None:
        self._config = config or BackendConfig()
        self._embedding_backend = embedding_backend
        self._vector_store_backend = vector_store_backend
        self._repo_manager = repository_manager
        self._dependency_analyzer = dependency_analyzer
        self._chunker = chunker
        self._indexer = indexer
        self._retrieval_engine = retrieval_engine
        self._rag_pipeline = rag_pipeline
        self._rag_history = (
            rag_pipeline.history if rag_pipeline is not None else ConversationHistory()
        )
        self._rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            max_requests=self._config.rate_limit_requests,
            window_seconds=self._config.rate_limit_window_seconds,
        )
        self._job_manager = job_manager or BackgroundJobManager(
            max_workers=self._config.max_worker_threads
        )

        self._lock = threading.RLock()
        self._index_lock = threading.Lock()
        # Serialize competing submissions for the same GitHub URL without
        # holding the repository list lock during network I/O.
        self._registration_locks = [threading.Lock() for _ in range(64)]
        self._repositories: dict[str, RepositoryRecord] = {}
        self._coverage = {}
        self._dependency_results: dict[str, DependencyAnalysisResult] = {}

    @property
    def _tenant_id(self) -> str:
        return self._config.default_tenant_id

    def shutdown(self, wait: bool = True) -> None:
        self._job_manager.shutdown(wait=wait)

    # --------------------------------------------------------
    # Rate Limiting & System Metadata
    # --------------------------------------------------------

    def enforce_rate_limit(self, client_id: str | None = None) -> None:
        """Enforce sliding-window rate limiting per client host."""
        self._rate_limiter.check(f"client:{client_id or 'global'}")

    def health(self) -> dict[str, Any]:
        with self._lock:
            repo_count = len(self._repositories)
        default_provider = (
            self._rag_pipeline.llm_provider.provider_name
            if self._rag_pipeline is not None
            else None
        )
        default_model = (
            self._rag_pipeline.llm_provider.model_name
            if self._rag_pipeline is not None
            else None
        )
        return {
            "status": "ok",
            "repositories": repo_count,
            "rag_enabled": self._rag_pipeline is not None,
            "default_llm_provider": default_provider,
            "default_llm_model": default_model,
            "embedding_backend": self._embedding_backend,
            "vector_store_backend": self._vector_store_backend,
        }

    def get_llm_providers(self) -> dict[str, Any]:
        """Return supported BYOK LLM providers and active server default metadata."""
        default_provider = (
            self._rag_pipeline.llm_provider.provider_name
            if self._rag_pipeline is not None
            else None
        )
        default_model = (
            self._rag_pipeline.llm_provider.model_name
            if self._rag_pipeline is not None
            else None
        )
        return {
            "default_configured": self._rag_pipeline is not None,
            "default_provider": default_provider,
            "default_model": default_model,
            "providers": list_supported_providers(),
        }

    # --------------------------------------------------------
    # Repository Management
    # --------------------------------------------------------

    def register_github_repository(
        self,
        url: str,
        *,
        auto_index: bool = True,
        local: bool = False,
    ) -> tuple[RepositoryRecord, JobRecord | None]:
        """Validate and clone a GitHub URL, optionally queuing indexing."""
        try:
            normalized = self._repo_manager.validate_url(url)
            key = normalized.casefold()
            with self._registration_locks[hash(key) % len(self._registration_locks)]:
                existing = next((r for r in self.list_repositories()
                                 if r.source_url and r.source_url.casefold() == key), None)
                if existing:
                    jobs = self.list_jobs(repository_id=existing.repository_id)
                    active = next((job for job in reversed(jobs)
                                   if job.status in (JobStatus.QUEUED, JobStatus.RUNNING)), None)
                    return self.get_repository(existing.repository_id), active

                cloned_path = self._repo_manager.stored_snapshot(normalized)
                if cloned_path is None:
                    cloned_path = self._repo_manager.clone(normalized, local=local)
                record = self._create_repository_record(
                    name=cloned_path.name,
                    source_url=normalized,
                    local_path=cloned_path,
                )
                job = self.start_indexing(record.repository_id) if auto_index else None
                return record, job
        except RepositoryError as exc:
            raise BadRequestError(str(exc)) from exc

    def register_local_repository(
        self,
        repository_path: str | Path,
        *,
        name: str | None = None,
        auto_index: bool = False,
    ) -> tuple[RepositoryRecord, JobRecord | None]:
        """Register an existing local directory for analysis and querying."""
        try:
            resolved = Path(repository_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise BadRequestError("Folder unavailable. Check the path on the computer running Repolytix.") from exc

        if not resolved.is_dir():
            raise BadRequestError("Repository path must be a directory.")

        record = self._create_repository_record(
            name=name or resolved.name,
            source_url=None,
            local_path=resolved,
        )
        job = self.start_indexing(record.repository_id) if auto_index else None
        return record, job

    def _create_repository_record(
        self,
        *,
        name: str,
        source_url: str | None,
        local_path: Path,
    ) -> RepositoryRecord:
        repo_id = derive_repository_id(f"{self._tenant_id}:{local_path}")
        with self._lock:
            if repo_id in self._repositories:
                raise ConflictError(
                    f"Repository '{name}' is already registered ({repo_id})."
                )
            record = RepositoryRecord(
                repository_id=repo_id,
                tenant_id=self._tenant_id,
                name=name,
                source_url=source_url,
                local_path=str(local_path),
                created_at=_utc_now(),
            )
            self._repositories[repo_id] = record
            return record

    def list_repositories(self) -> tuple[RepositoryRecord, ...]:
        with self._lock:
            repos = list(self._repositories.values())
        repos.sort(key=lambda r: (r.name.casefold(), r.repository_id))
        return tuple(repos)

    def get_repository(self, repository_id: str) -> RepositoryRecord:
        with self._lock:
            record = self._repositories.get(repository_id)
        if record is None:
            raise NotFoundError(f"Repository '{repository_id}' not found.")
        return record

    def delete_repository(self, repository_id: str) -> None:
        record = self.get_repository(repository_id)
        with self._index_lock:
            self._indexer.delete_repository(record.repository_id)
            self._retrieval_engine.delete_repository(record.repository_id)
            self._rag_history.clear_repository(record.repository_id)

            with self._lock:
                self._repositories.pop(record.repository_id, None)
                self._coverage.pop(record.repository_id, None)
                self._dependency_results.pop(record.repository_id, None)

    # --------------------------------------------------------
    # Indexing & Background Jobs
    # --------------------------------------------------------

    def start_indexing(
        self,
        repository_id: str,
        *,
        full_rebuild: bool = False,
    ) -> JobRecord:
        record = self.get_repository(repository_id)
        return self._job_manager.submit(
            tenant_id=self._tenant_id,
            repository_id=record.repository_id,
            job_type="index_repository",
            with_progress=True,
            task=lambda progress: self.index_repository_sync(
                record.repository_id,
                full_rebuild=full_rebuild, progress=progress,
            ),
        )

    def index_repository_sync(
        self,
        repository_id: str,
        *,
        full_rebuild: bool = False,
        progress: Callable[[str], None] = lambda stage: None,
    ) -> dict[str, Any]:
        record = self.get_repository(repository_id)
        repo_path = Path(record.local_path)

        progress("Inspecting files")
        with snapshot(repo_path) as (report, coverage):
            progress(f"Mapping imports across {len(report.source_files)} text files")
            dep_result = self._dependency_analyzer.analyze_from_report(report)
            progress("Preparing searchable text")
            chunk_result = self._chunker.chunk_from_report(
                report, dependency_result=dep_result, include_text=True,
            )
        dep_result = replace(dep_result, repository_root=str(repo_path),
                             module_discovery=replace(dep_result.module_discovery, repository_root=str(repo_path)))
        indexed = {chunk.file_path for chunk in chunk_result.chunks}
        analyzed = set(dep_result.analyzed_files)
        for row in coverage["files"]:
            row.update(indexed=row["path"] in indexed, analyzed=row["path"] in analyzed)
            if not row["indexed"]:
                row.setdefault("reason", "No searchable content")
        coverage.update(indexed=len(indexed), analyzed=len(analyzed),
                        source_count=sum(row["source"] for row in coverage["files"]))
        progress(f"Indexing {len(chunk_result.chunks):,} passages")

        with self._index_lock:
            # A background analysis can finish after deletion or re-registration.
            if self.get_repository(repository_id).created_at != record.created_at:
                raise ConflictError("Repository registration changed during indexing.")
            idx_result = self._indexer.index_chunking_result(
                repository_id=record.repository_id,
                chunking_result=chunk_result,
                repository_root=repo_path,
                full_rebuild=full_rebuild,
                progress=progress,
            )
            progress("Building the keyword search index")
            self._retrieval_engine.register_repository(
                record.repository_id,
                chunk_result.chunks,
                dependency_graph=dep_result.graph,
            )

            with self._lock:
                self._coverage[record.repository_id] = coverage
                self._dependency_results[record.repository_id] = dep_result
                self._repositories[record.repository_id] = RepositoryRecord(
                    repository_id=record.repository_id,
                    tenant_id=record.tenant_id,
                    name=record.name,
                    source_url=record.source_url,
                    local_path=record.local_path,
                    created_at=record.created_at,
                    indexed=True,
                    chunk_count=idx_result.statistics.total_indexed_chunks,
                    module_count=sum(node.is_internal for node in dep_result.graph.nodes),
                    last_indexed_at=idx_result.indexed_at,
                )

        return {
            "indexing": idx_result.to_dict(),
            "dependency_statistics": (
                asdict(dep_result.statistics)
                if dep_result.statistics is not None
                else None
            ),
        }

    def get_job(self, job_id: str) -> JobRecord:
        return self._job_manager.get(job_id, tenant_id=self._tenant_id)

    def wait_for_job(self, job_id: str, timeout: float = 30.0) -> None:
        self._job_manager.wait(job_id, timeout=timeout)

    def list_jobs(
        self,
        repository_id: str | None = None,
    ) -> tuple[JobRecord, ...]:
        if repository_id is not None:
            self.get_repository(repository_id)
        return self._job_manager.list_jobs(
            tenant_id=self._tenant_id,
            repository_id=repository_id,
        )

    # --------------------------------------------------------
    # Dependency Graph, Search & RAG Queries
    # --------------------------------------------------------

    def get_dependency_graph(
        self,
        repository_id: str,
    ) -> dict[str, Any]:
        record = self.get_repository(repository_id)
        with self._lock:
            coverage = self._coverage.get(record.repository_id)
            dep_result = self._dependency_results.get(record.repository_id)
        if dep_result is None:
            raise NotFoundError(
                f"Repository '{repository_id}' has not been indexed yet."
            )

        return {
            "repository_id": record.repository_id,
            "graph": dep_result.graph.to_dict(),
            "coverage": coverage,
            "cyclic_components": [
                {"nodes": list(c.nodes), "edges": [list(e) for e in c.edges]}
                for c in dep_result.cyclic_components
            ],
            "self_imports": list(dep_result.self_imports),
            "unresolved_imports": [
                {
                    "source_file": item.source_file,
                    "start_line": item.start_line,
                    "statement": item.statement,
                    "reason": item.reason,
                }
                for item in dep_result.unresolved_imports
            ],
            "statistics": (
                asdict(dep_result.statistics)
                if dep_result.statistics is not None
                else None
            ),
        }

    def file_chunks(self, repository_id: str, file_path: str) -> dict[str, Any]:
        with self._index_lock:
            record = self.get_repository(repository_id)
            if not record.indexed:
                raise BadRequestError("Index the repository before opening files.")
            hits = self._retrieval_engine.file_hits(repository_id, file_path)
            return {"hits": [hit.to_dict() for hit in hits]}

    def search(
        self,
        repository_id: str,
        query: str,
        *,
        mode: str = "hybrid",
        fusion_method: str = "rrf",
        top_k: int = 10,
        file_path_prefix: str | None = None,
        kinds: tuple[str, ...] = (),
        enable_dependency_expansion: bool = True,
    ) -> dict[str, Any]:
        record = self.get_repository(repository_id)
        if not record.indexed:
            raise BadRequestError(
                f"Repository '{repository_id}' must be indexed before searching."
            )

        try:
            parsed_mode = RetrievalMode(mode)
            parsed_fusion = FusionMethod(fusion_method)
        except ValueError as exc:
            raise BadRequestError(str(exc)) from exc

        cfg = RetrievalConfig(
            mode=parsed_mode,
            fusion_method=parsed_fusion,
            top_k=top_k,
            enable_dependency_expansion=enable_dependency_expansion,
        )
        flt = RetrievalFilter(
            file_path_prefix=file_path_prefix,
            kinds=kinds,
        )
        with self._index_lock:
            result = self._retrieval_engine.retrieve(
                record.repository_id,
                query,
                config=cfg,
                retrieval_filter=flt,
            )
        return result.to_dict()

    def query_rag(
        self,
        repository_id: str,
        question: str,
        *,
        session_id: str | None = None,
        config: RAGConfig | None = None,
        llm_api_key: str | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        llm_base_url: str | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        record = self.get_repository(repository_id)
        if not record.indexed:
            raise BadRequestError(
                f"Repository '{repository_id}' must be indexed before querying."
            )

        clean_user_key = (
            llm_api_key.strip()
            if isinstance(llm_api_key, str) and llm_api_key.strip()
            else None
        )

        if clean_user_key is not None:
            try:
                dynamic_provider = create_llm_provider(
                    llm_provider or "auto",
                    model_name=llm_model,
                    api_key=clean_user_key,
                    base_url=llm_base_url,
                    allow_private_base_url=False,
                )
            except ValueError as exc:
                raise BadRequestError(str(exc)) from exc

            profile = get_provider_rag_profile(dynamic_provider.provider_name)
            effective_cfg = config or RAGConfig(**profile)
            pipeline = RAGPipeline(
                retrieval_engine=self._retrieval_engine,
                llm_provider=dynamic_provider,
                conversation_history=self._rag_history,
                default_config=effective_cfg,
            )
            key_source = "user"
        elif self._rag_pipeline is not None:
            pipeline = self._rag_pipeline
            effective_cfg = config
            key_source = "default"
        else:
            raise BadRequestError(
                "No LLM API key is configured on this server. "
                "Add your own LLM API key in LLM Settings to enable RAG Chat."
            )

        with self._index_lock:
            response = pipeline.ask(
                record.repository_id,
                question,
                session_id=session_id,
                config=effective_cfg,
                on_token=on_token,
            )
        payload = response.to_dict()
        payload["key_source"] = key_source
        return payload
