from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Sequence
from unittest.mock import patch

import pytest

from app.analysis import DependencyAnalyzer
from app.api import (
    APIKeyAuthenticator,
    BackendConfig,
    BadRequestError,
    ConflictError,
    JobStatus,
    NotFoundError,
    RateLimitError,
    RepolytixBackendService,
    SlidingWindowRateLimiter,
    create_fastapi_app,
)
from app.chunking import SemanticCodeChunker
from app.indexing import (
    EmbeddingConfig,
    EmbeddingService,
    InMemoryVectorStore,
    RepositoryIndexer,
    SQLiteMetadataStore,
    normalize_vector,
)
from app.ingestion.repository import RepositoryManager
from app.rag import LLMMessage, LLMResponse, RAGPipeline
from app.retrieval import RetrievalEngine


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingEmbedder:
    @property
    def model_name(self) -> str:
        return "hash-api"

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            buckets = [0.0] * 48
            for token in _TOKEN_RE.findall(text.lower()):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % 48
                buckets[idx] += 1.0
            vectors.append(normalize_vector(buckets) if normalize else tuple(buckets))
        return vectors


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
            content="`verify_token()` checks tokens [app/auth.py:1-2].",
            model_name=self.model_name,
            provider_name=self.provider_name,
        )


def _create_sample_repo(root: Path) -> None:
    (root / "app").mkdir(parents=True, exist_ok=True)
    (root / "app/__init__.py").write_text("", encoding="utf-8")
    (root / "app/auth.py").write_text(
        "def verify_token(tok):\n    return bool(tok)\n",
        encoding="utf-8",
    )
    (root / "app/main.py").write_text(
        "from .auth import verify_token\n\ndef handle(t):\n    return verify_token(t)\n",
        encoding="utf-8",
    )


def _build_service(tmp_path: Path):
    storage = tmp_path / "repos"
    metadata_store = SQLiteMetadataStore(tmp_path / "meta.db")
    vector_store = InMemoryVectorStore()
    emb_service = EmbeddingService(HashingEmbedder(), EmbeddingConfig(model_name="hash-api"))
    indexer = RepositoryIndexer(emb_service, vector_store, metadata_store)
    retrieval = RetrievalEngine(embedding_service=emb_service, vector_store=vector_store)
    rag = RAGPipeline(retrieval_engine=retrieval, llm_provider=StubLLM())
    auth = APIKeyAuthenticator(
        {"alpha-key": "tenant-a", "beta-key": "tenant-b"},
        require_auth=True,
    )
    limiter = SlidingWindowRateLimiter(max_requests=10, window_seconds=60.0)
    service = RepolytixBackendService(
        repository_manager=RepositoryManager(str(storage)),
        dependency_analyzer=DependencyAnalyzer(use_installed_metadata=False),
        chunker=SemanticCodeChunker(),
        indexer=indexer,
        retrieval_engine=retrieval,
        rag_pipeline=rag,
        authenticator=auth,
        rate_limiter=limiter,
        config=BackendConfig(require_auth=True, max_worker_threads=2),
    )
    return service, metadata_store


def test_backend_service_end_to_end_and_tenant_isolation(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    sample_repo = tmp_path / "sample_repo"
    _create_sample_repo(sample_repo)

    try:
        assert service.health()["status"] == "ok"

        auth_a = service.authorize("alpha-key", client_id="127.0.0.1")
        auth_b = service.authorize("beta-key", client_id="127.0.0.2")

        # Register & trigger background indexing job.
        repo, job = service.register_local_repository(auth_a, sample_repo, auto_index=True)
        assert job is not None
        service.wait_for_job(job.job_id)

        job_state = service.get_job(auth_a, job.job_id)
        assert job_state.status == JobStatus.SUCCEEDED

        # Duplicate registration rejected.
        with pytest.raises(ConflictError):
            service.register_local_repository(auth_a, sample_repo)

        # Graph, search, and RAG endpoints all return JSON-serializable payloads.
        graph_payload = service.get_dependency_graph(auth_a, repo.repository_id)
        assert "app.auth" in graph_payload["graph"]["adjacency"]["app.main"]
        assert json.loads(json.dumps(graph_payload))["repository_id"] == repo.repository_id

        search_payload = service.search(auth_a, repo.repository_id, "verify_token", top_k=3)
        assert search_payload["hits"][0]["file_path"] == "app/auth.py"

        rag_payload = service.query_rag(
            auth_a,
            repo.repository_id,
            "How does verify_token work?",
            session_id="s1",
        )
        assert rag_payload["grounding"]["is_grounded"] is True

        # Strict tenant isolation across every operation.
        assert service.list_repositories(auth_b) == ()
        with pytest.raises(NotFoundError):
            service.get_repository(auth_b, repo.repository_id)
        with pytest.raises(NotFoundError):
            service.get_dependency_graph(auth_b, repo.repository_id)
        with pytest.raises(NotFoundError):
            service.search(auth_b, repo.repository_id, "verify_token")
        with pytest.raises(NotFoundError):
            service.query_rag(auth_b, repo.repository_id, "verify_token")
        with pytest.raises(NotFoundError):
            service.delete_repository(auth_b, repo.repository_id)
        with pytest.raises(NotFoundError):
            service.get_job(auth_b, job.job_id)

        # Delete cleans up repository state.
        service.delete_repository(auth_a, repo.repository_id)
        assert service.list_repositories(auth_a) == ()
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_github_registration_invalid_url_and_lazy_fastapi_guard(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    try:
        auth_a = service.authorize("alpha-key")

        def fake_clone(command, **_kwargs):
            dest = Path(command[-1])
            dest.mkdir(parents=True, exist_ok=True)
            _create_sample_repo(dest)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("app.ingestion.repository.subprocess.run", side_effect=fake_clone):
            repo, job = service.register_github_repository(
                auth_a,
                "https://github.com/example/demo",
                auto_index=True,
            )
        assert job is not None
        service.wait_for_job(job.job_id)
        assert service.get_repository(auth_a, repo.repository_id).indexed is True

        with pytest.raises(BadRequestError):
            service.register_github_repository(auth_a, "http://evil.example.com/a/b")

        with patch.dict(sys.modules, {"fastapi": None}):
            with pytest.raises(RuntimeError, match="fastapi is not installed"):
                create_fastapi_app(service)
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_service_rate_limiting_enforced(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    try:
        for _ in range(10):
            service.authorize("alpha-key", client_id="same-ip")
        with pytest.raises(RateLimitError):
            service.authorize("alpha-key", client_id="same-ip")
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_live_fastapi_routes_with_test_client(tmp_path: Path):
    testclient_mod = pytest.importorskip("fastapi.testclient")
    TestClient = testclient_mod.TestClient

    service, metadata_store = _build_service(tmp_path)
    sample_repo = tmp_path / "http_repo"
    _create_sample_repo(sample_repo)

    fastapi_app = create_fastapi_app(
        service,
        cors_origins=["https://repolytix.vercel.app"],
        on_shutdown=lambda: (service.shutdown(wait=True), metadata_store.close()),
    )

    with TestClient(fastapi_app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health").json()["status"] == "ok"
        preflight = client.options(
            "/health",
            headers={
                "Origin": "https://repolytix.vercel.app",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert preflight.headers.get("access-control-allow-origin") == (
            "https://repolytix.vercel.app"
        )

        # Missing auth rejected with 401.
        assert client.get("/api/v1/repositories").status_code == 401

        headers = {"X-API-Key": "alpha-key"}
        # Malformed JSON returns 400 instead of 500.
        bad_json = client.post(
            "/api/v1/repositories",
            headers={**headers, "Content-Type": "application/json"},
            content="{not valid json",
        )
        assert bad_json.status_code == 400
        submit = client.post(
            "/api/v1/repositories",
            headers=headers,
            json={"local_path": str(sample_repo), "auto_index": True},
        )
        assert submit.status_code == 201
        body = submit.json()
        repo_id = body["repository"]["repository_id"]
        job_id = body["job"]["job_id"]
        service.wait_for_job(job_id)

        job_resp = client.get(f"/api/v1/jobs/{job_id}", headers=headers)
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "succeeded"

        graph_resp = client.get(f"/api/v1/repositories/{repo_id}/graph", headers=headers)
        assert graph_resp.status_code == 200
        assert "app.auth" in graph_resp.json()["graph"]["adjacency"]["app.main"]

        search_resp = client.post(
            f"/api/v1/repositories/{repo_id}/search",
            headers=headers,
            json={"query": "verify_token", "mode": "hybrid", "top_k": 3},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["hits"][0]["file_path"] == "app/auth.py"

        query_resp = client.post(
            f"/api/v1/repositories/{repo_id}/query",
            headers=headers,
            json={"question": "How does verify_token work?", "session_id": "s1"},
        )
        assert query_resp.status_code == 200
        assert query_resp.json()["grounding"]["is_grounded"] is True

        # Cross-tenant access returns 404.
        assert (
            client.get(
                f"/api/v1/repositories/{repo_id}",
                headers={"Authorization": "Bearer beta-key"},
            ).status_code
            == 404
        )

        del_resp = client.delete(f"/api/v1/repositories/{repo_id}", headers=headers)
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True


def test_app_main_create_app_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("REPOLYTIX_STORAGE_DIR", str(tmp_path / "repos"))
    monkeypatch.setenv("REPOLYTIX_METADATA_DB", str(tmp_path / "meta.db"))
    monkeypatch.setenv("REPOLYTIX_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("REPOLYTIX_DEVICE", "cpu")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    from app.infrastructure import AppSettings
    from app.main import create_app

    settings = AppSettings.from_env()
    live_app = create_app(settings)
    route_paths = {route.path for route in live_app.routes}
    assert "/health" in route_paths
    assert "/api/v1/repositories" in route_paths
    assert "/api/v1/repositories/{repository_id}/query" in route_paths
    assert "/api/v1/repositories/{repository_id}/graph" in route_paths
    assert "/api/v1/repositories/{repository_id}/search" in route_paths

