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


def _build_service(tmp_path: Path, *, with_default_llm: bool = True):
    storage = tmp_path / "repos"
    metadata_store = SQLiteMetadataStore(tmp_path / "meta.db")
    vector_store = InMemoryVectorStore()
    emb_service = EmbeddingService(HashingEmbedder(), EmbeddingConfig(model_name="hash-api"))
    indexer = RepositoryIndexer(emb_service, vector_store, metadata_store)
    retrieval = RetrievalEngine(embedding_service=emb_service, vector_store=vector_store)
    rag = RAGPipeline(retrieval_engine=retrieval, llm_provider=StubLLM()) if with_default_llm else None
    limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60.0)
    service = RepolytixBackendService(
        repository_manager=RepositoryManager(str(storage)),
        dependency_analyzer=DependencyAnalyzer(use_installed_metadata=False),
        chunker=SemanticCodeChunker(),
        indexer=indexer,
        retrieval_engine=retrieval,
        rag_pipeline=rag,
        rate_limiter=limiter,
        config=BackendConfig(max_worker_threads=2),
    )
    return service, metadata_store


def test_backend_service_end_to_end_and_dynamic_llm(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    sample_repo = tmp_path / "sample_repo"
    _create_sample_repo(sample_repo)

    try:
        health = service.health()
        assert health["status"] == "ok"
        assert health["rag_enabled"] is True
        assert health["default_llm_provider"] == "stub"

        catalog = service.get_llm_providers()
        assert catalog["default_configured"] is True
        assert any(p["id"] == "gemini" for p in catalog["providers"])

        # Register & trigger background indexing job without any app API key.
        repo, job = service.register_local_repository(sample_repo, auto_index=True)
        assert job is not None
        service.wait_for_job(job.job_id)

        job_state = service.get_job(job.job_id)
        assert job_state.status == JobStatus.SUCCEEDED

        # Duplicate registration rejected.
        with pytest.raises(ConflictError):
            service.register_local_repository(sample_repo)

        # Graph, search, and default RAG endpoints all return JSON-serializable payloads.
        graph_payload = service.get_dependency_graph(repo.repository_id)
        assert "app.auth" in graph_payload["graph"]["adjacency"]["app.main"]
        assert json.loads(json.dumps(graph_payload))["repository_id"] == repo.repository_id

        chunks = service.file_chunks(repo.repository_id, "app/auth.py")["hits"]
        assert any(hit["symbol_name"] == "verify_token" for hit in chunks)
        assert all(hit["file_path"] == "app/auth.py" for hit in chunks)
        lines = [hit["start_line"] for hit in chunks]
        assert lines == sorted(lines)
        for path in ("app/", "../app/auth.py", "missing.py"):
            assert not service.file_chunks(repo.repository_id, path)["hits"]

        search_payload = service.search(repo.repository_id, "verify_token", top_k=3)
        assert search_payload["hits"][0]["file_path"] == "app/auth.py"

        rag_payload = service.query_rag(
            repo.repository_id,
            "How does verify_token work?",
            session_id="s1",
        )
        assert rag_payload["grounding"]["is_grounded"] is True
        assert rag_payload["key_source"] == "default"

        # User-provided LLM key overrides default dynamically per request.
        class UserStubLLM(StubLLM):
            @property
            def provider_name(self) -> str:
                return "groq"

            @property
            def model_name(self) -> str:
                return "openai/gpt-oss-120b"

        with patch("app.api.service.create_llm_provider", return_value=UserStubLLM()) as factory_mock:
            user_rag = service.query_rag(
                repo.repository_id,
                "How does verify_token work?",
                session_id="s1",
                llm_api_key="gsk_user_key",
                llm_provider="auto",
            )
        factory_mock.assert_called_once()
        assert factory_mock.call_args.kwargs["allow_private_base_url"] is False
        assert user_rag["key_source"] == "user"
        assert user_rag["provider_name"] == "groq"
        assert user_rag["model_name"] == "openai/gpt-oss-120b"

        # Missing repository returns NotFoundError.
        with pytest.raises(NotFoundError):
            service.get_repository("does-not-exist")

        # Delete cleans up repository state.
        service.delete_repository(repo.repository_id)
        assert service.list_repositories() == ()
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_byok_works_without_server_default_llm(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path, with_default_llm=False)
    sample_repo = tmp_path / "byok_repo"
    _create_sample_repo(sample_repo)
    try:
        assert service.health()["rag_enabled"] is False
        repo, job = service.register_local_repository(sample_repo, auto_index=True)
        assert job is not None
        service.wait_for_job(job.job_id)

        with pytest.raises(BadRequestError, match="Add your own LLM API key"):
            service.query_rag(repo.repository_id, "How does verify_token work?")

        with patch("app.api.service.create_llm_provider", return_value=StubLLM()):
            resp = service.query_rag(
                repo.repository_id,
                "How does verify_token work?",
                llm_api_key="AIzaUserKey",
            )
        assert resp["key_source"] == "user"
        assert resp["grounding"]["is_grounded"] is True
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_github_registration_invalid_url_and_lazy_fastapi_guard(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    try:
        def fake_clone(command, **_kwargs):
            dest = Path(command[-1])
            dest.mkdir(parents=True, exist_ok=True)
            _create_sample_repo(dest)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        with patch("app.ingestion.repository.subprocess.run", side_effect=fake_clone) as clone:
            repo, job = service.register_github_repository(
                "https://github.com/example/demo",
                auto_index=True,
            )
            # Simulate a lost 201 response and a second submission while indexing.
            same, resumed = service.register_github_repository("https://github.com/example/demo.git")
            assert same.repository_id == repo.repository_id
            assert resumed is None or resumed.job_id == job.job_id
            clone.assert_called_once()
            assert len(service.list_jobs(repo.repository_id)) == 1
        assert job is not None
        service.wait_for_job(job.job_id)
        assert service.get_repository(repo.repository_id).indexed is True

        with pytest.raises(BadRequestError):
            service.register_github_repository("http://evil.example.com/a/b")

        with patch.dict(sys.modules, {"fastapi": None}):
            with pytest.raises(RuntimeError, match="fastapi is not installed"):
                create_fastapi_app(service)
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_service_rate_limiting_enforced(tmp_path: Path):
    service, metadata_store = _build_service(tmp_path)
    try:
        for _ in range(20):
            service.enforce_rate_limit(client_id="same-ip")
        with pytest.raises(RateLimitError):
            service.enforce_rate_limit(client_id="same-ip")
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
        providers_resp = client.get("/api/v1/llm/providers")
        assert providers_resp.status_code == 200
        assert providers_resp.json()["default_configured"] is True

        preflight = client.options(
            "/api/v1/repositories/demo/query",
            headers={
                "Origin": "https://repolytix.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,x-llm-api-key,x-llm-provider,x-llm-model",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == (
            "https://repolytix.vercel.app"
        )

        # Open access: no X-API-Key required.
        assert client.get("/api/v1/repositories").status_code == 200

        # Malformed JSON returns 400 instead of 500.
        bad_json = client.post(
            "/api/v1/repositories",
            headers={"Content-Type": "application/json"},
            content="{not valid json",
        )
        assert bad_json.status_code == 400
        for invalid in ({"local_path": 12}, {"url": "x", "local_path": "y"},
                        {"url": "x", "auto_index": "false"}):
            assert client.post("/api/v1/repositories", json=invalid).status_code == 400
        for invalid in ({"top_k": "abc"}, {"kinds": 7}, {"query": ["bad"]}):
            assert client.post("/api/v1/repositories/x/search", json=invalid).status_code == 400
        submit = client.post(
            "/api/v1/repositories",
            json={"local_path": str(sample_repo), "auto_index": True},
        )
        assert submit.status_code == 201
        body = submit.json()
        repo_id = body["repository"]["repository_id"]
        job_id = body["job"]["job_id"]
        service.wait_for_job(job_id)

        job_resp = client.get(f"/api/v1/jobs/{job_id}")
        assert job_resp.status_code == 200
        assert job_resp.json()["status"] == "succeeded"

        graph_resp = client.get(f"/api/v1/repositories/{repo_id}/graph")
        assert graph_resp.status_code == 200
        assert "app.auth" in graph_resp.json()["graph"]["adjacency"]["app.main"]

        search_resp = client.post(
            f"/api/v1/repositories/{repo_id}/search",
            json={"query": "verify_token", "mode": "hybrid", "top_k": 3},
        )
        assert search_resp.status_code == 200
        assert search_resp.json()["hits"][0]["file_path"] == "app/auth.py"

        # Default server LLM query.
        query_resp = client.post(
            f"/api/v1/repositories/{repo_id}/query",
            json={"question": "How does verify_token work?", "session_id": "s1"},
        )
        assert query_resp.status_code == 200
        assert query_resp.json()["grounding"]["is_grounded"] is True
        assert query_resp.json()["key_source"] == "default"

        # Streaming preserves the final validated payload and normal JSON clients.
        class LiveProvider(StubLLM):
            supports_streaming = True

            def generate(self, messages, *, on_token, **kwargs):
                response = super().generate(messages, **kwargs)
                on_token(response.content[:5])
                on_token(response.content[5:])
                return response

        with patch("app.api.service.create_llm_provider", return_value=LiveProvider()):
            streamed = client.post(
                f"/api/v1/repositories/{repo_id}/query",
                headers={"X-LLM-API-Key": "dummy"},
                json={"question": "How does verify_token work?", "stream": True},
            )
        assert streamed.headers["content-type"].startswith("application/x-ndjson")
        events = [json.loads(line) for line in streamed.iter_lines() if line]
        assert [e["type"] for e in events] == ["delta", "delta", "done"]
        result = events[-1]["response"]
        assert result["answer"] == "".join(e["text"] for e in events[:-1])
        assert result["grounding"]["is_grounded"] and result["key_source"] == "user"
        failure = client.post(f"/api/v1/repositories/{repo_id}/query", json={"stream": True})
        assert failure.json()["type"] == "error"

        # Visitor-supplied LLM key headers route dynamically.
        with patch("app.api.service.create_llm_provider", return_value=StubLLM()):
            byok_resp = client.post(
                f"/api/v1/repositories/{repo_id}/query",
                headers={"X-LLM-API-Key": "AIzaVisitorKey", "X-LLM-Provider": "gemini"},
                json={"question": "How does verify_token work?", "session_id": "s1"},
            )
        assert byok_resp.status_code == 200
        assert byok_resp.json()["key_source"] == "user"

        del_resp = client.delete(f"/api/v1/repositories/{repo_id}")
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
    assert "/api/v1/llm/providers" in route_paths
    assert "/api/v1/repositories" in route_paths
    assert "/api/v1/repositories/{repository_id}/query" in route_paths
    assert "/api/v1/repositories/{repository_id}/graph" in route_paths
    assert "/api/v1/repositories/{repository_id}/search" in route_paths


def test_app_main_lightweight_mode_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("REPOLYTIX_STORAGE_DIR", str(tmp_path / "repos"))
    monkeypatch.setenv("REPOLYTIX_METADATA_DB", str(tmp_path / "meta.db"))
    monkeypatch.setenv("REPOLYTIX_CHROMA_DIR", str(tmp_path / "chroma"))
    monkeypatch.setenv("REPOLYTIX_EMBEDDING_PROVIDER", "lightweight")
    monkeypatch.setenv("REPOLYTIX_VECTOR_STORE", "memory")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    sample_repo = tmp_path / "demo_repo"
    _create_sample_repo(sample_repo)

    from app.infrastructure import AppSettings
    from app.main import build_service

    service, metadata_store = build_service(AppSettings.from_env())
    try:
        health = service.health()
        assert health["embedding_backend"] == "lightweight"
        assert health["vector_store_backend"] == "memory"

        repo, job = service.register_local_repository(sample_repo, auto_index=True)
        assert job is not None
        service.wait_for_job(job.job_id)
        assert service.get_repository(repo.repository_id).indexed is True
        results = service.search(repo.repository_id, "verify_token", mode="hybrid", top_k=3)
        assert results["hits"][0]["file_path"] == "app/auth.py"
    finally:
        service.shutdown(wait=True)
        metadata_store.close()


def test_graph_includes_navigable_import_diagnostics(tmp_path: Path):
    service, metadata = _build_service(tmp_path)
    repo_dir = tmp_path / "diagnostics"
    _create_sample_repo(repo_dir)
    (repo_dir / "app/auth.py").write_text(
        "# missing dependency\nfrom .missing import check\n", encoding="utf-8"
    )
    try:
        repo, _ = service.register_local_repository(repo_dir, auto_index=False)
        service.index_repository_sync(repo.repository_id)
        problems = service.get_dependency_graph(repo.repository_id)["unresolved_imports"]
        assert any(
            item["source_file"] == "app/auth.py"
            and item["start_line"] == 2
            and "missing" in item["statement"]
            and item["reason"]
            for item in problems
        )
    finally:
        service.shutdown()
        metadata.close()


def test_repository_inventory_search_redaction_and_reindex(tmp_path):
    service, store = _build_service(tmp_path)
    root = tmp_path / "mixed"
    root.mkdir()
    files = {
        "Cargo.toml": '[package]\nname="demo"\n[dependencies]\nserde="1"\n',
        "src/main.rs": "mod utils;\nuse std::env;\nfn main() {utils::go();}\n",
        "src/utils.rs": "pub fn go() {}\n",
        "README.md": "# An unusual zeromarker\n",
        ".github/workflows/test.yml": "name: build\n",
        "unknown.myformat": "hello ü 🌎\n",
        "data.bin": "abc\x00def",
        ".env.local": "SECRET=superprivate",
        "private.pem": "sensitive",
        "credentials.json": '{"a":"private"}',
        "test.json": '{"token":"superprivate","name":"demo"}',
        "notebook.ipynb": json.dumps({"cells": [{"source": ["print(8)"], "outputs": ["private"]}]}),
        "invalid.ipynb": "{",
        "big.txt": "x" * (2 * 1024 * 1024 + 1),
        "node_modules/pkg/index.js": "alert(1)",
    }
    for path, content in files.items():
        target = root / path
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(content, encoding="utf8")
    try:
        repo, _ = service.register_local_repository(root, auto_index=False)
        key = repo.repository_id
        service.index_repository_sync(key)
        result = service.get_dependency_graph(key)
        scope = result["coverage"]
        assert scope["primary_language"] == "Rust"
        assert scope["manifests"][0]["packages"] == ["serde"]
        assert "src/utils.rs" in result["graph"]["adjacency"]["src/main.rs"]
        rows = {f["path"]: f for f in scope["files"]}
        assert "node_modules/pkg/index.js" not in rows
        assert rows[".github/workflows/test.yml"]["indexed"]
        assert rows["unknown.myformat"]["indexed"]
        assert rows["test.json"]["redacted"]
        for path in ("big.txt", "invalid.ipynb", ".env.local", "credentials.json", "private.pem", "data.bin"):
            assert rows[path]["reason"]
            assert not service.file_chunks(key, path)["hits"]
        assert "superprivate" not in str(service.file_chunks(key, "test.json"))
        assert service.file_chunks(key, "notebook.ipynb")["hits"][0]["content"] == "print(8)"
        assert service.search(key, "zeromarker", mode="keyword")["hits"][0]["file_path"] == "README.md"
        response = service.query_rag(key, "Provide an architectural summary")
        assert "README.md" in str(response["context"])
        assert "src/main.rs" in str(response["context"])
        assert service.index_repository_sync(key)["indexing"]["statistics"]["embedded_chunks"] == 0
        (root / "README.md").unlink()
        service.index_repository_sync(key)
        assert not service.file_chunks(key, "README.md")["hits"]
    finally:
        service.shutdown()
        store.close()
