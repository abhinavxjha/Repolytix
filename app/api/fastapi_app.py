import asyncio
import importlib
import json
import threading
from asyncio import to_thread
from contextlib import asynccontextmanager
from typing import Any, Callable

from app.analysis.models import AnalysisError
from app.api.models import APIError, BadRequestError
from app.api.service import RepolytixBackendService
from app.chunking.models import ChunkingError
from app.indexing.models import IndexingError
from app.rag.models import LLMProviderError, RAGError
from app.retrieval.models import RetrievalError


def create_fastapi_app(
    service: RepolytixBackendService,
    *,
    title: str = "Repolytix API",
    version: str = "0.1.0",
    cors_origins: list[str] | tuple[str, ...] | None = None,
    on_shutdown: Callable[[], None] | None = None,
) -> Any:
    """
    Create a FastAPI application wired to `RepolytixBackendService`.

    FastAPI is imported lazily so core library code and offline tests do not
    require installing web framework packages until serving HTTP traffic.
    """
    try:
        fastapi = importlib.import_module("fastapi")
        responses = importlib.import_module("fastapi.responses")
    except ImportError as exc:
        raise RuntimeError(
            "fastapi is not installed. Install it with: pip install fastapi uvicorn"
        ) from exc

    Request = fastapi.Request
    json_response = responses.JSONResponse

    @asynccontextmanager
    async def lifespan(_app: Any):
        try:
            yield
        finally:
            if on_shutdown is not None:
                on_shutdown()
            else:
                service.shutdown(wait=True)

    app = fastapi.FastAPI(
        title=title,
        version=version,
        description="AI-powered codebase intelligence platform API.",
        lifespan=lifespan,
    )

    if cors_origins:
        cors_mod = importlib.import_module("fastapi.middleware.cors")
        origins = [o.strip() for o in cors_origins if o and o.strip()]
        if origins:
            allow_all = "*" in origins
            app.add_middleware(
                cors_mod.CORSMiddleware,
                allow_origins=["*"] if allow_all else origins,
                allow_credentials=not allow_all,
                allow_methods=["*"],
                allow_headers=["*"],
            )

    @app.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> Any:
        return json_response(
            status_code=exc.status_code,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(LLMProviderError)
    async def handle_llm_error(_request: Request, exc: LLMProviderError) -> Any:
        return json_response(
            status_code=502,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(RAGError)
    async def handle_rag_error(_request: Request, exc: RAGError) -> Any:
        return json_response(
            status_code=400,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(RetrievalError)
    async def handle_retrieval_error(_request: Request, exc: RetrievalError) -> Any:
        return json_response(
            status_code=400,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(AnalysisError)
    async def handle_analysis_error(_request: Request, exc: AnalysisError) -> Any:
        return json_response(
            status_code=400,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(ChunkingError)
    async def handle_chunking_error(_request: Request, exc: ChunkingError) -> Any:
        return json_response(
            status_code=400,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(IndexingError)
    async def handle_indexing_error(_request: Request, exc: IndexingError) -> Any:
        return json_response(
            status_code=500,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    async def _read_json(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
        except ValueError as exc:
            raise BadRequestError("Request body must be valid JSON.") from exc
        if not isinstance(payload, dict):
            raise BadRequestError("Request body must be a JSON object.")
        return payload

    def _flag(payload, key, default):
        value = payload.get(key, default)
        if not isinstance(value, bool):
            raise BadRequestError(f"{key} must be true or false.")
        return value

    def _strings(payload, *keys):
        for key in keys:
            if payload.get(key) is not None and not isinstance(payload[key], str):
                raise BadRequestError(f"{key} must be a string.")

    def _check_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else None
        service.enforce_rate_limit(client_id=client_host)

    @app.get("/health", tags=["system"])
    def health() -> dict[str, Any]:
        return service.health()

    @app.get("/api/v1/llm/providers", tags=["llm"])
    def list_llm_providers() -> dict[str, Any]:
        return service.get_llm_providers()

    @app.post("/api/v1/repositories", tags=["repositories"], status_code=201)
    async def submit_repository(request: Request) -> Any:
        _check_rate_limit(request)
        payload = await _read_json(request)
        url = payload.get("url")
        local_path = payload.get("local_path")
        _strings(payload, "url", "local_path", "name")
        if url and local_path:
            raise BadRequestError("Provide only one repository URL or folder.")
        auto_index = _flag(payload, "auto_index", True)

        if url:
            repo, job = await to_thread(
                service.register_github_repository, url, auto_index=auto_index,
                local=getattr(app.state, "desktop", False),
            )
        elif local_path:
            if getattr(app.state, "desktop", None) is False:
                raise BadRequestError("Local folders require the desktop server.")
            repo, job = service.register_local_repository(
                local_path,
                name=payload.get("name"),
                auto_index=auto_index,
            )
        else:
            return json_response(
                status_code=400,
                content={
                    "error": "BadRequestError",
                    "detail": "Provide 'url' or 'local_path'.",
                },
            )

        return {
            "repository": repo.to_dict(),
            "job": job.to_dict() if job is not None else None,
        }

    @app.get("/api/v1/repositories", tags=["repositories"])
    def list_repositories(request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        return {
            "repositories": [r.to_dict() for r in service.list_repositories()],
            "active_jobs": [
                job.to_dict() for job in service.list_jobs()
                if job.status.value in ("queued", "running")
            ],
        }

    @app.get("/api/v1/repositories/{repository_id}", tags=["repositories"])
    def get_repository(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        return service.get_repository(repository_id).to_dict()

    @app.delete("/api/v1/repositories/{repository_id}", tags=["repositories"])
    def delete_repository(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        service.delete_repository(repository_id)
        return {"deleted": True, "repository_id": repository_id}

    @app.post(
        "/api/v1/repositories/{repository_id}/index",
        tags=["indexing"],
        status_code=202,
    )
    async def trigger_index(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        body = await request.body()
        full_rebuild = False
        if body:
            payload = await _read_json(request)
            full_rebuild = _flag(payload, "full_rebuild", False)
        job = service.start_indexing(repository_id, full_rebuild=full_rebuild)
        return job.to_dict()

    @app.get("/api/v1/repositories/{repository_id}/graph", tags=["analysis"])
    def get_graph(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        return service.get_dependency_graph(repository_id)

    @app.get("/api/v1/jobs/{job_id}", tags=["indexing"])
    def get_job(job_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        return service.get_job(job_id).to_dict()

    @app.get("/api/v1/repositories/{repository_id}/chunks", tags=["retrieval"])
    def get_file_chunks(repository_id: str, path: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        return service.file_chunks(repository_id, path)

    @app.post("/api/v1/repositories/{repository_id}/search", tags=["retrieval"])
    async def search_repository(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        payload = await _read_json(request)
        _strings(payload, "query", "mode", "fusion_method", "file_path_prefix")
        top_k = payload.get("top_k", 10)
        if type(top_k) is not int or top_k < 1:
            raise BadRequestError("top_k must be a positive integer.")
        kinds = payload.get("kinds", [])
        if not isinstance(kinds, list) or any(not isinstance(k, str) for k in kinds):
            raise BadRequestError("kinds must be a list of strings.")
        return await to_thread(
            service.search,
            repository_id,
            query=payload.get("query") or "",
            mode=str(payload.get("mode", "hybrid")),
            fusion_method=str(payload.get("fusion_method", "rrf")),
            top_k=top_k,
            file_path_prefix=payload.get("file_path_prefix"),
            kinds=tuple(kinds),
            enable_dependency_expansion=_flag(payload, "enable_dependency_expansion", True),
        )

    @app.post("/api/v1/repositories/{repository_id}/query", tags=["rag"])
    async def query_repository(repository_id: str, request: Request) -> dict[str, Any]:
        _check_rate_limit(request)
        payload = await _read_json(request)
        _strings(payload, "question", "session_id")
        options = dict(
            repository_id=repository_id,
            question=payload.get("question") or "",
            session_id=payload.get("session_id"),
            llm_api_key=request.headers.get("x-llm-api-key"),
            llm_provider=request.headers.get("x-llm-provider"),
            llm_model=request.headers.get("x-llm-model"),
            llm_base_url=request.headers.get("x-llm-base-url"),
        )
        if not _flag(payload, "stream", False):
            return await to_thread(service.query_rag, **options)

        async def events():
            # The provider uses blocking HTTP. Forward its deltas to the ASGI loop
            # without keeping a worker blocked waiting for the browser to read.
            loop = asyncio.get_running_loop()
            queue = asyncio.Queue()
            disconnected = threading.Event()

            def emit(text: str):
                if disconnected.is_set():
                    raise LLMProviderError("Client disconnected.")
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "delta", "text": text})

            async def run():
                try:
                    result = await to_thread(service.query_rag, **options, on_token=emit)
                    event = {"type": "done", "response": result}
                except (APIError, RAGError, RetrievalError) as exc:
                    event = {"type": "error", "detail": str(exc)}
                except Exception:
                    event = {"type": "error", "detail": "Generation failed. Please retry."}
                await queue.put(event)

            task = asyncio.create_task(run())
            try:
                while True:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=12)
                    except asyncio.TimeoutError:
                        yield b"\n"  # Keep proxies alive during retrieval and model startup.
                        continue
                    yield (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8")
                    if event["type"] != "delta":
                        break
            finally:
                disconnected.set()
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

        return responses.StreamingResponse(
            events(), media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store, no-transform", "X-Accel-Buffering": "no"},
        )

    return app
