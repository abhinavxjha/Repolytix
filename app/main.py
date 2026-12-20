from __future__ import annotations

import importlib
import os
from typing import Any

from app.analysis import DependencyAnalyzer
from app.api import (
    APIKeyAuthenticator,
    BackendConfig,
    RepolytixBackendService,
    create_fastapi_app,
)
from app.chunking import SemanticCodeChunker
from app.indexing import (
    ChromaVectorStore,
    EmbeddingConfig,
    EmbeddingService,
    RepositoryIndexer,
    SQLiteMetadataStore,
    SentenceTransformerEmbeddingProvider,
)
from app.infrastructure import AppSettings, configure_logging, load_dotenv_file
from app.ingestion import RepositoryManager
from app.rag import (
    LLMProvider,
    RAGPipeline,
    create_llm_provider,
)
from app.retrieval import RetrievalEngine


def _detect_device() -> str:
    """Use REPOLYTIX_DEVICE if set, otherwise auto-select CUDA when available."""
    override = os.environ.get("REPOLYTIX_DEVICE", "").strip()
    if override:
        return override
    try:
        torch = importlib.import_module("torch")
        if bool(torch.cuda.is_available()):
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _parse_api_keys(raw: str | None) -> dict[str, str]:
    """
    Parse `REPOLYTIX_API_KEYS` as comma-separated `key:tenant` entries.

    A bare key without `:tenant` maps to the `default` tenant.
    """
    mapping: dict[str, str] = {}
    if not raw or not raw.strip():
        return mapping
    for item in raw.split(","):
        entry = item.strip()
        if not entry:
            continue
        if ":" in entry:
            key, tenant = entry.split(":", 1)
            if key.strip() and tenant.strip():
                mapping[key.strip()] = tenant.strip()
        else:
            mapping[entry] = "default"
    return mapping


def _build_llm_provider(settings: AppSettings, logger: Any) -> LLMProvider | None:
    try:
        return create_llm_provider(
            settings.llm_provider,
            model_name=settings.llm_model,
            base_url=settings.llm_base_url,
        )
    except ValueError as exc:
        logger.warning(
            f"LLM provider '{settings.llm_provider}' not configured ({exc}); "
            "starting without RAG generation enabled."
        )
        return None


def build_service(
    settings: AppSettings | None = None,
) -> tuple[RepolytixBackendService, SQLiteMetadataStore]:
    """Build the wired RepolytixBackendService from environment settings."""
    load_dotenv_file()
    cfg = settings or AppSettings.from_env()
    logger = configure_logging(
        level=cfg.log_level,
        json_format=(cfg.environment.lower() == "production"),
    )

    device = _detect_device()
    logger.info(
        f"Initializing Repolytix (env={cfg.environment}, "
        f"embedding_model={cfg.embedding_model}, device={device}, "
        f"llm_provider={cfg.llm_provider}, llm_model={cfg.llm_model})"
    )

    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_name=cfg.embedding_model,
        device=device,
    )
    embedding_service = EmbeddingService(
        provider=embedding_provider,
        config=EmbeddingConfig(model_name=cfg.embedding_model),
    )

    vector_store = ChromaVectorStore(persist_directory=cfg.chroma_persist_dir)
    metadata_store = SQLiteMetadataStore(cfg.metadata_db_path)
    chunker = SemanticCodeChunker()
    indexer = RepositoryIndexer(
        embedding_service=embedding_service,
        vector_store=vector_store,
        metadata_store=metadata_store,
        chunker=chunker,
    )
    retrieval_engine = RetrievalEngine(
        embedding_service=embedding_service,
        vector_store=vector_store,
    )

    llm_provider = _build_llm_provider(cfg, logger)
    rag_pipeline = (
        RAGPipeline(
            retrieval_engine=retrieval_engine,
            llm_provider=llm_provider,
        )
        if llm_provider is not None
        else None
    )

    api_keys = _parse_api_keys(os.environ.get("REPOLYTIX_API_KEYS"))
    authenticator = APIKeyAuthenticator(
        api_keys_to_tenants=api_keys,
        require_auth=cfg.require_auth,
    )

    service = RepolytixBackendService(
        repository_manager=RepositoryManager(storage_path=cfg.storage_dir),
        dependency_analyzer=DependencyAnalyzer(use_installed_metadata=False),
        chunker=chunker,
        indexer=indexer,
        retrieval_engine=retrieval_engine,
        rag_pipeline=rag_pipeline,
        authenticator=authenticator,
        config=BackendConfig(
            require_auth=cfg.require_auth,
            rate_limit_requests=cfg.rate_limit_requests,
            rate_limit_window_seconds=cfg.rate_limit_window_seconds,
        ),
    )
    return service, metadata_store


def create_app(settings: AppSettings | None = None) -> Any:
    """Create the live FastAPI ASGI application."""
    load_dotenv_file()
    cfg = settings or AppSettings.from_env()
    service, metadata_store = build_service(cfg)

    def _shutdown() -> None:
        service.shutdown(wait=True)
        metadata_store.close()

    origins = [o.strip() for o in cfg.cors_origins.split(",") if o.strip()]
    return create_fastapi_app(
        service,
        cors_origins=origins,
        on_shutdown=_shutdown,
    )


app = create_app()

