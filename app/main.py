from __future__ import annotations

import importlib
import importlib.util
import os
from typing import Any

from app.analysis import DependencyAnalyzer
from app.api import (
    BackendConfig,
    RepolytixBackendService,
    create_fastapi_app,
)
from app.chunking import SemanticCodeChunker
from app.indexing import (
    ChromaVectorStore,
    EmbeddingConfig,
    EmbeddingProvider,
    EmbeddingService,
    InMemoryVectorStore,
    LightweightHashingEmbeddingProvider,
    RepositoryIndexer,
    SQLiteMetadataStore,
    SentenceTransformerEmbeddingProvider,
    VectorStore,
)
from app.infrastructure import AppSettings, configure_logging, load_dotenv_file
from app.ingestion import RepositoryManager
from app.rag import (
    LLMProvider,
    RAGConfig,
    RAGPipeline,
    create_llm_provider,
    get_provider_rag_profile,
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


def _build_embedding_provider(
    settings: AppSettings,
    device: str,
    logger: Any,
) -> tuple[EmbeddingProvider, str, str]:
    mode = settings.embedding_provider.strip().lower()
    if mode == "auto":
        has_st = importlib.util.find_spec("sentence_transformers") is not None
        mode = "sentence-transformers" if has_st else "lightweight"

    if mode in {"lightweight", "hashing", "hash"}:
        provider = LightweightHashingEmbeddingProvider()
        logger.info(
            "Using lightweight zero-ML hashing embeddings "
            "(suitable for low-memory cloud deployments)."
        )
        return provider, "lightweight", provider.model_name

    if mode in {"sentence-transformers", "sentence_transformers", "st"}:
        provider = SentenceTransformerEmbeddingProvider(
            model_name=settings.embedding_model,
            device=device,
        )
        return provider, "sentence-transformers", settings.embedding_model

    raise ValueError(
        f"Unsupported REPOLYTIX_EMBEDDING_PROVIDER {settings.embedding_provider!r}. "
        "Choose one of: auto, sentence-transformers, lightweight."
    )


def _build_vector_store(
    settings: AppSettings,
    logger: Any,
) -> tuple[VectorStore, str]:
    mode = settings.vector_store.strip().lower()
    if mode == "auto":
        has_chroma = importlib.util.find_spec("chromadb") is not None
        mode = "chroma" if has_chroma else "memory"

    if mode in {"memory", "in-memory", "in_memory"}:
        logger.info("Using in-memory vector store (low-memory mode).")
        return InMemoryVectorStore(), "memory"

    if mode in {"chroma", "chromadb"}:
        return ChromaVectorStore(persist_directory=settings.chroma_persist_dir), "chroma"

    raise ValueError(
        f"Unsupported REPOLYTIX_VECTOR_STORE {settings.vector_store!r}. "
        "Choose one of: auto, chroma, memory."
    )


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
    embedding_provider, emb_backend, emb_model_name = _build_embedding_provider(
        cfg, device, logger
    )
    vector_store, store_backend = _build_vector_store(cfg, logger)

    logger.info(
        f"Initializing Repolytix (env={cfg.environment}, "
        f"embedding_provider={emb_backend}, embedding_model={emb_model_name}, "
        f"vector_store={store_backend}, device={device}, "
        f"llm_provider={cfg.llm_provider}, llm_model={cfg.llm_model})"
    )

    embedding_service = EmbeddingService(
        provider=embedding_provider,
        config=EmbeddingConfig(model_name=emb_model_name),
    )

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
            default_config=RAGConfig(**get_provider_rag_profile(llm_provider.provider_name)),
        )
        if llm_provider is not None
        else None
    )

    service = RepolytixBackendService(
        repository_manager=RepositoryManager(storage_path=cfg.storage_dir),
        dependency_analyzer=DependencyAnalyzer(use_installed_metadata=False, analyze_unindexed_files=True),
        chunker=chunker,
        indexer=indexer,
        retrieval_engine=retrieval_engine,
        rag_pipeline=rag_pipeline,
        config=BackendConfig(
            rate_limit_requests=cfg.rate_limit_requests,
            rate_limit_window_seconds=cfg.rate_limit_window_seconds,
        ),
        embedding_backend=emb_backend,
        vector_store_backend=store_backend,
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
    application = create_fastapi_app(
        service,
        cors_origins=origins,
        on_shutdown=_shutdown,
    )
    application.state.desktop = False
    return application


app = create_app()

