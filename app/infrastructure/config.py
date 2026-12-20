from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Mapping


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Environment-driven application configuration."""

    environment: str = "development"
    storage_dir: str = "data/repositories"
    metadata_db_path: str = "data/repolytix.db"
    chroma_persist_dir: str = "data/chroma"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    llm_provider: str = "ollama"
    llm_model: str = "qwen2.5-coder:7b"
    llm_base_url: str = "http://localhost:11434"
    require_auth: bool = False
    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppSettings:
        src = os.environ if env is None else env
        defaults = cls()
        return cls(
            environment=src.get("REPOLYTIX_ENV", defaults.environment),
            storage_dir=src.get("REPOLYTIX_STORAGE_DIR", defaults.storage_dir),
            metadata_db_path=src.get("REPOLYTIX_METADATA_DB", defaults.metadata_db_path),
            chroma_persist_dir=src.get("REPOLYTIX_CHROMA_DIR", defaults.chroma_persist_dir),
            embedding_model=src.get("REPOLYTIX_EMBEDDING_MODEL", defaults.embedding_model),
            llm_provider=src.get("REPOLYTIX_LLM_PROVIDER", defaults.llm_provider),
            llm_model=src.get("REPOLYTIX_LLM_MODEL", defaults.llm_model),
            llm_base_url=src.get("REPOLYTIX_LLM_BASE_URL", defaults.llm_base_url),
            require_auth=src.get("REPOLYTIX_REQUIRE_AUTH", "false").lower() in {"1", "true", "yes"},
            rate_limit_requests=int(src.get("REPOLYTIX_RATE_LIMIT_REQUESTS", str(defaults.rate_limit_requests))),
            rate_limit_window_seconds=float(
                src.get("REPOLYTIX_RATE_LIMIT_WINDOW_SECONDS", str(defaults.rate_limit_window_seconds))
            ),
            log_level=src.get("REPOLYTIX_LOG_LEVEL", defaults.log_level).upper(),
        )


class JSONLogFormatter(logging.Formatter):
    """Structured JSON log formatter suitable for production log aggregators."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO", json_format: bool = True) -> logging.Logger:
    logger = logging.getLogger("repolytix")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            JSONLogFormatter()
            if json_format
            else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    return logger
