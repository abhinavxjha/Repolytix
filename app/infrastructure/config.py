from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping


def load_dotenv_file(dotenv_path: str | Path = ".env", *, override: bool = False) -> bool:
    """
    Lightweight stdlib `.env` loader.

    Reads `KEY=VALUE` lines (ignoring comments, blank lines, and optional
    `export ` prefixes) and sets variables in `os.environ` without overwriting
    existing values unless `override=True`. Returns True if a file was loaded.
    """
    path = Path(dotenv_path)
    if not path.is_file():
        return False

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {'"', "'"}
        ):
            value = value[1:-1]

        if override or key not in os.environ:
            os.environ[key] = value

    return True


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Environment-driven application configuration."""

    environment: str = "development"
    storage_dir: str = "data/repositories"
    metadata_db_path: str = "data/repolytix.db"
    chroma_persist_dir: str = "data/chroma"
    embedding_provider: str = "auto"
    vector_store: str = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "gemini"
    llm_model: str = "gemini-2.5-flash"
    llm_base_url: str | None = None
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    rate_limit_requests: int = 60
    rate_limit_window_seconds: float = 60.0
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> AppSettings:
        src = os.environ if env is None else env
        defaults = cls()
        raw_base_url = src.get("REPOLYTIX_LLM_BASE_URL", "").strip()
        return cls(
            environment=src.get("REPOLYTIX_ENV", defaults.environment),
            storage_dir=src.get("REPOLYTIX_STORAGE_DIR", defaults.storage_dir),
            metadata_db_path=src.get("REPOLYTIX_METADATA_DB", defaults.metadata_db_path),
            chroma_persist_dir=src.get("REPOLYTIX_CHROMA_DIR", defaults.chroma_persist_dir),
            embedding_provider=src.get("REPOLYTIX_EMBEDDING_PROVIDER", defaults.embedding_provider).strip().lower(),
            vector_store=src.get("REPOLYTIX_VECTOR_STORE", defaults.vector_store).strip().lower(),
            embedding_model=src.get("REPOLYTIX_EMBEDDING_MODEL", defaults.embedding_model),
            llm_provider=src.get("REPOLYTIX_LLM_PROVIDER", defaults.llm_provider),
            llm_model=src.get("REPOLYTIX_LLM_MODEL", defaults.llm_model),
            llm_base_url=raw_base_url or defaults.llm_base_url,
            cors_origins=src.get("REPOLYTIX_CORS_ORIGINS", defaults.cors_origins),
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
