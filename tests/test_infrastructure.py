from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

from app.infrastructure import (
    AppSettings,
    DatabaseConfig,
    JSONLogFormatter,
    LocalStorageBackend,
    MetricsRegistry,
    POSTGRES_SCHEMA_SQL,
    StorageError,
    TTLCache,
    load_dotenv_file,
)


def test_app_settings_from_env_and_json_logger():
    settings = AppSettings.from_env(
        {
            "REPOLYTIX_ENV": "production",
            "REPOLYTIX_REQUIRE_AUTH": "true",
            "REPOLYTIX_RATE_LIMIT_REQUESTS": "120",
            "REPOLYTIX_LOG_LEVEL": "debug",
        }
    )
    assert settings.environment == "production"
    assert settings.require_auth is True
    assert settings.rate_limit_requests == 120
    assert settings.log_level == "DEBUG"

    record = logging.LogRecord("repolytix", logging.INFO, "", 0, "hello", (), None)
    formatted = json.loads(JSONLogFormatter().format(record))
    assert formatted["message"] == "hello"
    assert formatted["level"] == "INFO"


def test_local_storage_backend_operations_and_boundary_guards(tmp_path: Path):
    storage = LocalStorageBackend(tmp_path / "store")
    saved = storage.write_bytes("repos/demo/meta.json", b'{"ok":true}')
    assert saved == "repos/demo/meta.json"
    assert storage.exists(saved)
    assert storage.read_bytes(saved) == b'{"ok":true}'
    assert storage.list_keys("repos/") == ("repos/demo/meta.json",)

    storage.delete(saved)
    assert not storage.exists(saved)

    with pytest.raises(StorageError):
        storage.write_bytes("../escape.txt", b"no")
    with pytest.raises(StorageError):
        storage.read_bytes("repos\\bad.txt")
    with pytest.raises(StorageError):
        storage.read_bytes("missing.bin")


def test_ttl_cache_lru_and_expiry():
    now = [10.0]
    cache: TTLCache[str] = TTLCache(max_size=2, ttl_seconds=5.0, clock=lambda: now[0])
    cache.set("a", "1")
    cache.set("b", "2")
    assert cache.get("a") == "1"  # refreshes LRU order
    cache.set("c", "3")  # evicts "b"
    assert cache.get("b") is None
    assert cache.get("a") == "1"
    assert cache.get("c") == "3"

    now[0] = 16.0
    assert cache.get("a") is None
    assert len(cache) == 0


def test_metrics_registry_and_postgres_schema():
    metrics = MetricsRegistry()
    metrics.increment("requests", 2)
    metrics.observe_ms("query_ms", 10.0)
    metrics.observe_ms("query_ms", 20.0)
    snap = metrics.snapshot()
    assert snap["counters"]["requests"] == 2
    assert snap["timings"]["query_ms"]["avg_ms"] == 15.0
    assert snap["timings"]["query_ms"]["max_ms"] == 20.0

    cfg = DatabaseConfig(dialect="postgresql", dsn="postgresql://localhost/repolytix")
    assert cfg.dialect == "postgresql"
    assert "CREATE TABLE IF NOT EXISTS indexed_chunks" in POSTGRES_SCHEMA_SQL
    with pytest.raises(ValueError):
        DatabaseConfig(dialect="oracle", dsn="x")


def test_load_dotenv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "REPOLYTIX_TEST_A=alpha\n"
        'REPOLYTIX_TEST_B="quoted value"\n'
        "export REPOLYTIX_TEST_C='single'\n"
        "REPOLYTIX_TEST_EXISTING=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("REPOLYTIX_TEST_A", raising=False)
    monkeypatch.delenv("REPOLYTIX_TEST_B", raising=False)
    monkeypatch.delenv("REPOLYTIX_TEST_C", raising=False)
    monkeypatch.setenv("REPOLYTIX_TEST_EXISTING", "real_env")

    assert load_dotenv_file(tmp_path / "missing.env") is False
    assert load_dotenv_file(env_file) is True
    assert __import__("os").environ["REPOLYTIX_TEST_A"] == "alpha"
    assert __import__("os").environ["REPOLYTIX_TEST_B"] == "quoted value"
    assert __import__("os").environ["REPOLYTIX_TEST_C"] == "single"
    assert __import__("os").environ["REPOLYTIX_TEST_EXISTING"] == "real_env"

    assert load_dotenv_file(env_file, override=True) is True
    assert __import__("os").environ["REPOLYTIX_TEST_EXISTING"] == "from_file"

