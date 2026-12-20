from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable


class StorageError(Exception):
    """Raised when storage backend operations fail or violate boundaries."""


@runtime_checkable
class StorageBackend(Protocol):
    """Abstract artifact/repository storage backend (local or cloud object store)."""

    def write_bytes(self, key: str, data: bytes) -> str: ...
    def read_bytes(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...
    def delete(self, key: str) -> None: ...
    def list_keys(self, prefix: str = "") -> tuple[str, ...]: ...


class LocalStorageBackend:
    """Boundary-enforced local filesystem implementation of `StorageBackend`."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir).expanduser().resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    def _resolve_key(self, key: str) -> Path:
        if not isinstance(key, str) or not key.strip():
            raise StorageError("Storage key must be a non-empty string.")
        if "\\" in key or key.startswith("/"):
            raise StorageError(f"Invalid storage key: {key!r}")
        candidate = (self._root / key).resolve(strict=False)
        if not candidate.is_relative_to(self._root) or candidate == self._root:
            raise StorageError(f"Storage key escapes root directory: {key!r}")
        return candidate

    def write_bytes(self, key: str, data: bytes) -> str:
        target = self._resolve_key(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return target.relative_to(self._root).as_posix()

    def read_bytes(self, key: str) -> bytes:
        target = self._resolve_key(key)
        if target.is_symlink():
            raise StorageError(f"Refusing to read symlinked storage key: {key!r}")
        if not target.is_file():
            raise StorageError(f"Storage key not found: {key!r}")
        return target.read_bytes()

    def exists(self, key: str) -> bool:
        target = self._resolve_key(key)
        return target.is_file() and not target.is_symlink()

    def delete(self, key: str) -> None:
        target = self._resolve_key(key)
        if target.is_file() or target.is_symlink():
            target.unlink()

    def list_keys(self, prefix: str = "") -> tuple[str, ...]:
        norm_prefix = prefix.replace("\\", "/").lstrip("/")
        keys: list[str] = []
        for path in self._root.rglob("*"):
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(self._root).as_posix()
            if not norm_prefix or rel.startswith(norm_prefix):
                keys.append(rel)
        return tuple(sorted(keys))

