import configparser
import os
import re
import shutil
import subprocess
import tempfile

from pathlib import Path
from urllib.parse import urlsplit


class RepositoryError(Exception):
    """Raised when repository operations fail."""


class RepositoryManager:
    def __init__(
        self,
        storage_path: str = "data/repositories",
        clone_timeout: int = 300,
    ):
        if clone_timeout <= 0:
            raise ValueError("Clone timeout must be positive.")

        self.storage_path = Path(storage_path).expanduser().resolve()
        self.clone_timeout = clone_timeout

        self.storage_path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_url(url: str) -> str:
        """Validate and normalize a public GitHub repository URL."""

        if not isinstance(url, str):
            raise RepositoryError("Repository URL must be a string.")

        url = url.strip()

        if not url:
            raise RepositoryError("Repository URL cannot be empty.")

        try:
            parsed = urlsplit(url)
            hostname = parsed.hostname
            port = parsed.port
        except ValueError as exc:
            raise RepositoryError("Malformed repository URL.") from exc

        if (
            parsed.scheme != "https"
            or hostname != "github.com"
            or parsed.username is not None
            or parsed.password is not None
            or port is not None
            or parsed.query
            or parsed.fragment
        ):
            raise RepositoryError(
                "Only standard HTTPS GitHub repository URLs are supported."
            )

        if "%" in parsed.path or "\\" in parsed.path:
            raise RepositoryError("Invalid repository path.")

        parts = parsed.path.strip("/").split("/")

        if len(parts) != 2:
            raise RepositoryError(
                "Expected URL format: "
                "https://github.com/owner/repository"
            )

        owner, repository = parts

        if repository.endswith(".git"):
            repository = repository[:-4]

        name_pattern = r"[A-Za-z0-9_.-]+"

        if (
            not re.fullmatch(name_pattern, owner)
            or not re.fullmatch(name_pattern, repository)
            or owner in {".", ".."}
            or repository in {".", ".."}
        ):
            raise RepositoryError("Invalid GitHub owner or repository name.")

        return f"https://github.com/{owner}/{repository}.git"

    def stored_snapshot(self, url: str) -> Path | None:
        """Only reopen a matching Git checkout inside the managed storage tree."""
        normalized = self.validate_url(url)
        relative = normalized.removeprefix("https://github.com/").removesuffix(".git")
        destination = self.storage_path / relative
        config = destination / ".git" / "config"
        if not config.is_file() or not (destination / ".git" / "HEAD").is_file():
            return None
        parser = configparser.RawConfigParser(strict=False)
        try:
            if destination.resolve() != destination or config.resolve() != config:
                return None
            parser.read(config, encoding="utf-8")
            origin = parser.get('remote "origin"', "url", fallback="")
            return destination if origin == normalized else None
        except (OSError, UnicodeError, configparser.Error, RuntimeError):
            return None

    def clone(self, url: str) -> Path:
        """Clone a public GitHub repository safely into local storage."""

        normalized_url = self.validate_url(url)

        repository_path = normalized_url.removeprefix(
            "https://github.com/"
        ).removesuffix(".git")

        owner, repository = repository_path.split("/")

        destination = self.storage_path / owner / repository

        if destination.exists():
            raise RepositoryError(
                f"Repository already exists: {destination}"
            )

        parent_created = not destination.parent.exists()
        destination.parent.mkdir(parents=True, exist_ok=True)

        staging_path = Path(
            tempfile.mkdtemp(
                prefix=".repolytix-",
                dir=self.storage_path,
            )
        )

        temporary_repository = staging_path / "repository"
        clone_succeeded = False

        try:
            command = [
                "git",
                "-c", "protocol.allow=never",
                "-c", "protocol.https.allow=always",
                "clone",
                "--depth", "1",
                "--single-branch",
                "--no-tags",
                "--no-recurse-submodules",
                "--",
                normalized_url,
                str(temporary_repository),
            ]

            environment = os.environ.copy()
            environment["GIT_TERMINAL_PROMPT"] = "0"

            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=self.clone_timeout,
                check=False,
                env=environment,
            )

            if result.returncode != 0:
                error = result.stderr.strip() or "Git clone failed."
                raise RepositoryError(error)

            if not temporary_repository.is_dir():
                raise RepositoryError(
                    "Git reported success but the repository "
                    "directory was not created."
                )

            try:
                os.rename(temporary_repository, destination)
            except FileExistsError as exc:
                raise RepositoryError(
                    f"Repository already exists: {destination}"
                ) from exc

            clone_succeeded = True
            return destination

        except subprocess.TimeoutExpired as exc:
            raise RepositoryError(
                f"Repository cloning timed out after "
                f"{self.clone_timeout} seconds."
            ) from exc

        except FileNotFoundError as exc:
            raise RepositoryError(
                "Git executable was not found. "
                "Ensure Git is installed and available in PATH."
            ) from exc

        except OSError as exc:
            raise RepositoryError(
                f"Repository operation failed: {exc}"
            ) from exc

        finally:
            shutil.rmtree(staging_path, ignore_errors=True)
            if parent_created and not clone_succeeded:
                try:
                    destination.parent.rmdir()
                except OSError:
                    pass
