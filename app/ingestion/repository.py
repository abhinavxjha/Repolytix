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

        if repository.lower().endswith(".git"):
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

    @staticmethod
    def _clone_error(stderr: str, local: bool) -> str:
        # Git diagnostics can contain server paths, URLs and credentials.
        error = stderr.lower()
        if any(key in error for key in ("429", "rate limit", "too many requests")):
            return "GitHub is limiting requests. Wait a few minutes and retry."
        if any(key in error for key in (
            "could not read username", "terminal prompts disabled", "authentication failed",
            "repository not found", "401", "403", "404", "access denied", "user interactivity",
        )):
            if local:
                return ("GitHub could not grant access. Check the URL and your Git sign-in, "
                        "or use Local folder with a checkout on this computer.")
            return ("GitHub could not grant public access. Check the URL. "
                    "For private repositories, use Repolytix on your signed-in computer.")
        if "no space left" in error or "disk full" in error:
            return "Repository storage is full. Free disk space and retry."
        if "certificate" in error:
            return "Git could not verify GitHub's certificate. Check the server network and certificates."
        if any(key in error for key in ("resolve host", "timed out", "connect", "early eof", "rpc failed", "502", "503", "504")):
            return "The server lost its connection to GitHub. Please retry in a moment."
        return "Git could not clone this repository. Check the URL or analyze a local checkout."

    def clone(self, url: str, *, local: bool = False) -> Path:
        """Only the loopback desktop app may use the signed-in user's Git helper."""
        normalized_url = self.validate_url(url)

        repository_path = normalized_url.removeprefix(
            "https://github.com/"
        ).removesuffix(".git")

        owner, repository = repository_path.split("/")

        destination = self.storage_path / owner / repository

        if destination.exists():
            raise RepositoryError(
                "A checkout already exists. Check Repositories or use Local folder."
            )

        parent_created = not destination.parent.exists()
        staging_path = None
        clone_succeeded = False
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.parent.resolve() != destination.parent:
                raise RepositoryError("Invalid repository storage directory.")
            staging_path = Path(tempfile.mkdtemp(prefix=".repolytix-", dir=self.storage_path))
            temporary_repository = staging_path / "repository"
            command = [
                "git",
                "-c", "protocol.allow=never",
                "-c", "protocol.https.allow=always",
                *([] if local else ["-c", "credential.helper="]),
                "-c", "http.version=HTTP/1.1",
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

            environment["GCM_INTERACTIVE"] = "Never"
            environment.pop("GIT_ASKPASS", None)
            environment.pop("SSH_ASKPASS", None)
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                errors="replace",
                text=True,
                timeout=self.clone_timeout,
                check=False,
                env=environment,
            )

            if result.returncode != 0:
                raise RepositoryError(self._clone_error(result.stderr or "", local))

            if not temporary_repository.is_dir():
                raise RepositoryError(
                    "Git reported success but the repository "
                    "directory was not created."
                )

            try:
                os.rename(temporary_repository, destination)
            except FileExistsError as exc:
                raise RepositoryError(
                    "A checkout already exists. Check Repositories or use Local folder."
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
                "Cannot write the repository. Check storage space and permissions."
            ) from exc

        finally:
            if staging_path is not None:
                shutil.rmtree(staging_path, ignore_errors=True)
            if parent_created and not clone_succeeded:
                try:
                    destination.parent.rmdir()
                except OSError:
                    pass
