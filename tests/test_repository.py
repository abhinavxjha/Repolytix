
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch, Mock

from app.ingestion.repository import (
    RepositoryManager,
    RepositoryError,
)


class TestRepositoryManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage = Path(self.temp_dir.name) / "repositories"
        self.manager = RepositoryManager(str(self.storage))

    def tearDown(self):
        self.temp_dir.cleanup()

    # URL validation tests

    def test_valid_github_url(self):
        result = self.manager.validate_url(
            "https://github.com/psf/requests"
        )

        self.assertEqual(
            result,
            "https://github.com/psf/requests.git"
        )

    def test_valid_github_url_with_git_extension(self):
        result = self.manager.validate_url(
            "https://github.com/psf/requests.git"
        )

        self.assertEqual(
            result,
            "https://github.com/psf/requests.git"
        )

    def test_invalid_github_url(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(
                "https://example.com/project"
            )

    def test_invalid_repository_path(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(
                "https://github.com/psf"
            )

    def test_non_string_url(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(None)

    def test_rejects_github_url_with_query(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(
                "https://github.com/psf/requests?download=true"
            )

    def test_rejects_github_url_with_credentials(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(
                "https://user:password@github.com/psf/requests"
            )

    def test_rejects_non_https_url(self):
        with self.assertRaises(RepositoryError):
            self.manager.validate_url(
                "http://github.com/psf/requests"
            )

    # Cloning tests

    @patch("app.ingestion.repository.subprocess.run")
    def test_successful_clone(self, mock_run):

        def simulate_clone(command, **kwargs):
            Path(command[-1]).mkdir(parents=True)

            mock_result = Mock()
            mock_result.returncode = 0
            mock_result.stderr = ""

            return mock_result

        mock_run.side_effect = simulate_clone

        result = self.manager.clone(
            "https://github.com/psf/requests"
        )

        expected_path = self.storage / "psf" / "requests"

        self.assertEqual(result, expected_path)
        self.assertTrue(result.is_dir())
        mock_run.assert_called_once()

    def test_reopen_only_matching_snapshots(self):
        url = "https://github.com/psf/requests.git"
        destination = self.storage / "psf" / "requests"
        git = destination / ".git"
        git.mkdir(parents=True)
        self.assertIsNone(self.manager.stored_snapshot(url))
        (git / "HEAD").write_text("ref: refs/heads/main")
        config = git / "config"
        config.write_text('[remote "origin"]\nurl = https://github.com/example/other.git')
        self.assertIsNone(self.manager.stored_snapshot(url))
        config.write_text(f'[remote "origin"]\nurl = {url}')
        self.assertEqual(self.manager.stored_snapshot(url), destination)

    @patch("app.ingestion.repository.subprocess.run")
    def test_access_failure_is_safe_and_credentials_are_desktop_only(self, run):
        run.return_value.returncode = 128
        run.return_value.stderr = "Cloning into '/data/secret'... could not read Username: terminal prompts disabled"
        for local in (False, True):
            with self.assertRaises(RepositoryError) as failure:
                self.manager.clone("https://github.com/example/private", local=local)
            message = str(failure.exception)
            self.assertIn("Local folder" if local else "private repositories", message)
            self.assertNotIn("/data", message)
            self.assertNotIn("terminal", message)
            self.assertEqual("credential.helper=" in run.call_args.args[0], not local)
            self.assertEqual(run.call_args.kwargs["env"]["GCM_INTERACTIVE"], "Never")
            self.assertEqual(list(self.storage.iterdir()), [])

    def test_existing_destination(self):
        destination = self.storage / "psf" / "requests"
        destination.mkdir(parents=True)

        with patch(
            "app.ingestion.repository.subprocess.run"
        ) as mock_run:

            with self.assertRaises(RepositoryError):
                self.manager.clone(
                    "https://github.com/psf/requests"
                )

            mock_run.assert_not_called()

    @patch("app.ingestion.repository.subprocess.run")
    def test_git_clone_failure(self, mock_run):
        mock_run.return_value.returncode = 128
        mock_run.return_value.stderr = "Repository not found"

        with self.assertRaises(RepositoryError):
            self.manager.clone(
                "https://github.com/psf/requests"
            )

    @patch(
        "app.ingestion.repository.subprocess.run",
        side_effect=__import__("subprocess").TimeoutExpired(
            cmd="git clone",
            timeout=300
        )
    )
    def test_clone_timeout(self, mock_run):
        with self.assertRaises(RepositoryError):
            self.manager.clone(
                "https://github.com/psf/requests"
            )

    @patch(
        "app.ingestion.repository.subprocess.run",
        side_effect=FileNotFoundError
    )
    def test_git_not_installed(self, mock_run):
        with self.assertRaises(RepositoryError):
            self.manager.clone(
                "https://github.com/psf/requests"
            )

    @patch("app.ingestion.repository.subprocess.run")
    def test_failed_clone_cleans_staging_directory(self, mock_run):
        mock_run.return_value.returncode = 128
        mock_run.return_value.stderr = "Repository not found"

        with self.assertRaises(RepositoryError):
            self.manager.clone(
                "https://github.com/psf/requests"
            )

        staging_directories = list(
            self.storage.glob(".repolytix-*")
        )

        self.assertEqual(staging_directories, [])

    @patch("app.ingestion.repository.subprocess.run")
    def test_failed_clone_removes_newly_created_empty_owner_dir(self, mock_run):
        mock_run.return_value.returncode = 128
        mock_run.return_value.stderr = "Repository not found"

        with self.assertRaises(RepositoryError):
            self.manager.clone("https://github.com/new-owner/missing-repo")

        self.assertFalse((self.storage / "new-owner").exists())

    @patch("app.ingestion.repository.subprocess.run")
    def test_failed_clone_preserves_preexisting_owner_dir(self, mock_run):
        existing_owner = self.storage / "existing-owner"
        existing_owner.mkdir(parents=True)
        mock_run.return_value.returncode = 128
        mock_run.return_value.stderr = "Repository not found"

        with self.assertRaises(RepositoryError):
            self.manager.clone("https://github.com/existing-owner/missing-repo")

        self.assertTrue(existing_owner.is_dir())


if __name__ == "__main__":
    unittest.main()
