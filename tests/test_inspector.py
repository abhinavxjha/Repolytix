
import tempfile
import unittest

from pathlib import Path

from app.ingestion.inspector import (
    RepositoryInspector,
    RepositoryInspectionError,
)


class TestRepositoryInspector(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name) / "repository"
        self.root.mkdir()

        self.inspector = RepositoryInspector()

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_file(self, relative_path, content="sample"):
        file_path = self.root / relative_path
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content, encoding="utf-8")
        return file_path

    def test_inspects_repository_files(self):
        self.create_file("main.py", "print('hello')")
        self.create_file("app.js", "console.log('hello')")
        self.create_file("README.md", "# Project")

        report = self.inspector.inspect(self.root)

        self.assertEqual(report.total_files, 3)
        self.assertEqual(report.total_directories, 0)
        self.assertEqual(report.languages["Python"], 1)
        self.assertEqual(report.languages["JavaScript"], 1)
        self.assertEqual(report.extensions[".md"], 1)

    def test_counts_nested_directories(self):
        self.create_file("src/main.py")
        self.create_file("src/utils/helper.py")
        self.create_file("tests/test_main.py")

        report = self.inspector.inspect(self.root)

        self.assertEqual(report.total_files, 3)
        self.assertEqual(report.total_directories, 3)

    def test_excludes_default_directories(self):
        self.create_file("main.py")
        self.create_file(".git/config")
        self.create_file(".venv/metadata.txt")
        self.create_file("node_modules/package/index.js")
        self.create_file("build/output.js")

        report = self.inspector.inspect(self.root)

        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.excluded_directories, 4)
        self.assertEqual(len(report.source_files), 1)

    def test_custom_excluded_directories(self):
        self.create_file("main.py")
        self.create_file("generated/output.py")

        inspector = RepositoryInspector(
            excluded_directories={"generated"}
        )

        report = inspector.inspect(self.root)

        self.assertEqual(report.total_files, 1)
        self.assertEqual(report.excluded_directories, 1)

    def test_identifies_source_files(self):
        self.create_file("main.py")
        self.create_file("src/app.ts")
        self.create_file("index.html")
        self.create_file("README.md")

        report = self.inspector.inspect(self.root)

        source_paths = {
            source.path for source in report.source_files
        }

        self.assertEqual(
            source_paths,
            {"main.py", "src/app.ts", "index.html"},
        )

    def test_source_files_are_sorted(self):
        self.create_file("zebra.py")
        self.create_file("alpha.py")
        self.create_file("middle.py")

        report = self.inspector.inspect(self.root)

        paths = [source.path for source in report.source_files]

        self.assertEqual(
            paths,
            ["alpha.py", "middle.py", "zebra.py"],
        )

    def test_counts_files_without_extensions(self):
        self.create_file("Dockerfile")
        self.create_file("main.py")

        report = self.inspector.inspect(self.root)

        self.assertEqual(report.extensions["[no extension]"], 1)
        self.assertEqual(report.extensions[".py"], 1)

    def test_skips_large_source_files(self):
        self.create_file("small.py", "print('hi')")
        self.create_file("large.py", "x" * 100)

        inspector = RepositoryInspector(
            max_source_file_size_bytes=50
        )

        report = inspector.inspect(self.root)

        self.assertEqual(len(report.source_files), 1)
        self.assertEqual(report.skipped_large_source_files, 1)
        self.assertEqual(report.total_files, 2)

    def test_calculates_total_size(self):
        self.create_file("first.py", "12345")
        self.create_file("second.txt", "1234567")

        report = self.inspector.inspect(self.root)

        self.assertEqual(report.total_size_bytes, 12)

    def test_enforces_file_limit(self):
        self.create_file("first.py")
        self.create_file("second.py")
        self.create_file("third.py")

        inspector = RepositoryInspector(max_files=2)

        with self.assertRaises(RepositoryInspectionError):
            inspector.inspect(self.root)

    def test_enforces_total_size_limit(self):
        self.create_file("main.py", "x" * 100)

        inspector = RepositoryInspector(
            max_total_size_bytes=50
        )

        with self.assertRaises(RepositoryInspectionError):
            inspector.inspect(self.root)

    def test_rejects_nonexistent_repository(self):
        missing_path = self.root / "does-not-exist"

        with self.assertRaises(RepositoryInspectionError):
            self.inspector.inspect(missing_path)

    def test_rejects_file_as_repository_path(self):
        file_path = self.create_file("main.py")

        with self.assertRaises(RepositoryInspectionError):
            self.inspector.inspect(file_path)

    def test_report_can_be_converted_to_dictionary(self):
        self.create_file("main.py")

        report = self.inspector.inspect(self.root)
        result = report.to_dict()

        self.assertIsInstance(result, dict)
        self.assertEqual(result["total_files"], 1)
        self.assertIsInstance(result["source_files"], list)
        self.assertEqual(result["source_files"][0]["language"], "Python")

    def test_invalid_limits_are_rejected(self):
        with self.assertRaises(ValueError):
            RepositoryInspector(max_files=0)

        with self.assertRaises(ValueError):
            RepositoryInspector(max_total_size_bytes=0)

        with self.assertRaises(ValueError):
            RepositoryInspector(max_source_file_size_bytes=0)


if __name__ == "__main__":
    unittest.main()
