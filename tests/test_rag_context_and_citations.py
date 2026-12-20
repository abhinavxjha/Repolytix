from __future__ import annotations

from app.rag import (
    CitationValidator,
    ContextBuilder,
    ContextSnippet,
    TokenEstimator,
    extract_citations,
)
from app.retrieval import RetrievalHit


def make_hit(
    chunk_id: str,
    file_path: str,
    content: str,
    *,
    start_line: int = 1,
    end_line: int = 10,
    retrieval_source: str = "primary",
    content_hash: str = "",
) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk_id,
        score=1.0,
        file_path=file_path,
        module_name=file_path.replace("/", ".").removesuffix(".py"),
        kind="function",
        start_line=start_line,
        end_line=end_line,
        content=content,
        document=content,
        symbol_name="fn",
        qualified_name="fn",
        content_hash=content_hash or f"hash-{chunk_id}",
        retrieval_source=retrieval_source,
    )


def test_token_estimator_and_line_truncation():
    est = TokenEstimator(chars_per_token=4.0)
    assert est.count("") == 0
    assert est.count("abcd") == 1
    assert est.count("abcdefgh") == 2

    text = "\n".join(f"line_{i} = {i}" for i in range(20))
    truncated, was_truncated = est.truncate_to_lines(text, max_tokens=10)
    assert was_truncated is True
    assert truncated.startswith("line_0 = 0")
    assert len(truncated) <= 40

    short, was_short_truncated = est.truncate_to_lines("x = 1", max_tokens=50)
    assert short == "x = 1"
    assert was_short_truncated is False


def test_context_builder_budget_priority_and_deduplication():
    builder = ContextBuilder(TokenEstimator(chars_per_token=4.0))
    primary = [
        make_hit("p1", "app/auth.py", "def verify():\n    return True\n"),
        make_hit("p2", "app/auth_dup.py", "def verify():\n    return True\n", content_hash="hash-p1"),
    ]
    expanded = [
        make_hit("e1", "app/db.py", "def connect():\n" + ("    x = 1\n" * 40), retrieval_source="dependency"),
        make_hit("e2", "app/logs.py", "def log():\n    pass\n", retrieval_source="dependency"),
    ]

    result = builder.build(
        primary_hits=primary,
        context_hits=expanded,
        max_context_tokens=120,
        max_snippet_tokens=70,
    )

    # Primary hit comes first; duplicate hash p2 skipped; e1 truncated; e2 may drop.
    assert result.snippets[0].chunk_id == "p1"
    assert all(s.chunk_id != "p2" for s in result.snippets)
    assert result.total_tokens <= 120
    assert result.truncated_snippets >= 1


def test_extract_and_validate_citations_and_hallucinations():
    raw = (
        "Validation runs in [app/auth.py:10-18] and helper [auth.py:L12]. "
        "Ignore [0] and [note]. "
        "It also claims [fake/ghost.py:1-3] and calls `nonexistent_magic()` "
        "and mentions other/secret.py and `len()`."
    )
    extracted = extract_citations(raw)
    assert [(c.file_path, c.start_line, c.end_line) for c in extracted] == [
        ("app/auth.py", 10, 18),
        ("auth.py", 12, 12),
        ("fake/ghost.py", 1, 3),
    ]

    snippets = [
        ContextSnippet(
            source_index=1,
            chunk_id="c1",
            file_path="app/auth.py",
            module_name="app.auth",
            kind="function",
            qualified_name="verify_jwt",
            start_line=10,
            end_line=20,
            content="def verify_jwt(token):\n    return len(token) > 0\n",
            retrieval_source="primary",
            relation_reason=None,
            estimated_tokens=30,
        )
    ]

    report = CitationValidator().validate(raw, snippets, question="How does auth work?")
    assert report.valid_citations == 2
    assert report.invalid_citations == 1
    assert report.unverified_file_references == ("fake/ghost.py", "other/secret.py")
    assert report.unverified_identifiers == ("nonexistent_magic",)
    assert "len" not in report.unverified_identifiers
    assert report.is_grounded is False
    assert report.grounding_score < 0.6
    assert report.warnings


def test_missing_citations_and_out_of_range_lines_are_flagged():
    snippets = [
        ContextSnippet(
            source_index=1,
            chunk_id="c1",
            file_path="app/mod.py",
            module_name="app.mod",
            kind="function",
            qualified_name="run",
            start_line=5,
            end_line=12,
            content="def run():\n    return 1\n",
            retrieval_source="primary",
            relation_reason=None,
            estimated_tokens=15,
        )
    ]
    validator = CitationValidator()

    no_cite = validator.validate("It returns 1.", snippets, require_citations=True)
    assert no_cite.valid_citations == 0
    assert no_cite.grounding_score < 0.6
    assert no_cite.is_grounded is False

    bad_range = validator.validate("See [app/mod.py:50-60].", snippets)
    assert bad_range.invalid_citations == 1
    assert bad_range.citations[0].is_valid is False
    assert "outside retrieved ranges" in (bad_range.citations[0].reason or "")

    good = validator.validate("`run()` returns `1` [app/mod.py:5-12].", snippets)
    assert good.valid_citations == 1
    assert good.invalid_citations == 0
    assert good.is_grounded is True
    assert good.grounding_score == 1.0

