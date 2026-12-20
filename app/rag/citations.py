from __future__ import annotations

import builtins
import keyword
import re
from typing import Sequence

from app.rag.models import Citation, ContextSnippet, GroundingReport


_CITATION_RE = re.compile(
    r"\[([A-Za-z0-9_./\\-]+\.(?:py|pyi|pyw|js|jsx|ts|tsx|java|go|rs|c|cpp|h|cs|rb|php|sql|toml|yaml|yml|json|md))"
    r"(?::L?(\d+)(?:\s*-\s*L?(\d+))?)?\]"
)

_FILE_MENTION_RE = re.compile(
    r"\b([A-Za-z0-9_./\\-]+\.(?:py|pyi|pyw|js|jsx|ts|tsx|java|go|rs|c|cpp|h|cs|rb|php))\b"
)

_BACKTICK_IDENT_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]{2,})(?:\(\))?`")

_PYTHON_BUILTINS = frozenset(dir(builtins))
_COMMON_SAFE_WORDS = frozenset(
    {
        "True",
        "False",
        "None",
        "self",
        "cls",
        "args",
        "kwargs",
        "init",
        "main",
        "python",
        "Python",
    }
)


def _normalize_path(path: str) -> str:
    return path.replace("\\", "/").lstrip("./")


def extract_citations(answer: str) -> tuple[Citation, ...]:
    """Parse inline file/line citations like `[app/auth.py:10-25]` from text."""
    if not answer:
        return ()

    citations: list[Citation] = []
    seen: set[tuple[str, int | None, int | None]] = set()

    for match in _CITATION_RE.finditer(answer):
        raw = match.group(0)
        file_path = _normalize_path(match.group(1))
        start_line = int(match.group(2)) if match.group(2) else None
        end_line = int(match.group(3)) if match.group(3) else start_line
        key = (file_path, start_line, end_line)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                raw_text=raw,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
            )
        )

    return tuple(citations)


class CitationValidator:
    """
    Validate inline citations against retrieved `ContextSnippet` records and
    flag potential hallucinations (fabricated files or ungrounded identifiers).
    """

    def validate(
        self,
        answer: str,
        snippets: Sequence[ContextSnippet],
        *,
        question: str = "",
        require_citations: bool = True,
        min_grounding_score: float = 0.6,
    ) -> GroundingReport:
        extracted = extract_citations(answer)
        warnings: list[str] = []

        snippets_by_path: dict[str, list[ContextSnippet]] = {}
        context_corpus_parts: list[str] = [question]

        for snippet in snippets:
            norm_path = _normalize_path(snippet.file_path)
            snippets_by_path.setdefault(norm_path, []).append(snippet)
            context_corpus_parts.append(snippet.file_path)
            if snippet.module_name:
                context_corpus_parts.append(snippet.module_name)
            if snippet.qualified_name:
                context_corpus_parts.append(snippet.qualified_name)
            context_corpus_parts.append(snippet.content)

        context_corpus = "\n".join(context_corpus_parts)

        validated: list[Citation] = []
        valid_count = 0
        invalid_count = 0

        for citation in extracted:
            matched_snippets = self._match_snippets(citation.file_path, snippets_by_path)
            if not matched_snippets:
                invalid_count += 1
                validated.append(
                    Citation(
                        raw_text=citation.raw_text,
                        file_path=citation.file_path,
                        start_line=citation.start_line,
                        end_line=citation.end_line,
                        is_valid=False,
                        reason=f"Cited file '{citation.file_path}' is not in retrieved context.",
                    )
                )
                continue

            if citation.start_line is None:
                valid_count += 1
                validated.append(
                    Citation(
                        raw_text=citation.raw_text,
                        file_path=citation.file_path,
                        start_line=None,
                        end_line=None,
                        is_valid=True,
                        reason="File matched retrieved context.",
                        matched_chunk_id=matched_snippets[0].chunk_id,
                    )
                )
                continue

            end_line = citation.end_line if citation.end_line is not None else citation.start_line
            if citation.start_line <= 0 or end_line < citation.start_line:
                invalid_count += 1
                validated.append(
                    Citation(
                        raw_text=citation.raw_text,
                        file_path=citation.file_path,
                        start_line=citation.start_line,
                        end_line=end_line,
                        is_valid=False,
                        reason="Invalid cited line range.",
                    )
                )
                continue

            matching_span = next(
                (
                    s
                    for s in matched_snippets
                    if citation.start_line >= s.start_line and end_line <= s.end_line
                ),
                None,
            )
            if matching_span is not None:
                valid_count += 1
                validated.append(
                    Citation(
                        raw_text=citation.raw_text,
                        file_path=citation.file_path,
                        start_line=citation.start_line,
                        end_line=end_line,
                        is_valid=True,
                        reason="File and line range verified against context.",
                        matched_chunk_id=matching_span.chunk_id,
                    )
                )
            else:
                invalid_count += 1
                available = ", ".join(
                    f"{s.start_line}-{s.end_line}" for s in matched_snippets
                )
                validated.append(
                    Citation(
                        raw_text=citation.raw_text,
                        file_path=citation.file_path,
                        start_line=citation.start_line,
                        end_line=end_line,
                        is_valid=False,
                        reason=(
                            f"Cited lines {citation.start_line}-{end_line} fall outside "
                            f"retrieved ranges ({available})."
                        ),
                    )
                )

        # Check for unverified file mentions outside retrieved context.
        known_paths = set(snippets_by_path.keys())
        unverified_files: list[str] = []
        seen_unverified_files: set[str] = set()
        for match in _FILE_MENTION_RE.finditer(answer):
            mentioned = _normalize_path(match.group(1))
            if mentioned in seen_unverified_files:
                continue
            if self._match_snippets(mentioned, snippets_by_path):
                continue
            seen_unverified_files.add(mentioned)
            unverified_files.append(mentioned)

        # Check backticked identifiers against retrieved context + safe stdlib words.
        unverified_idents: list[str] = []
        seen_idents: set[str] = set()
        for match in _BACKTICK_IDENT_RE.finditer(answer):
            ident = match.group(1)
            if ident in seen_idents:
                continue
            if (
                keyword.iskeyword(ident)
                or ident in _PYTHON_BUILTINS
                or ident in _COMMON_SAFE_WORDS
            ):
                continue
            if re.search(rf"\b{re.escape(ident)}\b", context_corpus):
                continue
            seen_idents.add(ident)
            unverified_idents.append(ident)

        # Compute deterministic grounding score.
        score = 1.0
        if snippets and require_citations and not extracted:
            warnings.append("Answer includes no inline file/line citations.")
            score -= 0.45
        elif extracted:
            citation_ratio = valid_count / len(extracted)
            score *= 0.4 + 0.6 * citation_ratio

        if invalid_count:
            warnings.append(
                f"{invalid_count} citation(s) could not be verified against context."
            )
            score -= min(0.4, 0.15 * invalid_count)

        if unverified_files:
            warnings.append(
                f"Answer references file(s) absent from context: "
                f"{', '.join(sorted(unverified_files))}."
            )
            score -= min(0.35, 0.2 * len(unverified_files))

        if unverified_idents:
            warnings.append(
                f"Answer references identifier(s) not found in context: "
                f"{', '.join(sorted(unverified_idents))}."
            )
            score -= min(0.3, 0.08 * len(unverified_idents))

        if not snippets and known_paths == set():
            score = 1.0 if not extracted and not unverified_files else max(0.0, score)

        clamped_score = max(0.0, min(1.0, round(score, 4)))
        is_grounded = (
            clamped_score >= min_grounding_score
            and invalid_count == 0
            and not unverified_files
        )

        return GroundingReport(
            citations=tuple(validated),
            valid_citations=valid_count,
            invalid_citations=invalid_count,
            unverified_file_references=tuple(sorted(unverified_files)),
            unverified_identifiers=tuple(sorted(unverified_idents)),
            grounding_score=clamped_score,
            is_grounded=is_grounded,
            warnings=tuple(warnings),
        )

    @staticmethod
    def _match_snippets(
        cited_path: str,
        snippets_by_path: dict[str, list[ContextSnippet]],
    ) -> list[ContextSnippet]:
        if cited_path in snippets_by_path:
            return snippets_by_path[cited_path]

        # Allow unique basename/suffix match (e.g., `[auth.py:10-20]` for `app/auth.py`).
        suffix = f"/{cited_path}"
        matches = [
            key
            for key in snippets_by_path
            if key.endswith(suffix)
        ]
        if len(matches) == 1:
            return snippets_by_path[matches[0]]
        return []

