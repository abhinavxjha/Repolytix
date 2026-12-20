from __future__ import annotations

import math
from typing import Sequence

from app.rag.models import ContextSelectionResult, ContextSnippet
from app.retrieval.models import RetrievalHit


class TokenEstimator:
    """
    Deterministic heuristic token estimator calibrated for source code.

    Uses ~3.5 characters per token (conservative relative to English prose so
    code punctuation and short identifiers rarely exceed provider budgets).
    """

    def __init__(self, chars_per_token: float = 3.5) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive.")
        self._chars_per_token = chars_per_token

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / self._chars_per_token))

    def truncate_to_lines(self, text: str, max_tokens: int) -> tuple[str, bool]:
        """Truncate `text` along line boundaries to fit within `max_tokens`."""
        if max_tokens <= 0:
            return "", bool(text)
        if self.count(text) <= max_tokens:
            return text, False

        max_chars = max(1, int(max_tokens * self._chars_per_token))
        lines = text.splitlines()
        kept: list[str] = []
        used_chars = 0

        for line in lines:
            cost = len(line) + (1 if kept else 0)
            if used_chars + cost > max_chars:
                break
            kept.append(line)
            used_chars += cost

        if not kept:
            return text[:max_chars].rstrip(), True

        return "\n".join(kept), True


class ContextBuilder:
    """
    Select and budget retrieval hits into `ContextSnippet` objects for prompting.

    Prioritizes primary ranked hits before expanded related-symbol/dependency
    context so the most relevant code always claims budget first.
    """

    def __init__(self, estimator: TokenEstimator | None = None) -> None:
        self._estimator = estimator or TokenEstimator()

    def build(
        self,
        primary_hits: Sequence[RetrievalHit],
        context_hits: Sequence[RetrievalHit] = (),
        *,
        max_context_tokens: int = 3000,
        max_snippet_tokens: int = 900,
    ) -> ContextSelectionResult:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive.")
        if max_snippet_tokens <= 0:
            raise ValueError("max_snippet_tokens must be positive.")

        ordered_hits = [*primary_hits, *context_hits]
        snippets: list[ContextSnippet] = []
        seen_ids: set[str] = set()
        seen_hashes: set[str] = set()

        total_tokens = 0
        dropped = 0
        truncated_count = 0

        for hit in ordered_hits:
            if hit.chunk_id in seen_ids:
                continue
            if hit.content_hash and hit.content_hash in seen_hashes:
                continue

            remaining_budget = max_context_tokens - total_tokens
            if remaining_budget <= 0:
                dropped += 1
                continue

            header_overhead = self._estimate_header_tokens(hit)
            content_budget = min(max_snippet_tokens, remaining_budget - header_overhead)

            if content_budget <= 0:
                dropped += 1
                continue

            content_text, was_truncated = self._estimator.truncate_to_lines(
                hit.content,
                content_budget,
            )
            if not content_text.strip():
                dropped += 1
                continue

            snippet_tokens = header_overhead + self._estimator.count(content_text)
            if total_tokens + snippet_tokens > max_context_tokens:
                dropped += 1
                continue

            seen_ids.add(hit.chunk_id)
            if hit.content_hash:
                seen_hashes.add(hit.content_hash)

            if was_truncated:
                truncated_count += 1

            snippets.append(
                ContextSnippet(
                    source_index=len(snippets) + 1,
                    chunk_id=hit.chunk_id,
                    file_path=hit.file_path,
                    module_name=hit.module_name,
                    kind=hit.kind,
                    qualified_name=hit.qualified_name,
                    start_line=hit.start_line,
                    end_line=hit.end_line,
                    content=content_text,
                    retrieval_source=hit.retrieval_source,
                    relation_reason=hit.relation_reason,
                    estimated_tokens=snippet_tokens,
                    truncated=was_truncated,
                )
            )
            total_tokens += snippet_tokens

        return ContextSelectionResult(
            snippets=tuple(snippets),
            total_tokens=total_tokens,
            budget_tokens=max_context_tokens,
            dropped_hits=dropped,
            truncated_snippets=truncated_count,
        )

    def _estimate_header_tokens(self, hit: RetrievalHit) -> int:
        header = (
            f'<source id="99" path="{hit.file_path}" '
            f'lines="{hit.start_line}-{hit.end_line}" '
            f'module="{hit.module_name or ""}" symbol="{hit.qualified_name or ""}" '
            f'origin="{hit.retrieval_source}">\n</source>\n'
        )
        return self._estimator.count(header)

