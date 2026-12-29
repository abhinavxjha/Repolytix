from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Mapping, Sequence

from app.chunking.models import CodeChunk
from app.retrieval.models import RetrievalError, RetrievalFilter


_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
_CAMEL_BOUNDARY_RE = re.compile(
    r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])"
)

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)

_DEFAULT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "auth": ("authenticate", "authentication", "authorize", "login", "token", "jwt"),
    "authenticate": ("auth", "login", "verify"),
    "authentication": ("auth", "login", "token"),
    "cfg": ("config", "configuration", "settings"),
    "config": ("configuration", "settings", "env", "options"),
    "configuration": ("config", "settings"),
    "conn": ("connect", "connection"),
    "db": ("database", "sql", "sqlite", "postgres", "connection"),
    "database": ("db", "sql", "connection", "storage"),
    "dep": ("dependency", "import"),
    "dependency": ("dep", "import", "resolve"),
    "err": ("error", "exception", "fail"),
    "error": ("exception", "err", "issue", "fail"),
    "exception": ("error", "raise"),
    "fn": ("func", "function", "method"),
    "func": ("function", "method"),
    "function": ("func", "method"),
    "init": ("initialize", "setup", "constructor"),
    "msg": ("message", "payload"),
    "parse": ("parser", "syntax", "ast", "tree"),
    "repo": ("repository", "git", "clone"),
    "repository": ("repo", "git"),
    "req": ("request", "http"),
    "request": ("req", "http"),
    "resp": ("response", "http"),
    "response": ("resp", "http"),
    "search": ("query", "retrieve", "retrieval", "find"),
    "settings": ("config", "configuration"),
    "svc": ("service",),
    "util": ("utility", "helper", "utils"),
    "utils": ("utility", "helper"),
    "validate": ("verify", "check", "sanitize"),
    "verify": ("validate", "check"),
}


def tokenize_code(text: str, remove_stopwords: bool = True) -> list[str]:
    """
    Code-aware tokenizer preserving exact lowercased identifiers while also
    splitting `snake_case`, `camelCase`, `PascalCase`, and acronyms like
    `HTTPServer` -> `["httpserver", "http", "server"]`.
    """
    if not text:
        return []

    tokens: list[str] = []
    for raw_ident in _IDENT_RE.findall(text):
        lowered = raw_ident.lower()
        if not remove_stopwords or lowered not in _STOP_WORDS:
            tokens.append(lowered)

        subparts: list[str] = []
        for piece in raw_ident.split("_"):
            if not piece:
                continue
            for camel_part in _CAMEL_BOUNDARY_RE.split(piece):
                sub = camel_part.lower()
                if sub and (not remove_stopwords or sub not in _STOP_WORDS):
                    subparts.append(sub)

        if len(subparts) > 1 or (len(subparts) == 1 and subparts[0] != lowered):
            tokens.extend(subparts)

    return tokens


class QueryExpander:
    """
    Deterministic code-domain query expander.

    Maps concise developer shorthand and common synonyms to related code terms
    without requiring an LLM or network call.
    """

    def __init__(
        self,
        synonyms: Mapping[str, Sequence[str]] | None = None,
        max_expansions_per_term: int = 3,
    ) -> None:
        if max_expansions_per_term < 0:
            raise ValueError("max_expansions_per_term cannot be negative.")
        merged: dict[str, tuple[str, ...]] = dict(_DEFAULT_SYNONYMS)
        if synonyms:
            for key, values in synonyms.items():
                norm_key = key.strip().lower()
                if norm_key:
                    merged[norm_key] = tuple(v.strip().lower() for v in values if v.strip())
        self._synonyms = merged
        self._max_expansions_per_term = max_expansions_per_term

    def expand(self, query_tokens: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """
        Return `(unique_original_terms, expanded_only_terms)` deterministically.
        """
        originals: list[str] = []
        seen: set[str] = set()
        for tok in query_tokens:
            norm = tok.lower()
            if norm and norm not in seen:
                seen.add(norm)
                originals.append(norm)

        expanded: list[str] = []
        if self._max_expansions_per_term > 0:
            for term in originals:
                candidates = self._synonyms.get(term, ())
                added = 0
                for cand in candidates:
                    if cand not in seen:
                        seen.add(cand)
                        expanded.append(cand)
                        added += 1
                        if added >= self._max_expansions_per_term:
                            break

        return tuple(originals), tuple(expanded)


@dataclass(slots=True)
class _BM25Document:
    chunk: CodeChunk
    term_weights: dict[str, float]
    doc_length: float


class _RepoBM25State:
    def __init__(self) -> None:
        self.docs: dict[str, _BM25Document] = {}
        self.doc_freq: dict[str, int] = defaultdict(int)
        self.total_length: float = 0.0

    @property
    def avg_doc_length(self) -> float:
        if not self.docs:
            return 0.0
        return self.total_length / len(self.docs)

    def add_or_replace(self, doc: _BM25Document) -> None:
        chunk_id = doc.chunk.chunk_id
        if chunk_id in self.docs:
            self.remove(chunk_id)

        self.docs[chunk_id] = doc
        self.total_length += doc.doc_length
        for term in doc.term_weights:
            self.doc_freq[term] += 1

    def remove(self, chunk_id: str) -> None:
        existing = self.docs.pop(chunk_id, None)
        if existing is None:
            return
        self.total_length -= existing.doc_length
        for term in existing.term_weights:
            next_df = self.doc_freq[term] - 1
            if next_df <= 0:
                del self.doc_freq[term]
            else:
                self.doc_freq[term] = next_df


def chunk_matches_filter(
    chunk: CodeChunk,
    retrieval_filter: RetrievalFilter | None,
) -> bool:
    """Evaluate a `RetrievalFilter` predicate against an in-memory `CodeChunk`."""
    if retrieval_filter is None:
        return True

    if retrieval_filter.file_path is not None:
        if chunk.file_path != retrieval_filter.file_path.replace("\\", "/"):
            return False
    if retrieval_filter.file_path_prefix is not None:
        prefix = retrieval_filter.file_path_prefix.replace("\\", "/")
        if not chunk.file_path.startswith(prefix):
            return False
    if retrieval_filter.module_name is not None:
        if chunk.module_name != retrieval_filter.module_name:
            return False
    if retrieval_filter.language is not None:
        if chunk.language.casefold() != retrieval_filter.language.casefold():
            return False
    if retrieval_filter.kinds:
        if chunk.kind.value not in retrieval_filter.kinds:
            return False
    if retrieval_filter.symbol_name is not None:
        if chunk.symbol_name != retrieval_filter.symbol_name:
            return False
    if retrieval_filter.qualified_name is not None:
        if chunk.qualified_name != retrieval_filter.qualified_name:
            return False
    if retrieval_filter.exclude_partial and chunk.is_partial:
        return False
    if retrieval_filter.exclude_duplicates and chunk.duplicate_of is not None:
        return False

    return True


class BM25KeywordIndex:
    """
    Repository-isolated Okapi BM25 keyword search index tailored for source code.

    Applies field weights so matches in symbol names, qualified names, module
    paths, signatures, and docstrings naturally rank above incidental body mentions.
    """

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        symbol_weight: float = 3.0,
        path_weight: float = 2.0,
        signature_weight: float = 1.5,
        content_weight: float = 1.0,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive.")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0.0 and 1.0.")
        self._k1 = k1
        self._b = b
        self._symbol_weight = symbol_weight
        self._path_weight = path_weight
        self._signature_weight = signature_weight
        self._content_weight = content_weight
        self._repos: dict[str, _RepoBM25State] = {}

    def index_chunks(
        self,
        repository_id: str,
        chunks: Sequence[CodeChunk],
    ) -> None:
        """Add or update code chunks inside a single repository's BM25 index."""
        if not isinstance(repository_id, str) or not repository_id.strip():
            raise RetrievalError("repository_id must be a non-empty string.")
        if not chunks:
            return

        state = self._repos.setdefault(repository_id, _RepoBM25State())
        # Share common identifiers and weights within this batch only.
        terms = {}
        values = {}
        for chunk in chunks:
            doc = self._build_document(chunk)
            doc.term_weights = {terms.setdefault(t, t): values.setdefault(w, w)
                                for t, w in doc.term_weights.items()}
            state.add_or_replace(doc)

    def remove_ids(
        self,
        repository_id: str,
        chunk_ids: Sequence[str],
    ) -> None:
        state = self._repos.get(repository_id)
        if state is None or not chunk_ids:
            return
        for chunk_id in chunk_ids:
            state.remove(chunk_id)

    def delete_repository(self, repository_id: str) -> None:
        self._repos.pop(repository_id, None)

    def count(self, repository_id: str) -> int:
        state = self._repos.get(repository_id)
        return len(state.docs) if state is not None else 0

    def get_chunk(self, repository_id: str, chunk_id: str) -> CodeChunk | None:
        state = self._repos.get(repository_id)
        if state is None:
            return None
        doc = state.docs.get(chunk_id)
        return doc.chunk if doc is not None else None

    def get_all_chunks(self, repository_id: str) -> tuple[CodeChunk, ...]:
        state = self._repos.get(repository_id)
        if state is None:
            return ()
        return tuple(
            state.docs[cid].chunk for cid in sorted(state.docs)
        )

    def search(
        self,
        repository_id: str,
        query: str,
        top_k: int = 10,
        retrieval_filter: RetrievalFilter | None = None,
        expander: QueryExpander | None = None,
        expansion_weight: float = 0.4,
    ) -> tuple[tuple[tuple[CodeChunk, float], ...], tuple[str, ...]]:
        """
        Execute BM25 search inside `repository_id`.

        Returns `(ranked_matches, expanded_only_terms)` where `ranked_matches`
        is sorted deterministically by `(-score, chunk_id)`.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        if not isinstance(query, str) or not query.strip():
            raise RetrievalError("Query must be a non-empty string.")

        state = self._repos.get(repository_id)
        if state is None or not state.docs:
            return (), ()

        raw_tokens = tokenize_code(query)
        if not raw_tokens:
            return (), ()

        if expander is not None:
            original_terms, expanded_terms = expander.expand(raw_tokens)
        else:
            original_terms = tuple(dict.fromkeys(raw_tokens))
            expanded_terms = ()

        weighted_query_terms: list[tuple[str, float]] = [
            (term, 1.0) for term in original_terms
        ]
        weighted_query_terms.extend(
            (term, expansion_weight) for term in expanded_terms
        )

        num_docs = len(state.docs)
        avgdl = state.avg_doc_length or 1.0
        idf_cache: dict[str, float] = {}
        for term, _ in weighted_query_terms:
            if term not in idf_cache:
                df = state.doc_freq.get(term, 0)
                if df == 0:
                    idf_cache[term] = 0.0
                else:
                    # Smoothed BM25+ style IDF guarantees non-negative weights.
                    idf_cache[term] = math.log(
                        ((num_docs - df + 0.5) / (df + 0.5)) + 1.0
                    )

        scored: list[tuple[CodeChunk, float]] = []
        for doc in state.docs.values():
            if not chunk_matches_filter(doc.chunk, retrieval_filter):
                continue

            score = 0.0
            norm_factor = self._k1 * (
                1.0 - self._b + self._b * (doc.doc_length / avgdl)
            )
            for term, q_weight in weighted_query_terms:
                tf = doc.term_weights.get(term)
                if not tf:
                    continue
                idf = idf_cache[term]
                numerator = tf * (self._k1 + 1.0)
                denominator = tf + norm_factor
                score += q_weight * idf * (numerator / denominator)

            if score > 0.0:
                scored.append((doc.chunk, score))

        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return tuple(scored[:top_k]), expanded_terms

    def _build_document(self, chunk: CodeChunk) -> _BM25Document:
        weights: dict[str, float] = defaultdict(float)

        def add_field(text: str | None, field_weight: float) -> None:
            if not text:
                return
            for token, count in Counter(tokenize_code(text)).items():
                weights[token] += count * field_weight

        add_field(chunk.symbol_name, self._symbol_weight)
        add_field(chunk.qualified_name, self._symbol_weight)
        add_field(chunk.file_path, self._path_weight)
        add_field(chunk.module_name, self._path_weight)
        add_field(chunk.signature, self._signature_weight)
        add_field(chunk.docstring, self._signature_weight)
        add_field(chunk.content, self._content_weight)

        doc_length = sum(weights.values())
        return _BM25Document(
            chunk=chunk,
            term_weights=dict(weights),
            doc_length=doc_length,
        )

