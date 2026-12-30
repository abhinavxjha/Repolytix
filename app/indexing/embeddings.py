from __future__ import annotations

from collections import Counter
from functools import lru_cache
import hashlib
import importlib
import math
import re
import time
from typing import Any, Protocol, Sequence, runtime_checkable

from app.chunking.models import CodeChunk
from app.indexing.models import (
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingEvaluationReport,
    EmbeddingRecord,
    EmbeddingTarget,
    EvaluationCase,
    EvaluationCaseResult,
)


def normalize_vector(vector: Sequence[float]) -> tuple[float, ...]:
    """Return an L2-normalized tuple of floats (leaves zero vector unchanged)."""
    norm_sq = sum(float(v) * float(v) for v in vector)
    if norm_sq == 0.0:
        return tuple(float(v) for v in vector)
    norm = math.sqrt(norm_sq)
    return tuple(float(v) / norm for v in vector)


def cosine_similarity(
    left: Sequence[float],
    right: Sequence[float],
) -> float:
    """Compute exact cosine similarity between two equal-length vectors."""
    if len(left) != len(right):
        raise EmbeddingError(
            f"Vector dimension mismatch: {len(left)} != {len(right)}."
        )
    if not left:
        return 0.0

    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    for a, b in zip(left, right):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        left_sq += fa * fa
        right_sq += fb * fb

    denom = math.sqrt(left_sq) * math.sqrt(right_sq)
    if denom == 0.0:
        return 0.0
    return dot / denom


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Swappable provider contract for text/code embedding generation."""

    @property
    def model_name(self) -> str: ...

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]: ...


_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_ACRONYM_BOUNDARY_RE = re.compile(r"([A-Z]+)([A-Z][a-z])")
_IDENT_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def _tokenize_for_hashing(text: str) -> list[str]:
    expanded = _ACRONYM_BOUNDARY_RE.sub(r"\1 \2", text)
    expanded = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", expanded)
    return [tok.lower() for tok in _IDENT_TOKEN_RE.findall(expanded)]


def _hash_feature(feature: str, dimension: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, byteorder="big", signed=False)
    bucket = raw % dimension
    sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
    return bucket, sign


class LightweightHashingEmbeddingProvider:
    """
    Zero-dependency, low-memory code embedding provider using signed BLAKE2b
    feature hashing over identifier-aware tokens, bigrams, and char n-grams.

    Designed for memory-constrained cloud hosts (such as 512 MB free tiers)
    where loading PyTorch / SentenceTransformers would trigger OOM restarts.
    """

    def __init__(
        self,
        dimension: int = 384,
        model_name: str = "repolytix-lightweight-hash-384",
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self._dimension = dimension
        self._model_name = model_name.strip()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        vectors: list[tuple[float, ...]] = []
        dim = self._dimension
        # Reuse frequent character n-grams within this batch, never across repositories.
        cached_hash = lru_cache(maxsize=16384)(_hash_feature)
        for text in texts:
            tokens = _tokenize_for_hashing(text)
            if not tokens:
                vectors.append((0.0,) * dim)
                continue

            counts: Counter[tuple[str, float]] = Counter()
            for tok in tokens:
                counts[(f"t:{tok}", 1.0)] += 1
                if len(tok) >= 4:
                    padded = f"<{tok}>"
                    for size in (3, 4):
                        for i in range(len(padded) - size + 1):
                            counts[(f"c{size}:{padded[i : i + size]}", 0.25)] += 1

            for left, right in zip(tokens, tokens[1:]):
                counts[(f"b:{left}_{right}", 0.65)] += 1

            acc = [0.0] * dim
            for (feature, weight), freq in counts.items():
                bucket, sign = cached_hash(feature, dim) if len(feature) <= 32 else _hash_feature(feature, dim)
                acc[bucket] += sign * weight * (1.0 + math.log(freq))

            vectors.append(normalize_vector(acc) if normalize else tuple(acc))
        return vectors


class SentenceTransformerEmbeddingProvider:
    """
    Lazy-loaded adapter around `sentence_transformers.SentenceTransformer`.

    Avoids importing heavy ML dependencies at module import time so users can
    finalize their embedding model choice before installing `sentence-transformers`.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        device: str | None = None,
        trust_remote_code: bool = False,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        self._model_name = model_name.strip()
        self._device = device
        self._trust_remote_code = trust_remote_code
        self._model: Any = None

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            st_module = importlib.import_module("sentence_transformers")
            sentence_transformer_cls = getattr(st_module, "SentenceTransformer")
        except (ImportError, AttributeError) as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed. Install it with: "
                "pip install sentence-transformers"
            ) from exc

        kwargs: dict[str, object] = {
            "trust_remote_code": self._trust_remote_code,
        }
        if self._device is not None:
            kwargs["device"] = self._device

        try:
            self._model = sentence_transformer_cls(self._model_name, **kwargs)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load SentenceTransformer model '{self._model_name}': {exc}"
            ) from exc

        return self._model

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        if not texts:
            return []
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        model = self._load_model()
        try:
            raw_vectors = model.encode(
                list(texts),
                batch_size=batch_size,
                normalize_embeddings=normalize,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to encode {len(texts)} texts using '{self._model_name}': {exc}"
            ) from exc

        result: list[tuple[float, ...]] = []
        for row in raw_vectors:
            if hasattr(row, "tolist"):
                row = row.tolist()
            result.append(tuple(float(v) for v in row))
        return result


class EmbeddingService:
    """
    Generate validated, deterministic chunk and query embeddings using any
    `EmbeddingProvider`.
    """

    def __init__(
        self,
        provider: EmbeddingProvider,
        config: EmbeddingConfig | None = None,
    ) -> None:
        self._provider = provider
        self._config = config or EmbeddingConfig(model_name=provider.model_name)

    @property
    def provider(self) -> EmbeddingProvider:
        return self._provider

    @property
    def config(self) -> EmbeddingConfig:
        return self._config

    @property
    def model_name(self) -> str:
        return self._provider.model_name

    def select_text(self, chunk: CodeChunk) -> str:
        """Select the configured text representation of a CodeChunk."""
        if self._config.target_field == EmbeddingTarget.CONTENT:
            return chunk.content
        return chunk.embedding_text

    def embed_texts(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        """Encode texts in batches and validate count, dimensions, and finiteness."""
        if not texts:
            return []

        batch_size = self._config.batch_size
        all_vectors: list[tuple[float, ...]] = []
        expected_dim: int | None = None

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            raw_batch = self._provider.encode(
                batch,
                batch_size=batch_size,
                normalize=self._config.normalize_embeddings,
            )
            if len(raw_batch) != len(batch):
                raise EmbeddingError(
                    f"Provider '{self.model_name}' returned {len(raw_batch)} "
                    f"vectors for {len(batch)} inputs."
                )

            for raw_vec in raw_batch:
                vec = tuple(float(v) for v in raw_vec)
                if not vec:
                    raise EmbeddingError(
                        f"Provider '{self.model_name}' returned an empty vector."
                    )
                if any(not math.isfinite(v) for v in vec):
                    raise EmbeddingError(
                        f"Provider '{self.model_name}' returned non-finite values."
                    )
                if expected_dim is None:
                    expected_dim = len(vec)
                elif len(vec) != expected_dim:
                    raise EmbeddingError(
                        f"Inconsistent embedding dimensions from '{self.model_name}': "
                        f"expected {expected_dim}, got {len(vec)}."
                    )
                if self._config.normalize_embeddings:
                    vec = normalize_vector(vec)
                all_vectors.append(vec)

        return all_vectors

    def embed_chunks(self, chunks: Sequence[CodeChunk]) -> tuple[EmbeddingRecord, ...]:
        """Generate validated EmbeddingRecord objects for a sequence of chunks."""
        if not chunks:
            return ()

        texts = [self.select_text(chunk) for chunk in chunks]
        vectors = self.embed_texts(texts)

        return tuple(
            EmbeddingRecord(
                chunk_id=chunk.chunk_id,
                vector=vec,
                model_name=self.model_name,
                dimension=len(vec),
            )
            for chunk, vec in zip(chunks, vectors)
        )

    def embed_query(self, query: str) -> tuple[float, ...]:
        """Generate a single validated query embedding vector."""
        if not isinstance(query, str) or not query.strip():
            raise EmbeddingError("Query must be a non-empty string.")
        return self.embed_texts([query.strip()])[0]


class EmbeddingModelEvaluator:
    """
    Compare candidate embedding models using Hit@K, Mean Recall@K, MRR, and
    encoding latency over a fixed labeled chunk benchmark.
    """

    def __init__(self, top_k: int = 5) -> None:
        if top_k <= 0:
            raise ValueError("top_k must be positive.")
        self._top_k = top_k

    def evaluate(
        self,
        service: EmbeddingService,
        chunks: Sequence[CodeChunk],
        cases: Sequence[EvaluationCase],
    ) -> EmbeddingEvaluationReport:
        if not chunks:
            raise EmbeddingError("Cannot evaluate embedding model on empty chunk corpus.")
        if not cases:
            raise EmbeddingError("Cannot evaluate embedding model with no evaluation cases.")

        start_time = time.perf_counter()
        chunk_records = service.embed_chunks(chunks)
        query_vectors = service.embed_texts([case.query for case in cases])
        elapsed = time.perf_counter() - start_time

        dimension = chunk_records[0].dimension
        case_results: list[EvaluationCaseResult] = []

        for case, query_vec in zip(cases, query_vectors):
            scored = [
                (rec.chunk_id, cosine_similarity(query_vec, rec.vector))
                for rec in chunk_records
            ]
            # Deterministic tie-breaking by chunk_id ascending.
            scored.sort(key=lambda item: (-item[1], item[0]))
            top_ids = tuple(cid for cid, _ in scored[: self._top_k])

            relevant_set = set(case.relevant_chunk_ids)
            hits = [cid for cid in top_ids if cid in relevant_set]
            hit_at_k = bool(hits)
            recall_at_k = len(hits) / len(relevant_set)

            reciprocal_rank = 0.0
            for rank, cid in enumerate(top_ids, start=1):
                if cid in relevant_set:
                    reciprocal_rank = 1.0 / rank
                    break

            case_results.append(
                EvaluationCaseResult(
                    query=case.query,
                    retrieved_ids=top_ids,
                    relevant_ids=case.relevant_chunk_ids,
                    hit_at_k=hit_at_k,
                    recall_at_k=recall_at_k,
                    reciprocal_rank=reciprocal_rank,
                )
            )

        count = len(case_results)
        return EmbeddingEvaluationReport(
            model_name=service.model_name,
            dimension=dimension,
            top_k=self._top_k,
            num_cases=count,
            hit_rate_at_k=sum(1 for r in case_results if r.hit_at_k) / count,
            mean_recall_at_k=sum(r.recall_at_k for r in case_results) / count,
            mrr=sum(r.reciprocal_rank for r in case_results) / count,
            encode_time_seconds=elapsed,
            case_results=tuple(case_results),
        )

    def compare(
        self,
        services: Sequence[EmbeddingService],
        chunks: Sequence[CodeChunk],
        cases: Sequence[EvaluationCase],
    ) -> tuple[EmbeddingEvaluationReport, ...]:
        """Evaluate multiple embedding services and rank by MRR, Recall@K, name."""
        reports = [self.evaluate(service, chunks, cases) for service in services]
        reports.sort(key=lambda r: (-r.mrr, -r.mean_recall_at_k, r.model_name))
        return tuple(reports)

