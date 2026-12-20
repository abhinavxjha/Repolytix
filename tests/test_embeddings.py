from __future__ import annotations

import hashlib
import math
import re
import sys
import types
from typing import Sequence
from unittest.mock import patch

import pytest

from app.chunking.models import ChunkKind, CodeChunk
from app.indexing import (
    EmbeddingConfig,
    EmbeddingError,
    EmbeddingModelEvaluator,
    EmbeddingService,
    EmbeddingTarget,
    EvaluationCase,
    LightweightHashingEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
    cosine_similarity,
    normalize_vector,
)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


class HashingTestEmbeddingProvider:
    """Deterministic bag-of-tokens hashing embedder for fast offline testing."""

    def __init__(self, model_name: str = "test-hash-v1", dim: int = 32) -> None:
        self._model_name = model_name
        self._dim = dim
        self.call_count = 0
        self.encoded_texts: list[str] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        normalize: bool = True,
    ) -> list[tuple[float, ...]]:
        self.call_count += 1
        self.encoded_texts.extend(texts)
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            buckets = [0.0] * self._dim
            for token in _TOKEN_RE.findall(text.lower()):
                idx = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self._dim
                buckets[idx] += 1.0
            vec = normalize_vector(buckets) if normalize else tuple(buckets)
            vectors.append(vec)
        return vectors


def make_chunk(chunk_id: str, content: str, symbol: str = "fn") -> CodeChunk:
    return CodeChunk(
        chunk_id=chunk_id,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        file_path=f"{symbol}.py",
        language="python",
        module_name=symbol,
        kind=ChunkKind.FUNCTION,
        content=content,
        embedding_text=f"# File: {symbol}.py\n# Symbol: {symbol}\n{content}",
        start_line=1,
        end_line=2,
        start_byte=0,
        end_byte=len(content.encode("utf-8")),
        symbol_name=symbol,
        qualified_name=symbol,
        symbol_kind="function",
    )


def test_normalize_and_cosine_similarity():
    assert normalize_vector((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
    unit = normalize_vector((3.0, 4.0))
    assert math.isclose(unit[0], 0.6)
    assert math.isclose(unit[1], 0.8)

    assert math.isclose(cosine_similarity((1.0, 0.0), (1.0, 0.0)), 1.0)
    assert math.isclose(cosine_similarity((1.0, 0.0), (0.0, 1.0)), 0.0)
    assert math.isclose(cosine_similarity((1.0, 0.0), (-1.0, 0.0)), -1.0)
    assert cosine_similarity((0.0, 0.0), (1.0, 2.0)) == 0.0

    with pytest.raises(EmbeddingError):
        cosine_similarity((1.0,), (1.0, 2.0))


def test_embedding_service_batching_and_target_field():
    provider = HashingTestEmbeddingProvider(dim=16)
    service = EmbeddingService(
        provider=provider,
        config=EmbeddingConfig(
            model_name="test-hash-v1",
            batch_size=2,
            target_field=EmbeddingTarget.CONTENT,
        ),
    )

    chunks = [
        make_chunk("c1", "def auth(): login()", "auth"),
        make_chunk("c2", "def billing(): charge()", "billing"),
        make_chunk("c3", "def email(): send()", "email"),
    ]
    records = service.embed_chunks(chunks)

    assert len(records) == 3
    assert provider.call_count == 2  # batch sizes 2 + 1
    assert provider.encoded_texts == [c.content for c in chunks]
    assert all(r.dimension == 16 for r in records)
    assert all(r.model_name == "test-hash-v1" for r in records)
    assert service.embed_chunks(()) == ()


def test_lightweight_hashing_embedding_provider_semantics():
    provider = LightweightHashingEmbeddingProvider(dimension=384)
    vectors = provider.encode(
        [
            "def verifyAuthToken(token): return check_signature(token)",
            "authenticate user token signature verification",
            "def render_invoice_pdf(total_cents): draw_table(total_cents)",
            "   ",
        ]
    )
    assert len(vectors) == 4
    assert all(len(v) == 384 for v in vectors)
    assert math.isclose(sum(x * x for x in vectors[0]), 1.0, abs_tol=1e-6)
    assert vectors[3] == (0.0,) * 384

    related_sim = cosine_similarity(vectors[0], vectors[1])
    unrelated_sim = cosine_similarity(vectors[0], vectors[2])
    assert related_sim > unrelated_sim

    # Deterministic across repeated calls.
    assert provider.encode(["verifyAuthToken"]) == provider.encode(["verifyAuthToken"])

    with pytest.raises(ValueError):
        LightweightHashingEmbeddingProvider(dimension=0)


def test_embedding_service_validates_bad_provider_outputs():
    class WrongCountProvider:
        model_name = "bad-count"

        def encode(self, texts, batch_size=32, normalize=True):
            return [(1.0, 0.0)] * (len(texts) + 1)

    with pytest.raises(EmbeddingError, match="returned"):
        EmbeddingService(WrongCountProvider()).embed_texts(["hello"])

    class NonFiniteProvider:
        model_name = "bad-nan"

        def encode(self, texts, batch_size=32, normalize=True):
            return [(float("nan"), 1.0)]

    with pytest.raises(EmbeddingError, match="non-finite"):
        EmbeddingService(NonFiniteProvider()).embed_texts(["hello"])

    class MixedDimProvider:
        model_name = "bad-dim"

        def encode(self, texts, batch_size=32, normalize=True):
            return [(1.0, 0.0), (1.0, 0.0, 0.0)]

    with pytest.raises(EmbeddingError, match="Inconsistent embedding dimensions"):
        EmbeddingService(MixedDimProvider()).embed_texts(["a", "b"])

    with pytest.raises(EmbeddingError):
        EmbeddingService(HashingTestEmbeddingProvider()).embed_query("   ")


def test_sentence_transformer_adapter_lazy_import_and_mock_encode():
    fake_module = types.SimpleNamespace()

    class FakeModel:
        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs

        def encode(self, texts, **kwargs):
            assert kwargs["show_progress_bar"] is False
            return [[1.0, 2.0, 3.0] for _ in texts]

    fake_module.SentenceTransformer = FakeModel

    with patch.dict(sys.modules, {"sentence_transformers": fake_module}):
        provider = SentenceTransformerEmbeddingProvider(
            model_name="BAAI/bge-small-en-v1.5",
            device="cpu",
        )
        vecs = provider.encode(["alpha", "beta"], batch_size=8, normalize=True)

    assert vecs == [(1.0, 2.0, 3.0), (1.0, 2.0, 3.0)]

    with patch.dict(sys.modules, {"sentence_transformers": None}):
        missing = SentenceTransformerEmbeddingProvider(model_name="demo")
        with pytest.raises(EmbeddingError, match="sentence-transformers is not installed"):
            missing.encode(["alpha"])


def test_embedding_model_evaluator_metrics_and_ranking():
    chunks = [
        make_chunk("auth_chunk", "def verify_jwt_token(): jwt decode auth user", "auth"),
        make_chunk("db_chunk", "def connect_postgres(): database connection pool", "db"),
        make_chunk("mail_chunk", "def send_email_smtp(): email message notify", "mail"),
    ]
    cases = [
        EvaluationCase(query="jwt auth token", relevant_chunk_ids=("auth_chunk",)),
        EvaluationCase(query="database connection", relevant_chunk_ids=("db_chunk",)),
    ]

    class ConstantProvider:
        @property
        def model_name(self) -> str:
            return "weak-model"

        def encode(
            self,
            texts: Sequence[str],
            batch_size: int = 32,
            normalize: bool = True,
        ) -> list[tuple[float, ...]]:
            return [(1.0, 0.0) for _ in texts]

    good_service = EmbeddingService(HashingTestEmbeddingProvider("good-model", dim=64))
    constant_service = EmbeddingService(ConstantProvider())

    evaluator = EmbeddingModelEvaluator(top_k=2)
    reports = evaluator.compare([constant_service, good_service], chunks, cases)

    assert reports[0].model_name == "good-model"
    assert reports[0].hit_rate_at_k == 1.0
    assert reports[0].mean_recall_at_k == 1.0
    assert reports[0].mrr == 1.0
    assert reports[0].to_dict()["num_cases"] == 2
    assert reports[0].mrr >= reports[1].mrr

