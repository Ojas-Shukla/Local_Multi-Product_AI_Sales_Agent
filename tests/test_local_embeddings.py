import sys
import types

import pytest

from sellbird.local_ai.embeddings import (
    LocalEmbeddingStore,
    cosine_similarity,
)


def test_cosine_similarity():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([], [1.0]) == 0.0


def test_embedding_store_uses_sentence_transformers_locally(monkeypatch):
    calls = []

    class FakeModel:
        def encode(self, texts, normalize_embeddings=True):
            calls.append((texts, normalize_embeddings))
            return [[1.0, 0.0] for _ in texts]

    fake_module = types.ModuleType("sentence_transformers")
    fake_module.SentenceTransformer = lambda name: FakeModel()
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)

    store = LocalEmbeddingStore("local-test-model")
    vectors = store.encode(["company one", "company two"])

    assert vectors == [[1.0, 0.0], [1.0, 0.0]]
    assert calls == [(["company one", "company two"], True)]
