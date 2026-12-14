"""Optional local embeddings using Sentence Transformers.

The embedding model is loaded lazily and only from the local cache or a
first-download source. It is never routed through an inference API.
"""

from __future__ import annotations

import logging
import threading
from typing import Iterable, Sequence

logger = logging.getLogger("sellbird.local_ai.embeddings")

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbeddingError(RuntimeError):
    pass


class LocalEmbeddingStore:
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise LocalEmbeddingError(
                    "Sentence Transformers is not installed. Install project dependencies "
                    "before using local embeddings."
                ) from exc
            try:
                self._model = SentenceTransformer(self.model_name)
            except Exception as exc:
                raise LocalEmbeddingError(
                    f"Could not load local embedding model '{self.model_name}'. "
                    "Download it once while connected, then retry locally."
                ) from exc
        logger.info(
            "LOCAL EMBEDDINGS provider=sentence-transformers model=%s",
            self.model_name,
        )
        return self._model

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._load().encode(list(texts), normalize_embeddings=True)
        return [list(map(float, row)) for row in vectors]


def cosine_similarity(left: Iterable[float], right: Iterable[float]) -> float:
    a = list(left)
    b = list(right)
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
