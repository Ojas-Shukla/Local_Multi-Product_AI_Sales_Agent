"""Local AI inference and host-awareness utilities for EDXSO workflows."""

from sellbird.local_ai.hardware import HardwareReport, detect_hardware
from sellbird.local_ai.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaModelNotFound,
    OllamaUnavailable,
)
from sellbird.local_ai.embeddings import (
    LocalEmbeddingError,
    LocalEmbeddingStore,
    cosine_similarity,
)
from sellbird.local_ai.scrapy_crawler import (
    ScrapyCrawlerUnavailable,
    ScrapyPublicCrawler,
)

__all__ = [
    "HardwareReport",
    "OllamaClient",
    "OllamaError",
    "OllamaModelNotFound",
    "OllamaUnavailable",
    "detect_hardware",
    "LocalEmbeddingError",
    "LocalEmbeddingStore",
    "cosine_similarity",
    "ScrapyCrawlerUnavailable",
    "ScrapyPublicCrawler",
]
