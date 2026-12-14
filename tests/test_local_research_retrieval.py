import pytest

import sellbird.local_ai.embeddings as embeddings
import sellbird.prospect_research as prospect_research


def test_local_observation_embedding_ranking(monkeypatch):
    observations = [
        {"signal_code": "HIRING_SALES", "value_text": "Hiring a sales leader"},
        {"signal_code": "NO_BOOKING", "value_text": "No online booking system"},
    ]

    class FakeStore:
        def encode(self, texts):
            vectors = []
            for text in texts:
                if "booking" in text.lower() or "website" in text.lower():
                    vectors.append([0.0, 1.0])
                else:
                    vectors.append([1.0, 0.0])
            return vectors

    monkeypatch.setattr(embeddings, "LocalEmbeddingStore", FakeStore)

    ranked, enabled = prospect_research._rank_local_observations(
        observations,
        "website booking",
    )

    assert enabled is True
    assert ranked[0]["signal_code"] == "NO_BOOKING"


@pytest.mark.asyncio
async def test_scrapy_crawler_rejects_loopback_urls():
    from sellbird.local_ai.scrapy_crawler import ScrapyPublicCrawler

    with pytest.raises(ValueError, match="private or loopback"):
        await ScrapyPublicCrawler().crawl("http://127.0.0.1:8000")
