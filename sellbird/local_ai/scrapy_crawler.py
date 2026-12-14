"""Local, permitted public-web crawling implemented with Scrapy.

This crawler is used for fresh website research only. It is separate from
offline Ollama workflows, which consume data already stored in SQLite.
"""

from __future__ import annotations

import asyncio
import logging
import ipaddress
import socket
from urllib.parse import urljoin, urlparse

logger = logging.getLogger("sellbird.local_ai.scrapy")


class ScrapyCrawlerUnavailable(RuntimeError):
    pass


class ScrapyPublicCrawler:
    """Crawl same-domain public pages and return cleaned page text."""

    async def crawl(
        self,
        base_url: str,
        *,
        max_pages: int = 100,
    ) -> dict[str, str]:
        return await asyncio.to_thread(
            self._crawl_sync,
            base_url,
            max(1, min(int(max_pages), 1000)),
        )

    def _crawl_sync(self, base_url: str, max_pages: int) -> dict[str, str]:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("A public http(s) website URL is required.")
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("A public website hostname is required.")
        try:
            addresses = {
                address[4][0]
                for address in socket.getaddrinfo(hostname, None)
            }
        except socket.gaierror as exc:
            raise ValueError("The website hostname could not be resolved.") from exc
        for address in addresses:
            ip = ipaddress.ip_address(address)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_reserved
            ):
                raise ValueError("The website URL resolves to a private or loopback address.")

        try:
            from bs4 import BeautifulSoup
            from scrapy.crawler import CrawlerProcess
            from scrapy.linkextractors import LinkExtractor
            import scrapy
        except ImportError as exc:
            raise ScrapyCrawlerUnavailable(
                "Scrapy is not installed. Install project dependencies to use "
                "the Scrapy public-web crawler."
            ) from exc

        collected: dict[str, str] = {}

        class LocalPublicSpider(scrapy.Spider):
            name = "sellbird_local_public"
            allowed_domains = [hostname]
            start_urls = [base_url]

            custom_settings = {
                "ROBOTSTXT_OBEY": True,
                "CONCURRENT_REQUESTS": 4,
                "DOWNLOAD_TIMEOUT": 15,
                "DEPTH_LIMIT": 10,
                "CLOSESPIDER_PAGECOUNT": max_pages,
                "LOG_LEVEL": "WARNING",
            }

            def parse(self, response):
                soup = BeautifulSoup(response.text, "html.parser")
                for tag in soup(
                    ["script", "style", "nav", "footer", "noscript", "iframe"]
                ):
                    tag.decompose()
                text = "\n".join(
                    line.strip()
                    for line in soup.get_text(separator="\n").splitlines()
                    if line.strip()
                )
                if text:
                    collected[response.url] = text[:12000]

                extractor = LinkExtractor(
                    allow_domains=[hostname],
                    deny_extensions=[
                        "pdf", "zip", "png", "jpg", "jpeg", "gif", "svg",
                        "css", "js",
                    ],
                )
                for link in extractor.extract_links(response):
                    yield response.follow(urljoin(response.url, link.url), callback=self.parse)

        process = CrawlerProcess(settings={
            "ROBOTSTXT_OBEY": True,
            "CONCURRENT_REQUESTS": 4,
            "DOWNLOAD_TIMEOUT": 15,
            "DEPTH_LIMIT": 10,
            "CLOSESPIDER_PAGECOUNT": max_pages,
            "LOG_LEVEL": "WARNING",
        })
        process.crawl(LocalPublicSpider)
        process.start()
        logger.info(
            "SCRAPY CRAWL completed base_url=%s pages=%d",
            base_url,
            len(collected),
        )
        return collected
