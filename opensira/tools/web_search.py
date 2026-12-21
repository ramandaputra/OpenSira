"""Keyless web search (DuckDuckGo HTML) and webpage fetcher tools."""

from __future__ import annotations

import html
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from opensira.tools.base import Tool, ToolResult

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)


def _strip_html(raw: str) -> str:
    cleaned = re.sub(r"(?is)<(script|style|noscript).*?>.*?</\1>", " ", raw)
    cleaned = re.sub(r"(?s)<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


class WebSearchTool(Tool):
    name = "web_search"
    category = "web"
    description = "Search the web via DuckDuckGo and return titles, URLs, and snippets."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default 5).",
            },
        },
        "required": ["query"],
    }

    async def execute(self, query: str, max_results: int = 5) -> ToolResult:
        limit = max(1, min(int(max_results), 10))
        try:
            async with httpx.AsyncClient(
                timeout=12.0,
                headers={"User-Agent": _USER_AGENT},
                follow_redirects=True,
            ) as client:
                resp = await client.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": query},
                )
                resp.raise_for_status()
                body = resp.text

            link_pattern = re.compile(
                r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                re.IGNORECASE | re.DOTALL,
            )
            snippet_pattern = re.compile(
                r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
                re.IGNORECASE | re.DOTALL,
            )

            links = link_pattern.findall(body)
            snippets = snippet_pattern.findall(body)

            if not links:
                return ToolResult(ok=True, output=f"No web results found for '{query}'.")

            results: list[str] = []
            for idx, (href, raw_title) in enumerate(links[:limit]):
                title = _strip_html(raw_title)
                url = self._unwrap_ddg_url(href)
                snippet = _strip_html(snippets[idx]) if idx < len(snippets) else ""
                entry = f"{idx + 1}. {title}\n   URL: {url}"
                if snippet:
                    entry += f"\n   Snippet: {snippet}"
                results.append(entry)

            return ToolResult(ok=True, output="\n\n".join(results))
        except Exception as exc:
            return ToolResult(ok=False, output="", error=f"Web search failed: {exc}")

    @staticmethod
    def _unwrap_ddg_url(href: str) -> str:
        parsed = urlparse(href)
        if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
            qs = parse_qs(parsed.query)
            if "uddg" in qs and qs["uddg"]:
                return unquote(qs["uddg"][0])
        return href


class FetchUrlTool(Tool):
    name = "fetch_url"
    category = "web"
    description = "Fetch a webpage URL and return its readable text content."
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "HTTP or HTTPS URL to fetch.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum characters to return (default 6000).",
            },
        },
        "required": ["url"],
    }

    async def execute(self, url: str, max_chars: int = 6000) -> ToolResult:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return ToolResult(ok=False, output="", error="Only http/https URLs are supported.")

        try:
            async with httpx.AsyncClient(
                timeout=12.0,
                headers={"User-Agent": _USER_AGENT},
                follow_redirects=True,
            ) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                text = _strip_html(resp.text)
                if len(text) > max_chars:
                    text = text[:max_chars] + f"\n\n... [truncated at {max_chars} chars]"
                return ToolResult(ok=True, output=text or "(empty page)")
        except Exception as exc:
            return ToolResult(ok=False, output="", error=f"Fetch failed: {exc}")
