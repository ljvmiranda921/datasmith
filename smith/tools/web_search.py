import os
from html import unescape
from textwrap import shorten

from ddgs import DDGS

from smith.tools import register


def web_search(query: str, max_results: int = 5) -> str:
    """General web search. Returns titles, URLs, and short snippets"""
    try:
        results = list(_client().text(query, max_results=max_results))
    except Exception as e:
        return f"Error: web_search failed: {e}"

    if not results:
        return f"No results for '{query}'."

    blocks = []
    for res in results:
        title = _clean(res.get("title", ""), width=400)
        url = res.get("href", "")
        snippet = _clean(res.get("body", ""), width=4096)
        blocks.append(f"{title} | {url}\n{snippet}")

    return "\n\n".join(blocks)


def _client():
    """Fresh DDGS instance per call, honoring the DDGS_PROXY env var."""
    return DDGS(proxy=os.environ.get("DDGS_PROXY"))


def _clean(text: str, width: int = 300) -> str:
    """Strip HTML entities, collapse whitespace, and truncate."""
    text = unescape(text)
    text = " ".join(text.split())
    return shorten(text, width=width, placeholder="...")


register(
    schema={
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for pages matching a query. Returns a list "
                "of titles, URLs, and short snippets (NOT full article "
                "text). Use this for finding sources and for quick factual "
                "lookups where a snippet is enough. Phrase the query in "
                "English for better recall — most of the web is indexed in "
                "English and English queries tend to surface higher-quality "
                "sources."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Search query, phrased in English."
                        ),
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results (default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    func=web_search,
)


def news_search(
    query: str,
    timelimit: str | None = None,
    max_results: int = 5,
) -> str:
    """Recent news search. Returns dated headlines with sources."""
    try:
        results = list(
            _client().news(
                query,
                timelimit=timelimit,
                max_results=max_results,
            )
        )
    except Exception as e:
        return f"Error: web_news_search failed: {e}"

    if not results:
        return f"No news results for '{query}'."

    blocks = []
    for r in results:
        date = r.get("date", "")
        source = r.get("source", "")
        title = _clean(r.get("title", ""), width=400)
        url = r.get("url", "")
        snippet = _clean(r.get("body", ""), width=4096)
        blocks.append(f"{date} | {source} | {title} | {url}\n{snippet}")
    return "\n\n".join(blocks)


register(
    schema={
        "type": "function",
        "function": {
            "name": "web_news_search",
            "description": (
                "Search recent news articles. Prefer this over web_search "
                "when the user needs recent or time-sensitive information. "
                "Returns date, source, title, URL, and snippet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "News query, phrased in the target language.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results (default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    func=news_search,
)


def read_url(url: str, max_chars: int = 8192) -> str:
    """Fetch the readable body of a web page (markdown)."""
    try:
        extracted = _client().extract(url=url, fmt="text_markdown")
    except Exception as e:
        return f"Error: could not fetch {url}: {e}"

    # ddgs.extract returns {"url": ..., "content": ...}
    content = extracted.get("content", "") if isinstance(extracted, dict) else ""
    if isinstance(content, bytes):
        content = content.decode("utf-8", errors="replace")
    content = content.strip()

    if not content:
        return f"Could not extract readable text from {url}."

    total = len(content)
    if total > max_chars:
        content = content[:max_chars] + f"\n\n[...truncated, {total} chars total]"

    return f"URL: {url}\n\n{content}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "web_read_url",
            "description": (
                "Fetch the full readable text of a web page. Use this ONLY "
                "when you need the actual body of an article — e.g., to see "
                "how something is phrased natively, or to extract a longer "
                "passage for grounding generation. Do NOT call this if the "
                "snippet from web_search already answers the question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL to fetch.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum characters of body text to return (default 8192).",
                        "default": 8192,
                    },
                },
                "required": ["url"],
            },
        },
    },
    func=read_url,
)
