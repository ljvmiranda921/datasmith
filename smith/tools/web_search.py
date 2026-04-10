import os
from html import unescape
from textwrap import shorten

from ddgs import DDGS

from smith.tools import register


def _client():
    """Fresh DDGS instance per call, honoring the DDGS_PROXY env var."""
    return DDGS(proxy=os.environ.get("DDGS_PROXY"))


def _clean(text: str, width: int = 300) -> str:
    """Strip HTML entities, collapse whitespace, and truncate."""
    text = unescape(text)
    text = " ".join(text.split())
    return shorten(text, width=width, placeholder="...")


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
        title = _clean(res.get("title", ""), width=200)
        url = res.get("href", "")
        snippet = _clean(res.get("body", ""), width=300)
        blocks.append(f"{title} | {url}\n{snippet}")

    return "\n\n".join(blocks)


register(
    schema={
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for pages matching a query. Returns a list "
                "of titles, URLs, and short snippets (NOT full article "
                "text). Use this for finding sources and for quick factual "
                "lookups where a snippet is enough. Phrase the query in the "
                "target language — that is how you steer language."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Search query, phrased in the target language."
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
