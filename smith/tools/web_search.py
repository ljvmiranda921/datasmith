from html import unescape
from textwrap import shorten

from ddgs import DDGS

from smith.tools import register


def _clean(text: str, width: int = 300) -> str:
    """Strip HTML entities, collapse whitespace, and truncate."""
    text = unescape(text)
    text = " ".join(text.split())
    return shorten(text, width=width, placeholder="...")


def web_search(query: str, max_results: int = 5) -> str:
    """General web search. Returns titles, URLs, and short snippets"""
    pass
