import re
from urllib.parse import quote

import httpx

from smith.tools import register

_TIMEOUT = 10
_USER_AGENT = "wiki-grounding/0.1 (research)"
_LANG_RE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]+)?$")
_DEFAULT_LANG = "en"


def _normalize_lang(lang: str) -> str:
    if not isinstance(lang, str):
        return _DEFAULT_LANG
    normalized = lang.strip().lower()
    if not _LANG_RE.fullmatch(normalized):
        return _DEFAULT_LANG
    return normalized


def _api_url(lang: str) -> str:
    safe_lang = _normalize_lang(lang)
    return f"https://{safe_lang}.wikipedia.org/w/api.php"


def _strip_html(text: str) -> str:
    """Remove HTML tags from MediaWiki search snippets."""
    return re.sub(r"<[^>]+>", "", text)


def search_wikipedia(query: str, lang: str = "en", max_results: int = 5) -> str:
    """Search Wikipedia for articles matching a query"""
    params = {
        "action": "query",
        "list": "search",
        "srsearch": query,
        "srlimit": max_results,
        "format": "json",
    }
    try:
        resp = httpx.get(
            _api_url(lang),
            params=params,
            headers={"User-Agent": _USER_AGENT},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("query", {}).get("search", [])
    except Exception as e:
        return f"Error: wikipedia.search failed: {e}"

    if not results:
        return f"No Wikipedia articles found for '{query}' on {lang}.wikipedia.org."

    blocks = []
    for r in results:
        title = r.get("title", "")
        snippet = _strip_html(r.get("snippet", ""))
        blocks.append(f"{title}\n{snippet}")
    return "\n\n".join(blocks)


register(
    schema={
        "type": "function",
        "function": {
            "name": "wikipedia.search",
            "description": (
                "Search Wikipedia for articles matching a query. Returns "
                "titles and short snippets. Use this to find the right "
                "article before calling wikipedia.fetch_page. By default "
                "searches English Wikipedia (best coverage); set lang to "
                "search a specific language edition for local phrasing or "
                "culturally-specific content."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query.",
                    },
                    "lang": {
                        "type": "string",
                        "description": (
                            "Wikipedia language edition (default 'en'). "
                            "Examples: 'en', 'tl', 'sw', 'de', 'id'."
                        ),
                        "default": "en",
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
    func=search_wikipedia,
)


def fetch_wiki_page(
    title: str,
    lang: str = "en",
    max_chars: int = 8192,
) -> str:
    """Fetch the plain-text content of a Wikipedia article by title."""
    params = {
        "action": "query",
        "titles": title,
        "prop": "extracts",
        "explaintext": True,
        "format": "json",
    }
    try:
        resp = httpx.get(
            _api_url(lang),
            params=params,
            headers={"User-Agent": _USER_AGENT},
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        pages = resp.json().get("query", {}).get("pages", {})
    except Exception as e:
        return f"Error: wikipedia.fetch_page failed: {e}"

    page = next(iter(pages.values()))
    if page.get("pageid") is None or "missing" in page:
        return f"No Wikipedia article with title '{title}' on {lang}.wikipedia.org."

    text = page.get("extract", "").strip()
    if not text:
        return f"No Wikipedia article with title '{title}' on {lang}.wikipedia.org."

    source = (
        f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'), safe='_')}"
    )
    total = len(text)
    if total > max_chars:
        text = text[:max_chars] + f"\n\n[...truncated, {total} chars total]"

    return f"Title: {title}\nSource: {source}\n\n{text}"


register(
    schema={
        "type": "function",
        "function": {
            "name": "wikipedia.fetch_page",
            "description": (
                "Fetch the full plain-text content of a Wikipedia article. "
                "Use this after wikipedia.search to get the actual article "
                "body for grounding. Pass the exact title from search "
                "results. Returns clean text without HTML or navboxes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": ("Exact article title (from wikipedia.search)."),
                    },
                    "lang": {
                        "type": "string",
                        "description": (
                            "Wikipedia language edition (default 'en'). "
                            "Must match the edition the title came from."
                        ),
                        "default": "en",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": ("Maximum characters to return (default 8192)."),
                        "default": 8192,
                    },
                },
                "required": ["title"],
            },
        },
    },
    func=fetch_wiki_page,
)
