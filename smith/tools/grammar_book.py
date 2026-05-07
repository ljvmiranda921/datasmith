import json
from pathlib import Path

import bm25s

from smith.tools import register

_GRAMMAR_DIR = Path("data/grammars")
_indexes: dict[str, list[dict]] = {}
_bm25_cache: dict[str, object] = {}


def search_grammar(query: str, lang: str = "tgl", max_results: int = 3) -> str:
    """Search a grammar book for information matching a query."""
    index = _load_index(lang)
    if index is None:
        return (
            f"Error: No grammar index found for '{lang}'. "
            f"Build one with: python -m smith.utils.build_grammar_index --pdf <path> --lang {lang}"
        )

    if not query.strip():
        return ""

    retriever = _get_bm25(lang, index)
    query_tokens = bm25s.tokenize(query)
    doc_ids, scores = retriever.retrieve(query_tokens, k=max_results)

    results = []
    for doc_id, score in zip(doc_ids[0], scores[0]):
        if score <= 0:
            continue
        chunk = index[int(doc_id)]
        header = f"[p.{chunk['page']}]"
        if chunk.get("source"):
            header += f" {chunk['source']}"
        results.append(f"{header}\n{chunk['text'][:2000]}")

    if not results:
        return f"No grammar results found for '{query}' in {lang}."

    return "\n\n---\n\n".join(results)


def read_grammar_page(lang: str = "tgl", page: int = 1) -> str:
    """Read a specific page from the grammar index."""
    index = _load_index(lang)
    if index is None:
        return f"Error: No grammar index found for '{lang}'."

    matches = [c for c in index if c["page"] == page]
    if not matches:
        return f"Page {page} not found in {lang} grammar index."

    parts = []
    for chunk in matches:
        header = f"[p.{chunk['page']}]"
        if chunk.get("source"):
            header += f" {chunk['source']}"
        parts.append(f"{header}\n{chunk['text']}")

    return "\n\n".join(parts)


def _load_index(lang: str) -> list[dict] | None:
    if lang in _indexes:
        return _indexes[lang]
    path = _GRAMMAR_DIR / f"{lang}.json"
    if not path.exists():
        return None
    with path.open() as f:
        _indexes[lang] = json.load(f)
    return _indexes[lang]


def _get_bm25(lang: str, index: list[dict]) -> "bm25s.BM25":
    if lang not in _bm25_cache:
        corpus = [chunk["text"] for chunk in index]
        retriever = bm25s.BM25()
        retriever.index(bm25s.tokenize(corpus))
        _bm25_cache[lang] = retriever
    return _bm25_cache[lang]


register(
    schema={
        "type": "function",
        "function": {
            "name": "linguistic_search_grammar",
            "description": (
                "Search a grammar reference book for information "
                "about the target language. Returns matching "
                "passages with page numbers. Use for morphology, "
                "syntax, verb conjugation, sentence patterns, etc. "
                "The index is BM25 (lexical), so use short keyword-style "
                "queries that share vocabulary with the book — not natural-"
                "language questions. Stop words and conversational phrasing "
                "hurt recall."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keyword-style query targeting terms likely to appear in a grammar book (e.g., 'verb conjugation past tense', 'pronoun system', 'reduplication aspect'). Avoid full-sentence questions.",
                    },
                    "lang": {
                        "type": "string",
                        "description": "Language ISO 639-3 code (e.g., 'tgl', 'ceb', 'ilo'). Default: 'tgl'.",
                        "default": "tgl",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 3).",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        },
    },
    func=search_grammar,
)

register(
    schema={
        "type": "function",
        "function": {
            "name": "linguistic_read_grammar_page",
            "description": (
                "Read a specific page from a grammar reference "
                "book. Use after search_grammar to read "
                "surrounding context for a relevant passage."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "lang": {
                        "type": "string",
                        "description": "Language ISO 639-3 code (e.g., 'tgl', 'ceb', 'ilo'). Default: 'tgl'.",
                        "default": "tgl",
                    },
                    "page": {
                        "type": "integer",
                        "description": "Page number (1-indexed).",
                    },
                },
                "required": ["page"],
            },
        },
    },
    func=read_grammar_page,
)
