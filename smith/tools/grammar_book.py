import json
from pathlib import Path

from smith.tools import register

_GRAMMAR_DIR = Path("data/grammars")
_indexes: dict[str, list[dict]] = {}
_bm25_cache: dict[str, object] = {}


def search_grammar(query: str, lang: str = "tgl", max_results: int = 3) -> str:
    """Search a grammar book for information matching a query."""
    index = _load_index(lang)
    if index is None:
        return (
            f"No grammar index found for '{lang}'. "
            f"Build one with: python -m smith.utils.build_grammar_index --pdf <path> --lang {lang}"
        )

    if not query.strip():
        return ""

    bm25 = _get_bm25(lang, index)
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top = ranked[:max_results]

    results = []
    for idx, score in top:
        if score <= 0:
            continue
        chunk = index[idx]
        header = f"[p.{chunk['page']}]"
        if chunk.get("source"):
            header += f" {chunk['source']}"
        results.append(f"{header}\n{chunk['text'][:2000]}")

    if not results:
        return f"No grammar results found for '{query}' in {lang}."

    return "\n\n---\n\n".join(results)
