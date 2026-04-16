import time

import polars as pl

_TEST_ARGS = {
    # "noop": {"query": "test"},
    "web.search": {"query": "test", "max_results": 1},
    "web.news_search": {"query": "test", "max_results": 1},
    "web.read_url": {"url": "https://example.com", "max_chars": 256},
    "wikipedia.search": {"query": "test", "max_results": 1},
    "wikipedia.fetch_page": {"title": "Earth", "max_chars": 256},
    "linguistic.wiktionary_lookup": {"word": "hello"},
    "linguistic.translate_word": {"word": "hello", "target_lang": "tgl"},
    "expert.translate_text": {"text": "Hello", "target_lang": "tl"},
    "expert.consult_multilingual_lm": {"query": "How do you say hello?", "lang": "Tagalog"},  # fmt: skip
    "expert.language_id": {"text": "Kumusta ka na? Magandang umaga."},
    "linguistic.search_grammar": {"query": "verb conjugation", "lang": "tgl"},
    "linguistic.read_grammar_page": {"lang": "tgl", "page": 1},
}


def main():
    from smith.tools import TOOL_FUNCTIONS

    rows = []
    for name, func in TOOL_FUNCTIONS.items():
        ok, elapsed, msg = check_tool(name, func)
        rows.append(
            {
                "tool": name,
                "status": "OK" if ok else "ERR",
                "time": f"{elapsed:.1f}s",
                "return statement": msg,
            }
        )

    df = pl.DataFrame(rows)

    df_display = df.with_columns(
        pl.col("return statement").str.slice(0, 60).alias("return statement")
    )
    print()
    print(df_display.to_pandas().to_markdown(index=False, tablefmt="simple"))
    print()

    passed = df.filter(pl.col("status") == "OK").height
    total = df.height
    print(f"{passed}/{total} tools operational")

    errors = df.filter(pl.col("status") == "ERR")
    if errors.height > 0:
        print()
        print("Error details:")
        for row in errors.iter_rows(named=True):
            print(f"  [{row['tool']}] {row['return statement']}")
    print()


def check_tool(name, func):
    """Call a tool with test args and return (ok, elapsed, return_value)."""
    args = _TEST_ARGS.get(name, {})
    t0 = time.perf_counter()
    try:
        result = func(**args)
        elapsed = time.perf_counter() - t0
    except Exception as e:
        elapsed = time.perf_counter() - t0
        return False, elapsed, str(e)

    first_line = result.split("\n")[0]
    if first_line.startswith("Error:") or first_line.startswith("Error calling"):
        return False, elapsed, result

    return True, elapsed, result


if __name__ == "__main__":
    main()
