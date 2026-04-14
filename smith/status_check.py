import time

import polars as pl

_TEST_ARGS = {
    "noop": {"query": "test"},
    "web.search": {"query": "test", "max_results": 1},
    "web.news_search": {"query": "test", "max_results": 1},
    "web.read_url": {"url": "https://example.com", "max_chars": 256},
    "wikipedia.search": {"query": "test", "max_results": 1},
    "wikipedia.fetch_page": {"title": "Earth", "max_chars": 256},
    "linguistic.wiktionary_lookup": {"word": "hello"},
    "linguistic.translate_word": {"word": "hello", "target_lang": "tgl"},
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
                "error": msg,
            }
        )

    df = pl.DataFrame(rows)
    print()
    with pl.Config(fmt_str_lengths=200, tbl_width_chars=200):
        print(df)
    print()

    passed = df.filter(pl.col("status") == "OK").height
    total = df.height
    print(f"{passed}/{total} tools operational")
    print()


def check_tool(name, func):
    """Call a tool with test args and return (ok, elapsed, message)."""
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
        return False, elapsed, first_line

    return True, elapsed, ""


if __name__ == "__main__":
    main()
