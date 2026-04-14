<img src="assets/cambridge_logo.png" height="80" />&nbsp;&nbsp;&nbsp;<img src="assets/ltl_logo2.svg" height="90" />

# Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools

Synthetic data generation has been a popular method as an alternative to collecting multilingual data from native speakers for training language models.
However, this approach relies heavily on the parametric-knowledge of the teacher model, or the model that generates said data.
This means that if the teacher is not trained on a target language, then the output instances will be of low quality.
In this work, we explore how we can nudge the model to use external information (Wikipedia, the Web, some existing grammar books) with the help of tools. 

## Setup & Installation

Make sure that you have `uv` in your system (see [download instructions](https://docs.astral.sh/uv/getting-started/installation/)). To install all dependencies, run `uv sync`. 

### Test multi-turn generation on a small model

In order to run the end-to-end test locally, first download a small GGUF model (e.g., [unsloth/functiongemma-270m-it-GGUF](https://huggingface.co/unsloth/functiongemma-270m-it-GGUF)) and run a llama-server:

```sh
huggingface-cli download unsloth/functiongemma-270m-it-GGUF --include "functiongemma-270m-it-Q4_K_M.gguf" --local-dir models  
llama-server --model models/functiongemma-270m-it-Q4_K_M.gguf --port 8080 --n-gpu-layers 99 --jinja --ctx-size 8192
```

Then on a separate terminal, run the end-to-end test:

```sh
bash tests/test_e2e.sh
```

## Overview of Available Tools

You can check which tools are working via the command: `python -m smith.status_check`

### 🌐 Web Search

This tool allows the agent to search the web.
It is based on [`ddgs`](https://github.com/deedy5/ddgs). 
Install the `web` dependency group using the following command:

```sh
uv sync --group web
```

If DDG starts rate-limiting, set `DDGS_PROXY` to route requests through a proxy:

```sh
export DDGS_PROXY=socks5h://127.0.0.1:9150
```

Functions exposed to the agent:

- **`web.search(query, max_results=5)`** — general web search. 
    Returns titles, URLs, and short snippets (not full article text). 
    Use for finding sources and quick factual lookups where a snippet is enough. 
- **`web.news_search(query, max_results=5)`** — recent news articles. 
    Returns date, source, title, URL, and snippet. 
    Prefer over `web.search` for time-sensitive information.
- **`web.read_url(url, max_chars=8192)`** — fetch the full readable body of a page (markdown). 
    Use only when you need the actual article text, e.g., to ground generations in real in-language prose. 
    Do **not** call it if a `web.search` snippet already answers the question.

### 📚 Wikipedia

This tool allows the agent to retrieve Wikipedia articles.
For this implementation, we use the Wikimedia API via HTTP requests.
Install the `wikipedia` dependency group using the following command:


```sh
uv sync --group wikipedia
```

Functions exposed to the agent:

- **`wikipedia.search(query, lang="en", max_results=5)`** - search Wikipedia for articles matching a query. Returns titles and short snippets. 

- **`wikipedia.fetch_page(title, lang="en", max_chars=8192)`** - fetch the full plain-text content of a Wikipedia article. Often used after `wikipedia.search` to get the actual article body for grounding.

### 🈷️ Linguistic Tools

Tools for word-level linguistic resources: definitions, morphology, and cross-lingual translation.
Install the `linguistic` dependency group using the following command:

```sh
uv sync --group linguistic
```

Functions exposed to the agent:

- **`linguistic.dictionary_lookup(word, lang="English")`** — look up a word on Wiktionary for definitions, part of speech, example sentences, and morphology.
    Searches English Wiktionary (`en.wiktionary.org`), which has entries for all languages.
    Set `lang` to the full language name as it appears on Wiktionary (e.g., `"Tagalog"`, `"Swahili"`, `"German"`).

- **`linguistic.translate_word(word, source_lang="eng", target_lang)`** — translate a word using a pre-built bilingual dictionary from [PanLex](https://huggingface.co/datasets/cointegrated/panlex-meanings).
    Uses ISO 639-3 language codes (e.g., `"eng"`, `"tgl"`, `"swh"`).
    If the dictionary for a language pair hasn't been built yet, it will be built automatically in the background on first call.

#### Pre-building PanLex dictionaries

Dictionaries are built automatically on first use, but you can pre-build them for known target languages:

```sh
# Single language pair
python -m smith.tools.build_dict --source eng --target tgl

# Multiple targets at once
python -m smith.tools.build_dict --source eng --target tgl swh ceb deu ind zsm ilo hil war bcl
```

Built dictionaries are saved to `data/dicts/` and reused across runs.