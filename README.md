<img src="assets/cambridge_logo.png" height="80" />&nbsp;&nbsp;&nbsp;<img src="assets/ltl_logo2.svg" height="90" />

# DataSmith: Synthesizing Multilingual Instruction-Tuning Data with the Help of External Tools

 [[📄 Paper]([https://aclanthology.org/2026.emnlp-main.440/](https://arxiv.org/abs/2612.04691))] [[🤗 HuggingFace Collection](https://huggingface.co/collections/ljvmiranda921/datasmith)] [[🌐 Website](https://ljvmiranda921.github.io/datasmith/)]

Synthetic data generation has been a popular method as an alternative to collecting multilingual data from native speakers for training language models.
However, this approach relies heavily on the parametric-knowledge of the teacher model, or the model that generates said data.
This means that if the teacher is not trained on a target language, then the output instances will be of low quality.
In this work, we explore how we can nudge the model to use external information (Wikipedia, the Web, some existing grammar books) with the help of tools. 

<p align="center">
<img src="/assets/smith_framework.png" alt="SMITH Framework" width="900" style="display: block; margin: 0 auto;"/>
<br/>
<i>Overview of the SMITH Framework.</i>
</p>

## News

* [2026-12-17] DataSmith is included in my RISE Research Institutes of Sweden Talk, Language AI for the Edge.
* [2026-12-4] Introducing DataSmith, a research on agentic-based multilingual synthetic data generation.

## Setup & Installation

Make sure that you have `uv` in your system (see [download instructions](https://docs.astral.sh/uv/getting-started/installation/)): 

```sh
# Install base dependencies
uv sync
# Install every dependency group at once
uv sync --all-groups
```

If you're in Isambard, make sure to login a GPU node:

```sh
srun --nodes=1 --gpus=1 --pty bash
bash experiments/jobs/isambard_sync.sh
```

### Evaluation environment

Build the eval env on Isambard from a GPU compute node:

```sh
srun --nodes=1 --gpus=1 --pty bash
git submodule update --init external/lm-evaluation-harness
uv venv .venv-eval --python 3.12 && source .venv-eval/bin/activate
uv pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install -U "vllm[flashinfer]==0.15.1" ray[default] --torch-backend=auto --extra-index-url https://wheels.vllm.ai/0.15.1/vllm
uv pip install -e external/lm-evaluation-harness
```

## Usage

### Launching LM servers

The `experiments/launch.py` will automatically launch vLLM servers that serve different purposes: the main generator LM, the multilingual expert, and the translation expert:

```sh
python experiments/launch.py --main_lm kimi --multilingual_lm qwen --translate_lm translategemma
```

The endpoints are then saved in the following files (which needs to be sourced so that it's in the environment):

```sh
source endpoints/main-lm.env          # OPENAI_API_BASE, OPENAI_API_KEY, MAIN_LM_MODEL
source endpoints/multilingual-lm.env  # SMITH_MULTILINGUAL_API_BASE, SMITH_MULTILINGUAL_MODEL
source endpoints/translategemma.env   # SMITH_TRANSLATION_API_BASE, SMITH_TRANSLATION_MODEL
```

#### Fire-and-forget with `--then`

Another approach is to chain the launch of vLLM servers with the actual process.
To do this, you can pass a `--then` command:

```sh
nohup python experiments/launch.py \
    --main_lm qwen --multilingual_lm gemma3 --translate_lm translategemma \
    --then "sbatch --time=04:00:00 --array=5-11 experiments/slurm_submit.isambard experiments/jobs/run_smith.sh" \
    > launch.log 2>&1 &
```

`launch.py` will wait indefinitely for jobs to leave `PENDING`, then waits up to `--timeout` (default 900s) for each server to start serving.
 If any step fails, it will `scancel`s the vLLM jobs it submitted and exits non-zero. The `--then` flag only runs on successful steps.

To cancel the launch script, find its PID with `pgrep -af launch.py` and `kill <pid>`.

### Synthesize data using baseline approaches

Two baselines we compare DataSmith against:

- **Translate** (`scripts/synthesize_with_translate_baseline.py`): machine-translate the English seed conversations turn-by-turn into the target language with TranslateGemma.
- **Teacher** (`scripts/synthesize_with_teacher.py`): prompt the main LM to author a full multi-turn conversation per seed prompt, constrained to structured output.

```sh
# Translate baseline
nohup python experiments/launch.py --translate_lm translategemma \
    --then "sbatch --time=04:00:00 --array=0-10 experiments/slurm_submit.isambard experiments/jobs/run_translate.sh" \
    > launch.log 2>&1 &

# Teacher baseline
nohup python experiments/launch.py --main_lm kimi \
    --then "sbatch --time=04:00:00 --array=0-10 experiments/slurm_submit.isambard experiments/jobs/run_teacher.sh" \
    > launch.log 2>&1 &
```

### Supervised finetuning with LoRA

The script `experiments/jobs/finetune_datasmith.sh` performs a finetune of Gemma-3-12B-IT on the each languages. 

```sh
sbatch --array=0-10 --gpus=2 \
    --output=logs_finetuning/finetune-gpu-%A_%a.log \
    experiments/slurm_submit.isambard experiments/jobs/finetune_datasmith.sh
```

By default, each model is saved at its own branch in the `ljvmiranda921/gsd-sft-dev` HuggingFace repository. 

### Evaluating on multilingual benchmarks

From the **login node**, submit an eval job per revision that matches a keyword (`ours`/`teac`/`trns`):

```sh
python -m scripts.evaluate_model --revision_substring teac --submit_slurm
```

Each job scores the revision on its training language's subsets (Global MMLU, Global PIQA, CulturalBench) and pushes scores and outputs to `ljvmiranda921/gsd-sft-evals`. 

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

| Function | Description |
|----------|-------------|
| `web_search(query, max_results=5)` | General web search. Returns titles, URLs, and short snippets. Use for finding sources and quick factual lookups where a snippet is enough. |
| `web_news_search(query, max_results=5)` | Recent news articles. Returns date, source, title, URL, and snippet. Prefer over `web_search` for time-sensitive information. |
| `web_read_url(url, max_chars=8192)` | Fetch the full readable body of a page (markdown). Use only when you need the actual article text. Do **not** call it if a `web_search` snippet already answers the question. |

### 📚 Wikipedia

This tool allows the agent to retrieve Wikipedia articles.
For this implementation, we use the Wikimedia API via HTTP requests.
Install the `wikipedia` dependency group using the following command:


```sh
uv sync --group wikipedia
```

Functions exposed to the agent:

| Function | Description |
|----------|-------------|
| `wikipedia_search(query, max_results=5)` | Search Wikipedia for articles matching a query. Returns titles and short snippets. The agent is instructed to phrase the `query` in English even when the surrounding dialogue is being generated in another language. |
| `wikipedia_fetch_page(title, max_chars=8192)` | Fetch the full plain-text content of a Wikipedia article. Used after `wikipedia_search` to get the actual article body for grounding; pass the exact title returned by search. |

### 🈷️ Linguistic Tools

Tools for word-level linguistic resources: definitions, morphology, and cross-lingual translation.
Install the `linguistic` dependency group using the following command:

```sh
uv sync --group linguistic
```

Functions exposed to the agent:

| Function | Description |
|----------|-------------|
| `linguistic_wiktionary_lookup(word, lang="English")` | Look up a word on Wiktionary for definitions, part of speech, example sentences, and morphology. Searches English Wiktionary (`en.wiktionary.org`), which has entries for all languages. Set `lang` to the full language name as it appears on Wiktionary (e.g., `"Tagalog"`, `"Swahili"`, `"German"`). |
| `linguistic_translate_word(word, source_lang="eng", target_lang)` | Translate a word using a pre-built bilingual dictionary from [PanLex](https://huggingface.co/datasets/cointegrated/panlex-meanings). Uses ISO 639-3 language codes (e.g., `"eng"`, `"tgl"`, `"swh"`). If the dictionary hasn't been built yet, it will be built automatically in the background on first call. |
| `linguistic_search_grammar(query, lang="tgl", max_results=3)` | Search a pre-indexed grammar reference book for information about the target language. Returns matching passages with page numbers. Use for morphology, syntax, verb conjugation, sentence patterns, etc. Uses BM25 (via [`bm25s`](https://github.com/xhluca/bm25s)) over chunks extracted from a PDF. |
| `linguistic_read_grammar_page(lang="tgl", page)` | Read a specific page from a grammar index. Use after `linguistic_search_grammar` to read surrounding context for a relevant passage. |

#### Pre-building PanLex dictionaries

Dictionaries are built automatically on first use, but you can pre-build them for known target languages:

```sh
# Single language pair
python -m smith.tools.build_dict --source eng --target tgl

# Multiple targets at once
python -m smith.tools.build_dict --source eng --target tgl swh ceb deu ind zsm ilo hil war bcl
```

Built dictionaries are saved to `data/dicts/` and reused across runs.

#### Building the grammar index

Grammar tools require a pre-built index per language. Build it from a PDF:

```sh
python -m smith.utils.build_grammar_index \
    --pdf path/to/tagalog-grammar.pdf \
    --lang tgl \
    --source "Tagalog Structures (Ramos, 1971)"
```

One page = one chunk. Running the command again with another PDF for the same `--lang` appends to the existing index. Built indexes are saved to `data/grammars/{lang}.json`.

### 🤖 Expert LM

Tools that call dedicated expert language models for translation and multilingual consultation.
These require a running vLLM instance. Install the `expert` dependency group:

```sh
uv sync --group expert
```

#### Launching the models

Use the provided launcher scripts to start the models via vLLM Docker:

```sh
# Translation model (default: TranslateGemma 27B on port 8081)
bash smith/utils/launch_translate_lm.sh
```

Then set the env vars so the tools can connect:

```sh
export SMITH_TRANSLATION_MODEL=openai/translategemma
export SMITH_TRANSLATION_API_BASE=http://localhost:8081/v1
```

Functions exposed to the agent

| Function | Description |
|----------|-------------|
| `expert_translate_text(text, source_lang="en", target_lang)` | Translate a passage of text using a dedicated translation model. Uses the TranslateGemma prompt format (`<<<source>>>en<<<target>>>tl<<<text>>>...`). `source_lang` and `target_lang` must be ISO 639-1 Alpha-2 language codes (e.g., `"en"`, `"tl"`, `"sw"`). |
| `expert_consult_multilingual_lm(query, lang="English")` | Ask a strong multilingual LM for help. Use for verifying phrasing, checking grammar, suggesting idioms, or getting a second opinion on generated text. |
| `expert_language_id(text, top_k=1)` | Identify the language of a text passage using [GlotLID](https://github.com/cisnlp/GlotLID). Returns an ISO 639-3 code with script (e.g., `tgl_Latn`, `ceb_Latn`) and confidence score. Use to verify generated text is in the target language. |
