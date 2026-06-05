# Deployment

## Background

Two independent connections need configuring:

| Connection | Used by | Env vars |
| --- | --- | --- |
| Main agent | [smith/agent.py](smith/agent.py) via `litellm.acompletion` | `OPENAI_API_BASE`, `OPENAI_API_KEY` (+ `--model` CLI arg) |
| `expert_translate_text` | [smith/tools/expert.py:14](smith/tools/expert.py#L14) | `SMITH_TRANSLATION_MODEL`, `SMITH_TRANSLATION_API_BASE` |
| `expert_consult_multilingual_lm` | [smith/tools/expert.py:98](smith/tools/expert.py#L98) | `SMITH_MULTILINGUAL_MODEL`, `SMITH_MULTILINGUAL_API_BASE` |

> [!NOTE]
> LiteLLM appends `/chat/completions` to whatever `*_API_BASE` you give. Always pass the path up to and including `/v1`, never a path that already ends in `/chat/completions` or `/responses`.

---

## 1. Azure Foundry

Foundry projects expose an OpenAI-compatible v1 API at:

```
https://<resource>.services.ai.azure.com/api/projects/<project>/openai/v1
```

```sh
export OPENAI_API_BASE="https://<resource>.services.ai.azure.com/api/projects/<project>/openai/v1"
export OPENAI_API_KEY="<foundry-project-key>"
```

Then run:

```sh
python -m smith.generate_full_trajectory --model openai/<deployment-name> ...
```

The value after `openai/` must be the **deployment name** you set in Foundry.
For the experts, point them at any Foundry deployment that fits the role:

```sh
export SMITH_TRANSLATION_MODEL="openai/<translation-deployment>"
export SMITH_TRANSLATION_API_BASE="$OPENAI_API_BASE"

export SMITH_MULTILINGUAL_MODEL="openai/<multilingual-deployment>"
export SMITH_MULTILINGUAL_API_BASE="$OPENAI_API_BASE"
```

Caveats:

- The Foundry v1 API does **not** take an `?api-version=...` query param. Don't use LiteLLM's `azure/` provider prefix; it will append one and break the request.
- Reasoning (`reasoning=True` in [smith/agent.py:43](smith/agent.py#L43)) only works on o-series / GPT-5 reasoning deployments.

## 2. vLLM on Isambard (Slurm)

Recommended path: [experiments/launch.py](experiments/launch.py) orchestrates the roles you select, sbatches the right serve scripts, waits for each to come up, and writes role-correct endpoint files under `endpoints/`.

```sh
python experiments/launch.py --main_lm qwen --multilingual_lm kimi --translate_lm translategemma
# any combination of {qwen, gemma3, kimi} for main/multilingual; add --translate_lm translategemma for the translate endpoint
```

After it returns, source the endpoint files from any node:

```sh
source endpoints/main-lm.env          # OPENAI_API_BASE, OPENAI_API_KEY, MAIN_LM_MODEL
source endpoints/multilingual-lm.env  # SMITH_MULTILINGUAL_API_BASE, SMITH_MULTILINGUAL_MODEL (+ OPENAI_API_KEY if Azure)
source endpoints/translategemma.env   # SMITH_TRANSLATION_API_BASE, SMITH_TRANSLATION_MODEL
```

The underlying serve scripts (also runnable directly via `sbatch` if you want manual control):

| Script | Purpose |
| --- | --- |
| [experiments/launch/isambard_fcalling.sh](experiments/launch/isambard_fcalling.sh) | Main agent (Qwen3-32B), reasoning + Hermes tool parser, port 8000 |
| [experiments/launch/isambard_translate_lm.sh](experiments/launch/isambard_translate_lm.sh) | Translation expert (TranslateGemma 27B), port 8081 |
| [experiments/launch/isambard_multilingual_lm.sh](experiments/launch/isambard_multilingual_lm.sh) | Multilingual expert (Gemma 3 27B), port 8082 |

For Azure-hosted multilingual (e.g. Kimi-K2.5) without `launch.py`, use the drop-in:

```sh
bash experiments/launch/isambard_azure.sh
source endpoints/multilingual-lm.env
```

vLLM defaults are in [experiments/vllm_serve_config.yaml](experiments/vllm_serve_config.yaml).

## 3. llama.cpp (local)

Used for the dev loop and for testing.

```sh
huggingface-cli download unsloth/functiongemma-270m-it-GGUF \
    --include "functiongemma-270m-it-Q4_K_M.gguf" --local-dir models
llama-server --model models/functiongemma-270m-it-Q4_K_M.gguf \
    --port 8080 --n-gpu-layers 99 --jinja --ctx-size 8192
```

Connect:

```sh
export OPENAI_API_BASE=http://localhost:8080/v1
export OPENAI_API_KEY=dummy
python -m smith.generate_full_trajectory --model "local/generator-model" ...
```

The model name passed via `--model` is mostly cosmetic — llama.cpp serves whatever GGUF was loaded. Any string works.

Caveats:

- `--jinja` is required for tool-call templating.
- The agent strips `reasoning_content` and `provider_specific_fields` before re-feeding messages ([smith/agent.py:53-57](smith/agent.py#L53-L57)) specifically because llama.cpp's Jinja template chokes on them.
