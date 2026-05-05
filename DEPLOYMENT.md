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

Scripts are in [experiments/](experiments/):

| Script | Purpose |
| --- | --- |
| [experiments/isambard_serve_vllm_single.sh](experiments/isambard_serve_vllm_single.sh) | Generic single-node, 4-GPU vLLM serve for any HF model |
| [experiments/isambard_launch_translate_lm.sh](experiments/isambard_launch_translate_lm.sh) | Translation expert (TranslateGemma 27B by default) |
| [experiments/isambard_launch_multilingual_lm.sh](experiments/isambard_launch_multilingual_lm.sh) | Multilingual expert (Gemma 3 27B by default) |

Submit:

```sh
sbatch experiments/isambard_serve_vllm_single.sh <hf-model> [served-name] [port]
sbatch experiments/isambard_launch_translate_lm.sh
sbatch experiments/isambard_launch_multilingual_lm.sh
```

Once the job is running, get the node hostname from the Slurm output (`$HOSTNAME-hsn0`) and set the env vars from your client:

```sh
export OPENAI_API_BASE=http://<node-hostname>:8000/v1
export OPENAI_API_KEY=dummy
# or for the experts:
export SMITH_TRANSLATION_API_BASE=http://<node-hostname>:8081/v1
export SMITH_MULTILINGUAL_API_BASE=http://<node-hostname>:8082/v1
```

vLLM is in [experiments/vllm_serve_config.yaml](experiments/vllm_serve_config.yaml).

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
