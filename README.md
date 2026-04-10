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

## Tool Explanation


### Web


