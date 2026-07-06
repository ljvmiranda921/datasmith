---
title: Human Evaluation of LLM-Generated Conversations
emoji: 📝
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.44.0
app_file: app.py
pinned: false
---

# Human Evaluation of LLM-generated Conversations

This repository contains all the deployment details for the annotation UI.
The files are vendored from the [original repository](https://github.com/ljvmiranda921/grounding-synthetic-data), to sync the inputs, please run `./sync.sh` before pushing.


## Configuration

Set as Space **Variables**, plus `HF_TOKEN` as a **Secret** with write access to the output repo:

- `OUTPUT_REPO`: private dataset containing all the outputs.
- `COMPLETION_PREFIX`: completion-code prefix. Each language's code is `PREFIX + ISO3` (e.g. `DSMITH` -> `DSMITHyor`). Set each Prolific study's completion code to match.
- `LANGUAGES`: comma-separated languages to load, e.g. `Yoruba,Swahili,Cebuano`.
- `ANNOTATORS_PER_COMPARISON` (optional, default `2`): target number of distinct annotators per comparison. Each session serves the least-covered comparisons first until every one reaches this count.
- `MIN_MINUTES` / `MIN_COMPARISONS` (optional, default `20` / `15`): the Finish button unlocks after either threshold.
- `HF_TOKEN`: write token for `OUTPUT_REPO` (Secret).

Each Prolific study points at `https://ljvmiranda921-datasmith-human-eval.hf.space/?language=Yoruba`. You set the `?language=` per study. The participant types their Prolific ID into the app on the welcome screen, so no Prolific-injected URL parameters are required.

## Deploy

From the project root, refresh the vendored files and upload this folder to the Space:

```bash
./annotation/spaces/human_eval/sync.sh
huggingface-cli upload ljvmiranda921/datasmith-human-eval annotation/spaces/human_eval . --repo-type=space
```

