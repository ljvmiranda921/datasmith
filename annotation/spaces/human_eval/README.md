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
- `COMPLETION_PREFIX`: completion-code prefix; each language's code is `PREFIX + ISO3` (e.g. `DSMITH` -> `DSMITHyor`). Set each Prolific study's completion code to match.
- `LANGUAGES`: comma-separated languages to load, e.g. `Yoruba,Swahili,Cebuano`.
- `HF_TOKEN`: write token for `OUTPUT_REPO` (Secret).

Each Prolific study points at `https://ljvmiranda921-datasmith-human-eval.hf.space/?language=Yoruba` — Prolific
appends `PROLIFIC_PID`, `STUDY_ID`, `SESSION_ID`. 

## Deploy

From the project root, refresh the vendored files and upload this folder to the Space:

```bash
./annotation/spaces/human_eval/sync.sh
huggingface-cli upload ljvmiranda921/datasmith-human-eval annotation/spaces/human_eval . --repo-type=space
```

