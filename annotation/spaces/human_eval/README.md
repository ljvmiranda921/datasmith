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

One Space serves every language; the participant's language comes from a `language` URL
parameter, and each language is a separate Prolific study with its own completion code.

## Configuration

Set as Space **Variables**, plus `HF_TOKEN` as a **Secret** with write access to the output
repo:

| Name | Example | Notes |
|---|---|---|
| `OUTPUT_REPO` | `ljvmiranda921/gsd-humaneval-annotations` | Private dataset judgments are committed to (config per language). |
| `COMPLETION_CODES` | `Yoruba=C1A2,Swahili=D3B4` | Per-language Prolific completion codes; also defines which languages load. |
| `INPUT_DATASET` | `ljvmiranda921/gsd-humaneval-instances` | Optional; default shown. |
| `MIN_MINUTES` / `MIN_COMPARISONS` | `20` / `15` | Optional; Finish unlocks after either. |
| `HF_TOKEN` (secret) | `hf_...` | Write token for `OUTPUT_REPO`. |

Each Prolific study points at `https://<user>-<space>.hf.space/?language=Yoruba` — Prolific
appends `PROLIFIC_PID`, `STUDY_ID`, `SESSION_ID`. The completion code is never in the URL; the
app looks it up by language and reveals it only at Finish.

## Deploy

From the project root, refresh the vendored files and upload this folder to the Space:

```bash
./annotation/spaces/human_eval/sync.sh
huggingface-cli upload <user>/<space-name> annotation/spaces/human_eval . --repo-type=space
```

Create the Space once first (`sdk: gradio`) and set the variables/secret above in its Settings.

