# Annotation UIs

## Scoring reference trajectories for the LLM judge 

Read each agent trajectory (research phase + generated dialogue) and score it on a rubric.

```bash
python -m annotation.gradio_score_trajectories annotate \
    --input_dataset ljvmiranda921/gsd-smith-Yoruba \
    --output data/reference_trajectories.jsonl \
    --hf_output_repo_id <you>/gsd-smith-scores \
    --limit 50
```

Here, the annotations are written locally to `--output` and pushed to `--hf_output_repo_id` every
`--save_every` saves. 


## Scoring LLM-generated instances

Human evaluation experiment that compares DataSmith-generated conversations against baselines.

```bash
python -m annotation.gradio_human_evaluation \
    --language Yoruba \
    --completion_code TEST123 \
    --output_repo <you>/gsd-humaneval-annotations-dev \
    --limit 20
```

Then open `http://localhost:7860/?PROLIFIC_PID=testpid&STUDY_ID=s&SESSION_ID=sess` 
