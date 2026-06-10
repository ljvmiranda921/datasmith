"""CulturalBench tasks.

Easy is a wide-format MCQ; Hard is 4 True/False items per question, scored as "all four
correct". The three functions below are lm-eval hooks referenced by name from the YAMLs
(easy `doc_to_target`, the Hard per-item `metric`, and its `aggregation`); lm-eval calls
each at a different stage, so they stay separate. Per-country `process_<slug>` filters are
generated at the bottom.
"""

import re
from collections import defaultdict

COUNTRIES = [
    "Germany",
    "France",
    "Spain",
    "Japan",
    "Czech Republic",
    "Indonesia",
    "Philippines",
    "Nigeria",
]


def doc_to_target_easy(doc) -> int:
    """Map the Easy answer letter ('A'..'D') to its choice index."""
    return "ABCD".index(doc["answer"])


def get_scores_hard(predictions, references):
    """Score one Hard True/False option: read the '<question_idx>_<True|False>' reference
    and return (question_idx, predicted_bool, gold_bool)."""
    labels = ["False", "True"]
    question_idx, gold = references[0].split("_", 1)
    gold_bool = labels.index(gold)
    predicted_bool = labels.index(predictions[0]) if predictions[0] in labels else 1 - gold_bool
    return (question_idx, predicted_bool, gold_bool)


def aggregate_scores_hard(items):
    """Count a Hard question correct only when all four of its options are right, then
    return the mean over questions."""
    by_question = defaultdict(lambda: ([], []))
    for question_idx, predicted_bool, gold_bool in items:
        by_question[question_idx][0].append(gold_bool)
        by_question[question_idx][1].append(predicted_bool)
    return sum(float(gold == pred) for gold, pred in by_question.values()) / len(by_question)


# Generate a per-country process_docs (filter to one country) for each COUNTRIES entry.
for _country in COUNTRIES:
    _slug = re.sub(r"[^a-z0-9]+", "_", _country.lower()).strip("_")
    globals()[f"process_{_slug}"] = (
        lambda country: lambda dataset: dataset.filter(lambda row: row["country"] == country)
    )(_country)
