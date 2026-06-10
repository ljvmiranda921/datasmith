"""Format CulturalBench into standard MCQ format."""

import re
from collections import defaultdict

from datasets import Dataset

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


def format_to_mcq(dataset: Dataset, country: str) -> Dataset:
    """Format CulturalBench questions to MCQ (per country)"""
    question: dict[int, list] = defaultdict(list)
    for row in dataset:
        if row["country"] == country:
            question[row["question_idx"]].append(row)

    docs = []
    for rows in question.values():
        choices = [row["prompt_option"] for row in rows]
        gold = next(idx for idx, row in enumerate(rows) if row["answer"])
        docs.append(
            {
                "question": rows[0]["prompt_question"],
                "choices": choices,
                "gold": gold,
            }
        )
    return Dataset.from_list(docs)


for country in COUNTRIES:
    slug = re.sub(r"[^a-z0-9]+", "_", country.lower()).strip("_")
    globals()[f"process_{slug}"] = (
        lambda c: lambda dataset: format_to_mcq(dataset, country=c)
    )(country)
