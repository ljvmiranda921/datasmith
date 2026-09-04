import argparse
import random
from pathlib import Path

ALL_LANGUAGES = ["Arabic", "German", "French", "Spanish", "Japanese", "Czech", "Indonesian", "Tagalog", "Cebuano", "Swahili", "Yoruba"]  # fmt: skip

ADJECTIVES = [
    'admiring', 'adoring', 'agitated', 'amazing', 'angry', 'awesome', 'backstabbing', 'berserk',
    'big', 'boring', 'clever', 'cocky', 'compassionate', 'condescending', 'cranky', 'desperate',
    'determined', 'distracted', 'dreamy', 'drunk', 'ecstatic', 'elated', 'elegant', 'evil',
    'fervent', 'focused', 'furious', 'gigantic', 'gloomy', 'goofy', 'grave', 'happy', 'high',
    'hopeful', 'hungry', 'insane', 'jolly', 'jovial', 'kickass', 'lonely', 'loving', 'mad',
    'modest', 'naughty', 'nauseous', 'nostalgic', 'pedantic', 'pensive', 'prickly', 'reverent',
    'romantic', 'sad', 'serene', 'sharp', 'sick', 'silly', 'sleepy', 'small', 'stoic',
    'stupefied', 'suspicious', 'tender', 'thirsty', 'tiny', 'trusting'
]  # fmt: skip

SCIENTISTS = [
    'albattani', 'allen', 'almeida', 'archimedes', 'ardinghelli', 'aryabhata', 'austin',
    'babbage', 'banach', 'bardeen', 'bartik', 'bassi', 'bell', 'bhabha', 'bhaskara',
    'blackwell', 'bohr', 'booth', 'borg', 'bose', 'boyd', 'brahmagupta', 'brattain', 'brown',
    'carson', 'chandrasekhar', 'colden', 'cori', 'cray', 'curie', 'darwin', 'davinci',
    'dijkstra', 'dubinsky', 'easley', 'einstein', 'elion', 'engelbart', 'euclid', 'euler',
    'fermat', 'fermi', 'feynman', 'franklin', 'galileo', 'gates', 'goldberg', 'goldstine',
    'goodall', 'hamilton', 'hawking', 'heisenberg', 'heyrovsky', 'hodgkin', 'hoover', 'hopper',
    'hugle', 'hypatia', 'jang', 'jennings', 'jepsen', 'joliot', 'jones', 'kalam', 'kare',
    'keller', 'khorana', 'kilby', 'kirch', 'knuth', 'kowalevski', 'lalande', 'lamarr', 'leakey',
    'leavitt', 'lichterman', 'liskov', 'lovelace', 'lumiere', 'mahavira', 'mayer', 'mccarthy',
    'mcclintock', 'mclean', 'mcnulty', 'meitner', 'meninsky', 'mestorf', 'mirzakhani', 'morse',
    'newton', 'nobel', 'noether', 'northcutt', 'noyce', 'panini', 'pare', 'pasteur', 'payne',
    'perlman', 'pike', 'poincare', 'poitras', 'ptolemy', 'raman', 'ramanujan', 'ride',
    'ritchie', 'roentgen', 'rosalind', 'saha', 'sammet', 'shaw', 'shockley', 'sinoussi',
    'snyder', 'spence', 'stallman', 'swanson', 'swartz', 'swirles', 'tesla', 'thompson',
    'torvalds', 'turing', 'varahamihira', 'visvesvaraya', 'wescoff', 'williams', 'wilson',
    'wing', 'wozniak', 'wright', 'yalow', 'yonath'
]  # fmt: skip


def get_args():
    # fmt: off
    parser = argparse.ArgumentParser(description="Generate unique Docker-style annotator IDs (adjective_scientist) per language.")
    parser.add_argument("--languages", nargs="+", default=ALL_LANGUAGES, help="Languages to assign IDs for.")
    parser.add_argument("--annotators_per_language", type=int, default=2, help="Distinct IDs to mint per language.")
    parser.add_argument("--seed", type=int, default=None, help="Seed for reproducible IDs.")
    parser.add_argument("--output_path", type=Path, default=None, help="Optional TSV to write (language, slot, annotator_id).")
    # fmt: on
    return parser.parse_args()


def main():
    args = get_args()
    rng = random.Random(args.seed)
    total = len(args.languages) * args.annotators_per_language
    ids = mint_unique_ids(total, rng)
    rows = []
    for language in args.languages:
        for slot in range(1, args.annotators_per_language + 1):
            rows.append((language, slot, ids.pop()))
    for language, slot, annotator_id in rows:
        print(f"{language}\t{slot}\t{annotator_id}")
    if args.output_path:
        args.output_path.write_text("\n".join(f"{l}\t{s}\t{a}" for l, s, a in rows) + "\n")
        print(f"Wrote {args.output_path}")


def mint_unique_ids(n: int, rng: random.Random) -> list[str]:
    names: set[str] = set()
    while len(names) < n:
        names.add(f"{rng.choice(ADJECTIVES)}_{rng.choice(SCIENTISTS)}")
    return list(names)


if __name__ == "__main__":
    main()
