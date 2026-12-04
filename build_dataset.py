"""Build the training data and optionally publish it on the Hugging Face Hub.

Three sources, each giving correct texts paired with incorrect versions of the same text:
  1. DaLAJ-GED (SuperLim 2.0): real learner sentences with one error each, plus their corrections.
  2. Swedish Wikipedia: clean sentences, corrupted with 1 to 6 rule-based errors (see corrupt.py).
  3. The toy training set from the starter code (data/train.jsonl), plus extra corrupted copies of its good texts.

Score targets follow the toy data: about 0.95 for correct text, about 0.4 with one error,
0.2 with two, 0.1 with three and 0.05 for heavily broken text.

Usage:
    python build_dataset.py                 # writes data/built/{train,validation}.jsonl
    python build_dataset.py --push          # also uploads to <your-hf-user>/swedish-grammaticality-data
"""

import argparse
import json
import random
import re
from pathlib import Path

from corrupt import corrupt

SEED = 0
GOOD_SCORE = 0.95
ERROR_SCORES = {1: 0.4, 2: 0.2, 3: 0.1}  # more errors -> lower score
HEAVY_SCORE = 0.05                         # 4 or more errors
DALAJ_REPO = "sbx/superlim-2"
DALAJ_REVISION = "1b998c272be50352e967bd8b45d28fe145e9064e"  # pinned for reproducibility
WIKI_DATASET, WIKI_CONFIG = "wikimedia/wikipedia", "20231101.sv"

# Wikipedia has many bot-written stub articles about species and places; skip their boilerplate.
BOILERPLATE = re.compile(r"beskrevs av|Catalogue of Life|ingår i släktet|ingår i familjen|underarter|"
                         r"Enligt svensk indelning|[Kk]oordinater|Källor|Externa länkar|\d{3,}\s*(?:m|km)\b")


def detokenize(s: str) -> str:
    """DaLAJ text is tokenized ('till Sverige .'); restore normal spacing."""
    s = re.sub(r"\s+([.,!?;:%)\]»”])", r"\1", s)
    s = re.sub(r"([(\[«“])\s+", r"\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()


def score_for(n_errors: int) -> float:
    return GOOD_SCORE if n_errors == 0 else ERROR_SCORES.get(n_errors, HEAVY_SCORE)


def sample_n_errors(rng: random.Random) -> int:
    return rng.choices([1, 2, 3, rng.randint(4, 6)], weights=[0.5, 0.25, 0.15, 0.10])[0]


def row(text, n_errors, source, errors, group):
    return {"text": text, "score": score_for(n_errors), "label": "good" if n_errors == 0 else "poor",
            "source": source, "errors": ", ".join(errors), "group": group}


def pair(text, rng, source, group):
    """A clean text and one corrupted copy of it."""
    rows = [row(text, 0, source, [], group)]
    bad, applied = corrupt(text, sample_n_errors(rng), rng)
    if bad:
        rows.append(row(bad, len(applied), source, applied, group))
    return rows


def load_dalaj(split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(DALAJ_REPO, f"data/dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl",
                           repo_type="dataset", revision=DALAJ_REVISION)
    rows, seen = [], set()
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        text = detokenize(r["sentence"])
        if text in seen:
            continue
        seen.add(text)
        correct = r["label"] == "correct"
        error = "" if correct else f"dalaj:{(r.get('meta') or {}).get('error_label', '?')}"
        rows.append(row(text, 0 if correct else 1, "dalaj-ged", [error] if error else [], f"dalaj-{split}-{len(rows)}"))
    return rows


def wiki_units(n_units: int, rng: random.Random) -> list[tuple[str, str]]:
    """(article id, text) units of 1-3 consecutive clean sentences from Swedish Wikipedia."""
    from datasets import load_dataset
    units = []
    for article in load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True):
        for para in article["text"].split("\n"):
            sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÅÄÖ])", para.strip())
                     if 25 <= len(s) <= 220 and s[0].isupper() and s[-1] in ".!?"
                     and not BOILERPLATE.search(s) and not re.search(r"[|=\[\]{}<>#*]", s)]
            i = 0
            while i < len(sents):
                k = rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0]
                units.append((article["id"], " ".join(sents[i:i + k])))
                i += k
        if len(units) >= n_units:
            return units[:n_units]
    return units


def build(n_wiki: int, val_fraction: float, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    train, val = load_dalaj("train"), load_dalaj("dev")
    print(f"DaLAJ-GED: {len(train)} train, {len(val)} validation")

    for article_id, text in wiki_units(n_wiki, rng):
        # split by article so that no article contributes to both train and validation
        target = val if random.Random(f"{seed}-{article_id}").random() < val_fraction else train
        target += pair(text, rng, "wikipedia-synthetic", f"wiki-{article_id}-{len(target)}")

    toy = [json.loads(line) for line in open("data/train.jsonl", encoding="utf-8")]
    for r in toy:
        train.append(row(r["text"], 0 if r["label"] == "good" else 1, "toy", [r["error"] or ""], f"toy-{r['group']}"))
        train[-1]["score"] = r["score"]  # keep the original graded score
        if r["label"] == "good":
            for _ in range(3):
                train += pair(r["text"], rng, "toy-synthetic", f"toy-{r['group']}")[1:]

    rng.shuffle(train)
    rng.shuffle(val)
    return {"train": train, "validation": val}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-wiki", type=int, default=30000, help="number of Wikipedia text units to corrupt")
    parser.add_argument("--val-fraction", type=float, default=0.03)
    parser.add_argument("--out", default="data/built")
    parser.add_argument("--push", action="store_true", help="upload to the Hugging Face Hub")
    parser.add_argument("--hub-name", default="swedish-grammaticality-data")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    splits = build(args.n_wiki, args.val_fraction, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        n_good = sum(r["label"] == "good" for r in rows)
        print(f"{name}: {len(rows)} rows ({n_good} good, {len(rows) - n_good} poor) -> {out / name}.jsonl")

    if args.push:
        from datasets import Dataset, DatasetDict
        from huggingface_hub import whoami
        repo_id = f"{whoami()['name']}/{args.hub_name}"
        DatasetDict({k: Dataset.from_list(v) for k, v in splits.items()}).push_to_hub(repo_id)
        print(f"\nDataset published: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    main()
