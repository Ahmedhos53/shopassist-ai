"""Prepare reproducible prompt-completion data from Bitext."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from random import Random
import re
import unicodedata

from huggingface_hub import hf_hub_download

from shopassist.settings import (
    DATASET_FILENAME,
    DATASET_ID,
    DATASET_REVISION,
    SEED,
    VALIDATION_FRACTION,
)


def prompt_key(prompt: str) -> str:
    """Ignore casing, punctuation, and placeholder spacing for deduplication."""
    normalized = unicodedata.normalize("NFKC", prompt).casefold()
    return " ".join(re.findall(r"[^\W_]+", normalized))


def prepare_examples(rows):
    examples_by_intent = defaultdict(list)
    seen_prompts = set()
    discarded = Counter({"invalid": 0, "duplicate_prompt": 0})

    for row in rows:
        prompt = (row["instruction"] or "").strip()
        response = (row["response"] or "").strip()
        intent = (row["intent"] or "").strip()
        category = (row["category"] or "").strip()
        key = prompt_key(prompt)
        if not all((key, response, intent, category)):
            discarded["invalid"] += 1
            continue
        if key in seen_prompts:
            discarded["duplicate_prompt"] += 1
            continue
        seen_prompts.add(key)
        examples_by_intent[intent].append({
            "prompt": [{"role": "user", "content": prompt}],
            "completion": [{"role": "assistant", "content": response}],
            "category": category,
            "intent": intent,
        })

    rng = Random(SEED)
    train, validation = [], []
    for intent, examples in sorted(examples_by_intent.items()):
        if len(examples) < 2:
            raise ValueError(f"Need at least two unique prompts for intent {intent!r}.")
        rng.shuffle(examples)
        validation_count = max(1, round(len(examples) * VALIDATION_FRACTION))
        validation.extend(examples[:validation_count])
        train.extend(examples[validation_count:])

    if not train or not validation:
        raise ValueError("Bitext preparation produced an empty split.")
    rng.shuffle(train)
    rng.shuffle(validation)
    return {"train": train, "validation": validation}, discarded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/prepared"))
    args = parser.parse_args()

    source = hf_hub_download(
        DATASET_ID, DATASET_FILENAME, repo_type="dataset", revision=DATASET_REVISION,
    )
    with Path(source).open(encoding="utf-8-sig", newline="") as stream:
        splits, discarded = prepare_examples(csv.DictReader(stream))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "seed": SEED,
        "target_validation_fraction": VALIDATION_FRACTION,
        "source_rows": sum(len(examples) for examples in splits.values()) + sum(discarded.values()),
        "discarded": dict(discarded),
        "splits": {},
    }
    for split, examples in splits.items():
        path = args.output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for example in examples:
                stream.write(json.dumps(example, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "rows": len(examples),
            "intents": dict(sorted(Counter(row["intent"] for row in examples).items())),
        }
        print(f"{split}: {len(examples):,} rows -> {path}")

    path = args.output_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Manifest: {path}")


if __name__ == "__main__":
    main()
