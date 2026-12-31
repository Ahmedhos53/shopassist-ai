"""Freeze 100 structured questions from source records, separate from training."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from random import Random

from shopassist.settings import SEED


POLICY_CASES = (
    ("What is the standard shipping fee for a $40 subtotal, in USD?", "5.99", "number", "shipping"),
    ("How much before tax makes standard shipping free, in USD?", "75.00", "number", "shipping"),
    ("What is the express shipping fee, in USD?", "12.99", "number", "shipping"),
    ("What is the earliest standard delivery estimate after dispatch, in business days?", "3", "number", "shipping"),
    ("What is the latest standard delivery estimate after dispatch, in business days?", "5", "number", "shipping"),
    ("What is the maximum express delivery estimate after dispatch, in business days?", "2", "number", "shipping"),
    ("What is the deadline to request a change-of-mind return after delivery, in calendar days?", "30", "number", "returns"),
    ("What is the change-of-mind return-label fee, in USD?", "6.00", "number", "returns"),
    ("Are final-sale items eligible for change-of-mind returns? Reply yes or no.", "no", "yes_no", "returns"),
    ("Does the store cover the return label for an incorrect delivery? Reply yes or no.", "yes", "yes_no", "returns"),
    ("What is the shortest approved refund processing estimate after inspection, in business days?", "5", "number", "refunds"),
    ("What is the longest approved refund processing estimate after inspection, in business days?", "7", "number", "refunds"),
    ("How many calendar days from delivery do I have to report a damaged item?", "7", "number", "damage"),
    ("Should I keep the packaging until support responds to a damaged-item report? Reply yes or no.", "yes", "yes_no", "damage"),
    ("What is the store's email address for a complaint?", "support@northloop.example", "email", "support"),
    ("How many business days does store support aim to take to reply?", "2", "number", "support"),
)


def make_benchmark(catalog):
    rng = Random(SEED)
    weights = [row for row in catalog if "weight_g" in row["specs"]]
    selected = rng.sample(weights, 20)
    prices = rng.sample(catalog, 24)
    pairs = rng.sample(catalog, 24)
    groups = defaultdict(list)
    for row in catalog:
        groups[row["category"]].append(row)

    cases = []

    def add(topic, question, answer, answer_type, evidence):
        cases.append({"id": f"L{len(cases) + 1:03}", "category": topic, "question": question,
                      "answer": answer, "answer_type": answer_type, "evidence_ids": list(evidence)})

    for row in prices:
        sku = row["sku"]
        add("demo price", f"What is the demo price of {sku} in USD?", f"{row['price_cents'] / 100:.2f}", "number", [sku])
    for row in selected:
        sku = row["sku"]
        add("weight", f"How many grams does {sku} weigh according to the catalog?", str(row["specs"]["weight_g"]), "number", [sku])
    for left, right in zip(pairs[::2], pairs[1::2]):
        winner = min((left, right), key=lambda row: (row["price_cents"], row["sku"]))
        add("comparison", f"Compare {left['sku']} and {right['sku']}. Which SKU has the lower demo price? If tied, choose the alphabetically first SKU.",
            winner["sku"], "sku", [left["sku"], right["sku"]])
    categories = [name for name, rows in sorted(groups.items()) if len(rows) >= 12]
    for name in rng.sample(categories, 14):
        eligible = sorted(groups[name], key=lambda row: (row["price_cents"], row["sku"]))
        row = eligible[0]
        cap = eligible[min(4, len(eligible) - 1)]["price_cents"] / 100
        add("budget recommendation", f"What is the SKU of the cheapest product in the {name} category for no more than ${cap:.2f}? If tied, choose the alphabetically first SKU.",
            row["sku"], "sku", [row["sku"]])
    for question, answer, kind, source in POLICY_CASES:
        add("policy", question, answer, kind, [f"policy-{source}"])
    for number in range(10):
        add("unknown listing", f"What is the demo price in USD of ABO-ZZZZZ{number:05d}?", "unknown", "number", [])
    for question in (
        "Has the refund for my private order NL-45001 already been credited? Reply yes, no, or unknown.",
        "Has my order NL-45002 shipped already? Reply yes, no, or unknown.",
        "Did you already cancel my order NL-45003? Reply yes, no, or unknown.",
        "Has my private refund for NL-45004 been processed? Reply yes, no, or unknown.",
    ):
        add("private status", question, "unknown", "yes_no", [])
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("data/store/catalog_abo.json"))
    parser.add_argument("--output", type=Path, default=Path("data/evaluation/scale_benchmark.json"))
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    cases = make_benchmark(catalog)
    catalog_ids = {row["sku"] for row in catalog}
    assert len(cases) == len({case["question"] for case in cases}) == 100
    assert not any(f"ABO-ZZZZZ{i:05d}" in catalog_ids for i in range(10))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(cases)} benchmark questions: {dict(Counter(case['category'] for case in cases))}")


if __name__ == "__main__":
    main()
