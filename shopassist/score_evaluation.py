"""Summarize reviewed answers and produce Stage 4 tables and figures."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean, median, quantiles

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from shopassist.evaluate import VARIANTS, fingerprint


LABELS = {"base": "Original", "adapter": "Fine-tuned", "base_rag": "Original + RAG", "adapter_rag": "Fine-tuned + RAG"}
REVIEW_FIELDS = ("id", "variant", "answer_sha256", "correctness", "relevance", "hallucination", "notes")
TABLE_FIELDS = ("variant", "answers", "correctness_pct", "relevance_pct", "hallucination_pct",
                "retrieval_recall_pct", "retrieved_citation_pct", "median_seconds", "p95_seconds", "token_limit_hits")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def review_key(row):
    return row["id"], row["variant"]


def score(questions, predictions, reviews):
    expected = {(case, variant) for case in questions for variant in VARIANTS}
    prediction_rows = {review_key(row): row for row in predictions}
    review_rows = {review_key(row): row for row in reviews}
    if (set(prediction_rows) != expected or set(review_rows) != expected
            or len(predictions) != len(expected) or len(reviews) != len(expected)):
        raise ValueError("Each benchmark question needs exactly one prediction and one review per variant.")
    combined = []
    for key, prediction in prediction_rows.items():
        review = review_rows[key]
        if fingerprint(prediction["answer"]) != review["answer_sha256"]:
            raise ValueError(f"Review belongs to a different answer for {key}. Re-review the new prediction.")
        ratings = {name: float(review[name]) for name in ("correctness", "relevance", "hallucination")}
        if any(ratings[name] not in (0, 0.5, 1) for name in ("correctness", "relevance")) or ratings["hallucination"] not in (0, 1):
            raise ValueError(f"Invalid rating for {key}.")
        evidence = set(questions[key[0]]["evidence_ids"])
        recall = (len(evidence.intersection(prediction["retrieved_ids"])) / len(evidence)
                  if evidence and VARIANTS[key[1]][1] else None)
        citations = {source for bracket in re.findall(r"\[([^\[\]]+)\]", prediction["answer"])
                     for source in re.findall(r"\b(?:[A-Z]{2}-\d{3}|policy-[a-z]+)\b", bracket)}
        cites_retrieved = bool(citations.intersection(prediction["retrieved_ids"]))
        combined.append({**prediction, **ratings, "retrieval_recall": recall,
                         "cites_retrieved_source": cites_retrieved, "notes": review["notes"]})

    table = []
    for variant in VARIANTS:
        subset = [row for row in combined if row["variant"] == variant]
        seconds = [row["generation_seconds"] for row in subset]
        recalls = [row["retrieval_recall"] for row in subset if row["retrieval_recall"] is not None]
        table.append({
            "variant": LABELS[variant], "answers": len(subset),
            **{f"{name}_pct": round(100 * mean(row[name] for row in subset), 2)
               for name in ("correctness", "relevance", "hallucination")},
            "retrieval_recall_pct": round(100 * mean(recalls), 2) if recalls else None,
            "retrieved_citation_pct": (round(100 * mean(row["cites_retrieved_source"] for row in subset), 2)
                                       if VARIANTS[variant][1] else None),
            "median_seconds": round(median(seconds), 3),
            "p95_seconds": round(quantiles(seconds, n=100, method="inclusive")[94] if len(seconds) > 1 else seconds[0], 3),
            "token_limit_hits": sum(row["hit_token_limit"] for row in subset),
        })
    return table, combined


def comparison_figure(table, path):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    labels = [row["variant"] for row in table]
    x = list(range(len(labels)))
    quality, hallucination, recall, latency = axes.flat
    quality.bar([i - 0.17 for i in x], [row["correctness_pct"] for row in table], 0.34, label="Correctness", color="#245D86")
    quality.bar([i + 0.17 for i in x], [row["relevance_pct"] for row in table], 0.34, label="Relevance", color="#479C93")
    quality.legend(frameon=False)
    hallucination.bar(x, [row["hallucination_pct"] for row in table], color="#B76132")
    for i, row in enumerate(table):
        value = row["retrieval_recall_pct"]
        if value is None:
            recall.text(i, 5, "N/A", ha="center", color="#555555")
        else:
            recall.bar(i, value, color="#245D86")
    latency.scatter(x, [row["median_seconds"] for row in table], label="Median", color="#245D86")
    latency.scatter(x, [row["p95_seconds"] for row in table], marker="D", label="95th percentile", color="#B76132")
    latency.legend(frameon=False)
    for axis, title in zip(axes.flat, ("Answer quality", "Hallucination rate", "Evidence recall", "Generation time")):
        axis.set(title=title, xticks=x, xticklabels=labels, xlim=(-0.5, len(x) - 0.5))
        axis.tick_params(axis="x", labelrotation=12)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    for axis in (quality, hallucination, recall):
        axis.set(ylim=(0, 105), ylabel="Percent")
    latency.set(ylabel="Seconds per answer", ylim=(0, None))
    fig.suptitle(f"Northloop benchmark · {table[0]['answers']} questions per configuration")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def training_figure(history, path):
    train = [row for row in history if "loss" in row and "step" in row]
    validation = [(row["step"], row["initial_loss"] if "initial_loss" in row else row["eval_loss"])
                  for row in history if "step" in row and ("initial_loss" in row or "eval_loss" in row)]
    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    axis.plot([row["step"] for row in train], [row["loss"] for row in train], "o-", label="Logged training loss", color="#245D86")
    axis.scatter([step for step, _ in validation], [loss for _, loss in validation], marker="D", s=55,
                 label="Bitext validation loss", color="#B76132", zorder=3)
    axis.set(title="QLoRA training and validation loss", xlabel="Optimizer step", ylabel="Completion loss")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("data/evaluation/store_benchmark.json"))
    parser.add_argument("--predictions", type=Path, default=Path("data/evaluation/recorded_predictions.json"))
    parser.add_argument("--reviews", type=Path, default=Path("data/evaluation/judgments.csv"))
    parser.add_argument("--training-history", type=Path, default=Path("data/evaluation/recorded_training_loss.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--review-template", action="store_true", help="Write a blank review CSV for a new run.")
    args = parser.parse_args()
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    run = json.loads(args.predictions.read_text(encoding="utf-8"))
    if fingerprint(benchmark) != run["metadata"]["benchmark_sha256"]:
        parser.error("Predictions were generated against a different benchmark.")
    questions = {case["id"]: case for case in benchmark}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.review_template:
        template = args.output_dir / "judgments_template.csv"
        write_csv(template, (*REVIEW_FIELDS, "question", "reference", "answer"), [
            {"id": row["id"], "variant": row["variant"], "answer_sha256": fingerprint(row["answer"]),
             "question": questions[row["id"]]["question"], "reference": questions[row["id"]]["reference"],
             "answer": row["answer"]} for row in run["predictions"]
        ])
        print(f"Review template: {template}")
        return

    with args.reviews.open(encoding="utf-8-sig", newline="") as stream:
        table, details = score(questions, run["predictions"], list(csv.DictReader(stream)))
    write_csv(args.output_dir / "comparison.csv", TABLE_FIELDS, table)
    (args.output_dir / "scored_answers.json").write_text(json.dumps(details, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    comparison_figure(table, args.output_dir / "comparison.png")
    if args.training_history.is_file():
        history = json.loads(args.training_history.read_text(encoding="utf-8"))
        training_figure(history, args.output_dir / "training_loss.png")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
