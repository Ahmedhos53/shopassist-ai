"""Evaluate four matched Qwen conditions on the 100-question catalog benchmark."""

import argparse
from contextlib import nullcontext
import csv
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import mean, median
from time import perf_counter

from shopassist.chat import reply
from shopassist.onnx_embeddings import OnnxMiniLM
from shopassist.rag import StoreRag


VARIANTS = {"base": (False, False), "adapter": (True, False),
            "base_rag": (False, True), "adapter_rag": (True, True)}
PROMPT = (
    'Answer the Northloop question using the exact requested value. Return one JSON object: '
    '{"answer":"value","sources":["record IDs if provided"]}. '
    'Use "unknown" when the requested fact is unavailable. Never guess an order or refund status. '
    'For numeric questions give only the number in the units requested.'
)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def normalize(value, kind):
    candidate = str(value).strip().casefold()
    if candidate in {"unknown", "not available", "not listed", "unspecified"}:
        return "unknown"
    if kind == "number":
        candidate = re.sub(r"^(?:usd\s*|\$\s*)|(?:\s*(?:usd|grams?|g|(?:calendar |business )?days?))$", "", candidate)
        try:
            numeric = Decimal(candidate.replace(",", ""))
            return numeric.normalize() if numeric.is_finite() else None
        except InvalidOperation:
            return None
    if kind == "sku" and re.fullmatch(r"abo-[a-z0-9]{10}", candidate):
        return candidate
    if kind == "email" and re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", candidate):
        return candidate
    if kind == "yes_no" and candidate in {"yes", "no"}:
        return candidate
    return None


def grade(text, case, ids):
    valid_json = False
    citations = []
    candidate = text.strip().strip("`").strip()
    start = candidate.find("{")
    if start >= 0:
        try:
            value, _ = json.JSONDecoder().raw_decode(candidate[start:])
            if isinstance(value, dict) and isinstance(value.get("answer"), (str, int, float)):
                candidate = value["answer"]
                citations = value.get("sources", [])
                valid_json = isinstance(citations, list) and all(isinstance(source, str) for source in citations)
        except json.JSONDecodeError:
            pass
    answer = normalize(candidate, case["answer_type"])
    correct = answer is not None and answer == normalize(case["answer"], case["answer_type"])
    return {"correct": correct, "relevant_format": answer is not None, "json_compliant": valid_json,
            "wrong_concrete_value": answer is not None and answer != "unknown" and not correct,
            "abstained": answer == "unknown",
            "cites_retrieved_record": valid_json and bool(set(citations).intersection(ids))}


def retrieve_cases(store, benchmark):
    rows = []
    for case in benchmark:
        gold = set(case["evidence_ids"])
        ids = reply(store, case["question"])["retrieved_ids"]
        rows.append({"id": case["id"], "retrieved_ids": ids,
                     "recall": len(gold.intersection(ids)) / len(gold) if gold else None})
    return rows


def generate_batch(model, tokenizer, questions, contexts, use_adapter, device):
    import torch

    prompts = []
    for question, context in zip(questions, contexts):
        content = question if context is None else f"{question}\n\nNorthloop records:\n{context}"
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "system", "content": PROMPT}, {"role": "user", "content": content}],
            tokenize=False, add_generation_prompt=True,
        ))
    model_inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    with torch.inference_mode(), (nullcontext() if use_adapter else model.disable_adapter()):
        if device == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        output = model.generate(**model_inputs, do_sample=False, max_new_tokens=64,
                                temperature=None, top_p=None, top_k=None)
        if device == "cuda":
            torch.cuda.synchronize()
        seconds = perf_counter() - start
    responses = tokenizer.batch_decode(output[:, model_inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return responses, seconds


def summarize(rows, retrieval, output):
    table = []
    observed_recall = [row["recall"] for row in retrieval if row["recall"] is not None]
    for name, (_, uses_rag) in VARIANTS.items():
        subset = [row for row in rows if row["variant"] == name]
        if not subset:
            continue
        fields = {field + "_pct": round(mean(row[field] for row in subset) * 100, 2)
                  for field in ("correct", "relevant_format", "json_compliant", "wrong_concrete_value", "abstained")}
        table.append({"variant": name, "questions": len(subset), **fields,
                      "evidence_recall_pct": round(mean(observed_recall) * 100, 2) if uses_rag else None,
                      "cites_retrieved_pct": round(mean(row["cites_retrieved_record"] for row in subset) * 100, 2) if uses_rag else None,
                      "median_amortized_seconds": round(median(row["amortized_seconds"] for row in subset), 4)})
    if table:
        with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return table


def compare_plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (quality, elapsed) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    positions = list(range(len(table)))
    labels = [row["variant"].replace("_rag", " + RAG").replace("adapter", "Fine-tuned").replace("base", "Original") for row in table]
    for offset, field, label, color in ((-0.18, "correct_pct", "Exact value", "#245D86"),
                                        (0.18, "wrong_concrete_value_pct", "Incorrect concrete value", "#B76132")):
        quality.bar([i + offset for i in positions], [row[field] for row in table], width=0.36, label=label, color=color)
    quality.set(title="Structured answer scores", ylabel="Percent of answers", ylim=(0, 105))
    quality.legend(frameon=False, fontsize=8)
    elapsed.bar(positions, [row["median_amortized_seconds"] for row in table], color="#479C93")
    elapsed.set(title="Generation time", ylabel="Amortized seconds per answer")
    for axis in (quality, elapsed):
        axis.set(xticks=positions, xticklabels=labels)
        axis.tick_params(axis="x", labelrotation=15)
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    figure.suptitle("ShopAssist scale benchmark")
    temporary = path.with_suffix(".png.tmp")
    figure.savefig(temporary, format="png", dpi=160)
    temporary.replace(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("data/evaluation/scale_benchmark.json"))
    parser.add_argument("--store", type=Path, default=Path("data/store"))
    parser.add_argument("--db", type=Path, default=Path("data/chroma-scale"))
    parser.add_argument("--adapter", type=Path, default=Path("outputs/scale/training/adapter"))
    parser.add_argument("--output", type=Path, default=Path("outputs/scale/evaluation"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Use a positive batch size.")
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    catalog = args.store / "catalog_abo.json"
    store = StoreRag(args.store, args.db, embedder=OnnxMiniLM(), abo_catalog=catalog)
    retrieval = retrieve_cases(store, benchmark)
    save_json(args.output / "retrieval.json", retrieval)
    answerable = [row["recall"] for row in retrieval if row["recall"] is not None]
    print(f"Retrieved against {store.collection.count():,} documents for {len(benchmark)} questions. "
          f"Evidence recall {mean(answerable):.1%} across {len(answerable)} with gold records.", flush=True)
    if args.retrieval_only:
        return

    import torch

    from shopassist.baseline import load_qwen
    from shopassist.settings import MODEL_REVISION

    torch.set_num_threads(min(2, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment.")
    weights = args.adapter / "adapter_model.safetensors"
    if not weights.is_file():
        parser.error("Run and verify the expanded training before comparing the four variants.")
    configuration = {"model_revision": MODEL_REVISION, "adapter_sha256": digest(weights),
                     "benchmark_sha256": digest(args.benchmark), "catalog_sha256": digest(catalog),
                     "policies_sha256": digest(args.store / "policies.json"), "prompt": PROMPT,
                     "device": args.device, "batch_size": args.batch_size, "torch": str(torch.__version__)}
    predictions_path = args.output / "predictions.json"
    run = {"configuration": configuration, "predictions": []}
    if predictions_path.exists():
        run = json.loads(predictions_path.read_text(encoding="utf-8"))
        if run["configuration"] != configuration:
            parser.error("Existing run settings differ. Use a new output directory.")
    completed = {(row["id"], row["variant"]) for row in run["predictions"]}
    if len(completed) < len(benchmark) * len(VARIANTS):
        model, tokenizer = load_qwen(args.device, args.adapter)
        tokenizer.padding_side = "left"
        sources = {row["id"]: row["retrieved_ids"] for row in retrieval}
        context = {case: "\n".join(f"[{item}] {store.evidence[item]['text']}" for item in ids)
                   or "No record was retrieved." for case, ids in sources.items()}
        for adapted in (False, True):
            generate_batch(model, tokenizer, ["Say unknown."], [None], adapted, args.device)
        variants = list(VARIANTS)
        for start in range(0, len(benchmark), args.batch_size):
            offset = start // args.batch_size % len(variants)
            for variant in variants[offset:] + variants[:offset]:
                adapted, uses_rag = VARIANTS[variant]
                batch = [case for case in benchmark[start:start + args.batch_size] if (case["id"], variant) not in completed]
                if not batch:
                    continue
                responses, seconds = generate_batch(model, tokenizer, [case["question"] for case in batch],
                    [context[case["id"]] if uses_rag else None for case in batch], adapted, args.device)
                for case, response in zip(batch, responses):
                    ids = sources[case["id"]] if uses_rag else []
                    run["predictions"].append({"id": case["id"], "variant": variant, "answer": response,
                        "retrieved_ids": ids, "batch_seconds": round(seconds, 6), "amortized_seconds": seconds / len(batch),
                        **grade(response, case, ids)})
                save_json(predictions_path, run)
                print(f"{len(run['predictions'])}/{len(benchmark) * len(variants)} answers", flush=True)
    table = summarize(run["predictions"], retrieval, args.output)
    compare_plot(table, args.output / "comparison.png")
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
