"""Run the four matched Qwen experiments against a frozen store benchmark."""

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import platform
from time import perf_counter

import torch

from shopassist.baseline import load_qwen
from shopassist.rag import StoreRag
from shopassist.settings import MODEL_ID, MODEL_REVISION


VARIANTS = {
    "base": (False, False),
    "adapter": (True, False),
    "base_rag": (False, True),
    "adapter_rag": (True, True),
}
SYSTEM_PROMPT = (
    "You are Northloop's shopping assistant. Answer the exact question in up to 35 words. "
    "Use any supplied records and cite their IDs in brackets. If facts are unavailable, say so. "
    "Never guess store facts, confirm private order status, or claim you completed an action."
)


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@torch.inference_mode()
def generate(model, tokenizer, question, context, use_adapter, device, limit):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]
    if context is not None:
        messages[1]["content"] += f"\n\nNorthloop records:\n{context}"
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
    ).to(device)
    with nullcontext() if use_adapter else model.disable_adapter():
        if device == "cuda":
            torch.cuda.synchronize()
        started = perf_counter()
        output = model.generate(
            **inputs, max_new_tokens=limit, do_sample=False, temperature=None, top_p=None, top_k=None,
        )
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = perf_counter() - started
    tokens = output[0, inputs.input_ids.shape[-1]:]
    return {
        "answer": tokenizer.decode(tokens, skip_special_tokens=True).strip(),
        "generation_seconds": round(elapsed, 4),
        "generated_tokens": len(tokens),
        "hit_token_limit": len(tokens) == limit,
    }


def write_predictions(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=Path("data/evaluation/store_benchmark.json"))
    parser.add_argument("--adapter", type=Path, default=Path("outputs/stage2/adapter"))
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation/predictions.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    args = parser.parse_args()
    if min(args.threads, args.max_new_tokens) < 1:
        parser.error("Thread count and token limit must be positive.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    torch.set_num_threads(args.threads)

    questions = json.loads(args.benchmark.read_text(encoding="utf-8"))
    if not questions or len({case["id"] for case in questions}) != len(questions):
        parser.error("The benchmark must have unique question IDs.")
    store = StoreRag(Path("data/store"), Path("data/chroma"))
    weights = args.adapter / "adapter_model.safetensors"
    if not weights.is_file():
        parser.error(f"No trained adapter weights at {weights}.")
    metadata = {
        "benchmark_sha256": fingerprint(questions), "store_sha256": fingerprint(store.evidence),
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "adapter_sha256": sha256(weights.read_bytes()).hexdigest(),
        "device": args.device,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else (platform.processor() or platform.machine()),
        "torch_version": str(torch.__version__),
        "torch_threads": args.threads, "max_new_tokens": args.max_new_tokens,
        "dtype": "float16" if args.device == "cuda" else "bfloat16",
        "system_prompt": SYSTEM_PROMPT, "do_sample": False,
    }
    run = {"metadata": metadata, "predictions": []}
    if args.output.exists():
        run = json.loads(args.output.read_text(encoding="utf-8"))
        if run["metadata"] != metadata:
            parser.error("The existing run has different settings or inputs. Choose a new --output path.")
    completed = {(row["id"], row["variant"]) for row in run["predictions"]}
    if len(completed) == len(questions) * len(VARIANTS):
        print(f"Complete run already saved to {args.output}.")
        return

    model, tokenizer = load_qwen(args.device, args.adapter)
    for use_adapter in (False, True):
        generate(model, tokenizer, "Introduce yourself briefly.", None, use_adapter, args.device, 4)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    names = list(VARIANTS)
    for index, case in enumerate(questions):
        question = case["question"]
        retrieved_ids = store.answer(question)["retrieved_ids"]
        context = "\n".join(f"[{item}] {store.evidence[item]['text']}" for item in retrieved_ids)
        context = context or "No matching record was retrieved."
        offset = index % len(names)
        for name in names[offset:] + names[:offset]:
            if (case["id"], name) in completed:
                continue
            use_adapter, use_rag = VARIANTS[name]
            answer = generate(model, tokenizer, question, context if use_rag else None,
                              use_adapter, args.device, args.max_new_tokens)
            row = {"id": case["id"], "variant": name, "retrieved_ids": retrieved_ids if use_rag else [], **answer}
            run["predictions"].append(row)
            write_predictions(args.output, run)
            print(f"{len(run['predictions']):02d}/{len(questions) * len(VARIANTS)} "
                  f"{case['id']} {name} ({answer['generation_seconds']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
