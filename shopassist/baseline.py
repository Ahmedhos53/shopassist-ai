"""Run Qwen on one support prompt with an optional saved LoRA adapter."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from shopassist.settings import MODEL_ID, MODEL_REVISION, SEED

DEFAULT_PROMPT = "My package arrived damaged. What should I do next?"


def load_qwen(device, adapter=None):
    if adapter:
        if not (adapter / "adapter_config.json").is_file():
            raise ValueError(f"No adapter_config.json in {adapter}.")
        from peft import PeftConfig, PeftModel

        config = PeftConfig.from_pretrained(adapter)
        if config.base_model_name_or_path != MODEL_ID or config.revision != MODEL_REVISION:
            raise ValueError("The adapter must use the pinned ShopAssist base model revision.")

    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=dtype, use_safetensors=True,
    ).to(device).eval()
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", nargs="?", default=DEFAULT_PROMPT)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--adapter", type=Path, help="Local directory containing a trained ShopAssist adapter.")
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1:
        parser.error("Provide a nonempty prompt and a positive token limit.")

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in the current PyTorch environment.")
    set_seed(SEED)
    dtype = torch.float16 if device == "cuda" else torch.bfloat16
    print(f"Loading {MODEL_ID} on {device} ({dtype})", file=sys.stderr)
    try:
        model, tokenizer = load_qwen(device, args.adapter)
    except ValueError as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        if error.name != "peft":
            raise
        parser.error("Install PEFT for adapter inference: python -m pip install peft==0.18.1.")

    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    if device == "cuda":
        torch.cuda.synchronize()
    generation_seconds = perf_counter() - started

    new_tokens = output[0, inputs.input_ids.shape[-1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("Qwen generated an empty response.")
    record = {
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "seed": SEED,
        "device": device,
        "dtype": str(dtype),
        "torch_version": str(torch.__version__),
        "adapter": str(args.adapter) if args.adapter else None,
        "prompt": args.prompt,
        "answer": answer,
        "max_new_tokens": args.max_new_tokens,
        "generated_tokens": len(new_tokens),
        "generation_seconds": round(generation_seconds, 3),
    }
    result = json.dumps(record, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
