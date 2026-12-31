"""Train, save, and reload a QLoRA adapter on the prepared Bitext splits."""

import argparse
from collections import Counter, defaultdict
import gc
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer

from shopassist.settings import DATASET_ID, DATASET_REVISION, MODEL_ID, MODEL_REVISION, SEED


SUPPORT_INTENTS = (
    "check_refund_policy",
    "complaint",
    "contact_customer_service",
    "contact_human_agent",
    "delivery_options",
    "delivery_period",
    "get_refund",
)
SMOKE_PROMPT = "My order arrived with a cracked screen. How should I report the problem?"


def sample_split(path, tokenizer, max_length, per_intent, all_intents=False):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not all_intents and row["intent"] not in SUPPORT_INTENTS:
                continue
            messages = row["prompt"] + row["completion"]
            if any("{{" in message["content"] or "}}" in message["content"] for message in messages):
                continue
            token_ids = tokenizer.apply_chat_template(messages, tokenize=True)
            if len(token_ids) <= max_length:
                grouped[row["intent"]].append(row)

    rng = Random(SEED)
    rows = []
    for intent in (sorted(grouped) if all_intents else SUPPORT_INTENTS):
        candidates = grouped[intent]
        if not candidates:
            raise ValueError(f"{path.name} has no eligible examples for {intent}.")
        rows.extend(candidates if all_intents else rng.sample(candidates, min(per_intent, len(candidates))))
    if not rows:
        raise ValueError(f"{path} has no eligible examples.")
    rng.shuffle(rows)
    counts = dict(sorted(Counter(row["intent"] for row in rows).items()))
    return Dataset.from_list([{"prompt": row["prompt"], "completion": row["completion"]} for row in rows]), counts


def load_quantized_model(dtype):
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, quantization_config=quantization,
        dtype=dtype, device_map={"": 0}, attn_implementation="sdpa", use_safetensors=True,
    )


@torch.inference_mode()
def verify_adapter(path, dtype):
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = PeftModel.from_pretrained(load_quantized_model(dtype), path).eval()
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": SMOKE_PROMPT}],
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(model.device)
    adapted_logits = model(**inputs).logits[0, -1].float()
    with model.disable_adapter():
        base_logits = model(**inputs).logits[0, -1].float()
    logits_delta = (adapted_logits - base_logits).abs().max().item()
    if not math.isfinite(logits_delta) or logits_delta <= 0:
        raise RuntimeError("The reloaded adapter did not change the base model logits.")

    output = model.generate(
        **inputs, max_new_tokens=96, do_sample=False, temperature=None, top_p=None, top_k=None,
    )
    answer = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
    if not answer:
        raise RuntimeError("The reloaded adapter generated an empty response.")
    return {"prompt": SMOKE_PROMPT, "answer": answer, "max_next_token_logit_delta": logits_delta}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage2"))
    parser.add_argument("--train-per-intent", type=int, default=128)
    parser.add_argument("--validation-per-intent", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--all-eligible", action="store_true", help="Use all eligible records across all intents.")
    parser.add_argument("--count-only", action="store_true", help="Report eligible rows without loading model weights.")
    parser.add_argument("--resume", type=Path, help="Continue the same run from a saved Trainer checkpoint.")
    parser.add_argument("--cuda-memory-fraction", type=float, help="Cap PyTorch's CUDA allocator on a shared GPU.")
    args = parser.parse_args()
    if min(args.train_per_intent, args.validation_per_intent, args.batch_size, args.gradient_accumulation) < 1:
        parser.error("Example counts, batch size, and gradient accumulation must be positive.")
    if args.max_length < 1:
        parser.error("The token limit must be positive.")
    if args.cuda_memory_fraction is not None and not 0 < args.cuda_memory_fraction <= 1:
        parser.error("The CUDA memory fraction must be greater than zero and at most one.")
    if not args.count_only and not torch.cuda.is_available():
        parser.error("QLoRA training needs a CUDA PyTorch runtime with an NVIDIA GPU.")
    if not args.count_only and args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["revision"] != DATASET_REVISION or manifest["dataset"] != DATASET_ID:
        parser.error("Regenerate the Bitext splits using shopassist.prepare_data.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(SEED)
    max_length = args.max_length
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    train, train_counts = sample_split(args.data_dir / "train.jsonl", tokenizer, max_length, args.train_per_intent, args.all_eligible)
    validation, validation_counts = sample_split(
        args.data_dir / "validation.jsonl", tokenizer, max_length, args.validation_per_intent, args.all_eligible,
    )
    if args.count_only:
        print(json.dumps({"train": len(train), "validation": len(validation), "train_intents": train_counts}, indent=2))
        return
    use_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if use_bf16 else torch.float16
    gpu = torch.cuda.get_device_name(0)
    print(f"CUDA: {gpu} | {dtype} | {len(train):,} train | {len(validation):,} validation", flush=True)

    model = prepare_model_for_kbit_training(load_quantized_model(dtype), use_gradient_checkpointing=False)
    model.config.use_cache = False
    adapter_config = LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM",
        revision=MODEL_REVISION,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train,
        eval_dataset=validation,
        peft_config=adapter_config,
        args=SFTConfig(
            output_dir=str(args.output_dir / "trainer"),
            max_length=max_length,
            completion_only_loss=True,
            eos_token="<|im_end|>",
            num_train_epochs=1,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            learning_rate=2e-4,
            warmup_ratio=0.05,
            optim="adamw_torch",
            bf16=use_bf16,
            fp16=not use_bf16,
            eval_strategy="epoch",
            logging_steps=20 if args.all_eligible else 4,
            save_strategy="steps" if args.all_eligible else "no",
            save_steps=100,
            save_total_limit=2,
            report_to="none",
            disable_tqdm=True,
            seed=SEED,
            data_seed=SEED,
        ),
    )
    trainer.model.print_trainable_parameters()
    initial_path = args.output_dir / "initial_validation.json"
    if args.resume:
        initial_loss = json.loads(initial_path.read_text(encoding="utf-8"))["initial_loss"]
    else:
        initial_loss = trainer.evaluate(metric_key_prefix="initial")["initial_loss"]
        write_json(initial_path, {"initial_loss": initial_loss})
    started = perf_counter()
    train_result = trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    training_seconds = perf_counter() - started
    final_eval = next(row for row in reversed(trainer.state.log_history) if "eval_loss" in row)
    losses = (initial_loss, final_eval["eval_loss"], train_result.training_loss)
    if train_result.global_step < 1 or not all(math.isfinite(loss) for loss in losses):
        raise RuntimeError("Training finished without valid optimization steps and loss values.")

    adapter_path = args.output_dir / "adapter"
    trainer.model.save_pretrained(adapter_path, safe_serialization=True)
    tokenizer.save_pretrained(adapter_path)
    history = trainer.state.log_history
    if not any("initial_loss" in row for row in history):
        history = [{"step": 0, "initial_loss": initial_loss}, *history]
    write_json(args.output_dir / "loss_history.json", history)
    summary = {
        "model": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset_revision": DATASET_REVISION,
        "seed": SEED,
        "gpu": gpu,
        "torch_version": str(torch.__version__),
        "compute_dtype": str(dtype),
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_intents": train_counts,
        "validation_intents": validation_counts,
        "all_eligible": args.all_eligible,
        "max_length": max_length,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "optimizer_steps": train_result.global_step,
        "trainable_parameters": trainer.model.get_nb_trainable_parameters()[0],
        "training_seconds": round(training_seconds, 3),
        "initial_validation_loss": initial_loss,
        "final_validation_loss": final_eval["eval_loss"],
        "training_loss": train_result.training_loss,
    }
    write_json(args.output_dir / "training_summary.json", summary)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    verification = verify_adapter(adapter_path, dtype)
    write_json(args.output_dir / "adapter_verification.json", verification)
    print(json.dumps({**summary, "adapter_verification": verification}, indent=2), flush=True)


if __name__ == "__main__":
    main()
