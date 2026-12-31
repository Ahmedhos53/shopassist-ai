# University project discussion

## Three-minute demo

1. Open the notebook and show that the Qwen checkpoint revision, Bitext revision, and random seed are pinned. Explain how normalized prompts were deduplicated before the training and validation split.
2. Show the verified QLoRA adapter and the training loss plot. Explain that the adapter changes Qwen's predictions and can be loaded with the original base weights.
3. Run the chat examples. Compare Orbit Quiet 220 and 440, ask for a power bank with at least 15,000 mAh and a budget of no more than $65, and ask about a private refund. Point to the source ID on each answer.
4. Show the four-way comparison and explain why the hosted profile presents sourced records. The strongest exact-answer result in the expanded run came from giving the original model relevant evidence.

## Decisions to explain

- **Why QLoRA?** It trains a small adapter while the main weights remain frozen in four-bit form. The run updated 1,089,536 parameters over 52 optimizer steps on a Tesla T4.
- **Why retrieval after fine-tuning?** Bitext examples teach support language. Current prices, features, and policies come from Northloop's own records. Exact filters enforce numeric constraints before vector ranking.
- **How was leakage controlled?** The 12 Northloop benchmark questions and references are separate from Bitext. All four configurations use the same questions and decoding settings. Only the RAG variants see retrieved store records.
- **What did the evaluation find?** Held-out Bitext loss fell from 1.431 to 1.153. On the fictional store benchmark, original Qwen with RAG scored 54.2% mean correctness and 25.0% hallucination, outperforming fine-tuned Qwen with RAG on those two measures.
- **Where did it fail?** Both benchmark RAG variants confirmed a private refund based on a general policy. The app routes such questions to support and renders policy text from the source. Three of ten answerable benchmark questions missed their required evidence. The benchmark is small and had one reviewer.
- **What changes on free hosting?** The cloud entry point runs MiniLM with ONNX and returns cited catalog and policy answers. Qwen ranking and adapter training run in the local workflow or notebook.

## Expanded study results

The expanded index contains 10,017 records. It combines 10,000 public US English ABO listings with Northloop's original 12 products and five policies. ABO metadata and Northloop demo prices have separate provenance. The laptop GPU run used 11,377 eligible Bitext training examples, 1,263 held-out validation examples, and 712 optimizer steps. Validation loss decreased from 1.378 to 0.800.

The new 100-question benchmark uses typed, structured answers across all four conditions. Original Qwen with RAG achieved 73% exact accuracy and fine-tuned Qwen with RAG achieved 64%. The fine-tuned RAG model also produced fewer parsable but incorrect values and fewer valid answers overall. Explain those two findings together. The 100% evidence recall applies to the 86 questions with labeled evidence, many of which are exact-SKU queries. It does not measure answer quality or general search performance.

[Architecture](architecture.md) · [Frozen benchmark](../data/evaluation/store_benchmark.json) · [Answer-level judgments](../data/evaluation/judgments.csv)
