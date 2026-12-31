# ShopAssist AI

ShopAssist AI is a university e-commerce assistant for the fictional Northloop store. It combines a QLoRA-tuned Qwen model, a structured catalog, MiniLM retrieval, persistent ChromaDB, and a Streamlit interface. The repository includes the four-way evaluation and its reviewed answers.

- [Open the project notebook in Colab](https://colab.research.google.com/github/Ahmedhos53/shopassist-ai/blob/main/notebooks/ShopAssist_AI.ipynb)
- [Download the expanded adapter and measured results](https://github.com/Ahmedhos53/shopassist-ai/releases/tag/v2.0.0). Extract `expanded-study.zip` into `outputs/scale/` to enable the expanded fine-tuned ranking option locally. The [original pilot adapter](https://github.com/Ahmedhos53/shopassist-ai/releases/tag/v1.0.0) remains available.
- [Architecture diagram](docs/architecture.md) and [university discussion notes](docs/project-discussion.md)
- [Stage 5 local chatbot setup](#stage-5--streamlit-chatbot) and [deployment setup](#stage-6--deployment)

## Progress

- [x] 1. Environment, Bitext splits, and baseline
- [x] 2. QLoRA fine-tuning and adapter verification
- [x] 3. Store catalog, policies, ChromaDB, and RAG
- [x] 4. Four-model comparison and measured results
- [x] 5. Streamlit integration
- [ ] 6. Deployment and documentation

## Stage 1 on Windows

Open the repository root in VS Code and run these commands in a PowerShell terminal. Use the Python 3.11 launcher explicitly so the setup works even if `python` on your PATH points to an older version.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m shopassist.prepare_data
.\.venv\Scripts\python.exe -m shopassist.baseline --device cpu --output outputs/baseline.json
```

The first run downloads Bitext and about 3.1 GB of Qwen weights from Hugging Face. The data command prints **21,663 training rows** and **2,409 validation rows** for the pinned input. It creates `train.jsonl`, `validation.jsonl`, and `manifest.json` in `data/prepared/`.

The baseline prints a generated answer to a damaged-package question and writes `outputs/baseline.json` with the model revision, device, token count, and generation time. Use a different question by passing a quoted argument after `shopassist.baseline`. The generation timer excludes model loading and tokenization. Use `--max-new-tokens 32` for a quicker smoke check. The token limit can cut an answer short.

## Stage 1 in Google Colab

Open Colab, choose **File → Upload notebook**, and select [`notebooks/ShopAssist_AI.ipynb`](notebooks/ShopAssist_AI.ipynb). This is the project notebook for all stages. Run the setup cells and the Stage 1 section to prepare Bitext and generate a baseline answer. The notebook contains the source code and dependency pins and reuses Colab's PyTorch build. A GPU is optional for Stage 1.

## Data and baseline design

`shopassist/settings.py` pins the model and dataset revisions and sets seed 42. `shopassist/prepare_data.py` reads the pinned Bitext CSV from Hugging Face Hub. It removes blank rows and repeated normalized prompts before making an approximately 90/10 split within each support intent. The JSONL files contain separate user prompts and assistant completions for supervised fine-tuning. The manifest records the source revision, dropped rows, and intent counts. Some synthetic targets contain placeholders or imply account actions, so review the targets before training.

`shopassist/baseline.py` uses Qwen's chat template and greedy decoding. It generates directly from the user message. Treat the sample response as a runtime check because the model has no access to the fictional store's data at this stage.

The dataset is [Bitext Customer Support, CDLA-Sharing-1.0](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). The base model is [Qwen2.5-1.5B-Instruct, Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).

## Stage 2 on Google Colab

Stage 2 adapts Qwen to customer support replies. QLoRA freezes the original model, loads its linear weights in four-bit NF4, and trains rank-8 adapters on the query and value projections. TRL computes loss on the assistant completion. The train and validation samples come from their respective Stage 1 splits, with a fixed seed and a per-intent cap. The trainer filters out examples with unresolved template fields and examples that would lose part of their completion at the 384-token limit. The store benchmark remains a separate evaluation.

In the same notebook, select **Runtime → Change runtime type → T4 GPU** before running the setup and both stage sections. If changing runtime types restarts Colab, rerun the earlier cells in the GPU session. Expect to see the GPU name, the subset sizes, losses during training, and a generated support reply from the reloaded adapter.

The export cell downloads `shopassist-results.zip`. Extract it into the repository root to recover `outputs/baseline.json`, `outputs/stage2/`, and the Chroma index if Stage 3 ran. Keep the archive because Colab runtime storage is temporary.

The verified Tesla T4 run used 824 training examples and 123 validation examples, with 52 optimizer steps. Mean training loss was **1.262**. On the same held-out examples, validation loss went from **1.431** before training to **1.153** after training. The 4.37 MB adapter contains 1,089,536 trainable weights. Exact results and step-by-step losses are in the exported JSON records.

To generate a reply locally with the saved adapter, run these commands in the existing Windows environment from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip install accelerate==1.12.0 peft==0.18.1
.\.venv\Scripts\python.exe -m shopassist.baseline --device cpu --adapter outputs/stage2/adapter --output outputs/stage2/windows_adapter.json
```

Stage 2 is complete when training has recorded optimizer steps and finite training and validation losses, the exported adapter reloads against the pinned Qwen revision, and enabling it changes the model's predictions. Bitext validation loss measures fit to the held-out support examples. Store answer correctness is measured in Stage 4.

## Stage 3 · Store knowledge and RAG

The Stage 3 section of `notebooks/ShopAssist_AI.ipynb` contains Northloop's 12 fictional products and five policies. On Windows, the same source records are under `data/store/`, the implementation is in `shopassist/rag.py`, and the index persists in `data/chroma/`. The first run downloads the pinned MiniLM weights and indexes the records. The same records and embedding revision reopen the same collection on later runs.

Product names, SKUs, prices, and supported numeric specifications come from the structured catalog. For example, **under $89** excludes $89, while **up to $89** includes it. Product comparisons list each matching product's catalog specs with its citation. The supported numeric fields are battery hours, weight in grams, power in watts, and capacity in mAh. Prices are in USD. A policy response quotes a retrieved store record. For recommendations, Qwen may move one of the eligible retrieved products to the top. Each displayed fact comes from its cited source. When a request has no supported match, the assistant asks for clarification or reports that no match exists.

To run the same checks from the Windows repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
.\.venv\Scripts\python.exe -m shopassist.rag --retrieval-only 'Wireless headphones up to $89 with at least 40 hours of battery' 'Compare HP-220 and Orbit Quiet 440' 'What are the returns and refund policies?'
.\.venv\Scripts\python.exe -m shopassist.rag --adapter outputs/stage2/adapter 'Recommend headphones for blocking out noise on a commute under $150'
```

Expect `HP-220` for the first question, `HP-220` and `HP-440` for the comparison, and `policy-returns` and `policy-refunds` for the policy question. Each JSON response contains the answer, cited sources, and retrieved IDs. Stage 3 is complete when the persisted index reopens, exact filters enforce catalog constraints, the assistant cites retrieved records, and unsupported queries produce a response without invented store facts.

## Evaluation protocol

Use Bitext validation for training loss and checkpoint selection. Create an independent, store-specific benchmark once the catalog and policies are available. Write reference answers and required evidence IDs from those sources. Include recommendations with budgets, exact specs and prices, comparisons, policies, complaints, and cases where the store cannot answer. Freeze the benchmark before scoring. Use separate development questions when tuning prompts or retrieval.

Run the same benchmark across original Qwen and adapted Qwen, each with and without RAG. Match the hardware, generation settings, and base model precision across the four runs. Change adapter use and retrieval context according to the experiment.

| Metric | Scoring rule |
| --- | --- |
| Answer correctness | Score each answer 0, 0.5, or 1 for incorrect, partially correct, or complete against required facts and constraints. Correctly expressing uncertainty earns full credit on unanswerable cases. |
| Response relevance | Score each answer 0, 0.5, or 1 for off topic, partly addresses the request, or directly addresses it. |
| Hallucination rate | Percentage of answers containing at least one unsupported or contradicted store fact or claim that an unavailable action was completed. |
| Retrieval accuracy | Report recall@k over required evidence IDs for answerable RAG cases. Also check whether cited IDs support the claims they accompany. |
| Generation time | Measure wall-clock generation in seconds after warm-up, excluding loading and retrieval. Report median and p95. |
| Training and validation loss | Record loss by training step for the adapter run. |

## Stage 4 · Comparative experiments

The held-out benchmark in `data/evaluation/store_benchmark.json` contains 12 Northloop questions across recommendations, product facts, comparisons, policies, complaints, and missing information. References and expected source IDs are used for scoring. The models see only the question and common instructions, plus the records returned by Stage 3 in the RAG conditions. Qwen generates an answer in all four conditions. The evaluator uses one loaded model and toggles the adapter, keeps greedy decoding and the token limit fixed, and rotates the run order per question. It times only generation after warm-up. Retrieved source recall is averaged over answerable questions with expected source IDs, with up to three sources in typical catalog searches and additional records for explicit multi-policy questions. Recall is unavailable for the two conditions without retrieval.

The reviewed predictions, per-answer judgments, frozen benchmark, and training loss history are in `data/evaluation/`. The judgments use the rubric above. One reviewer rated the answers, so the scores describe this small benchmark. The comparison uses the model output as generated, including any answers that reached the token limit. The review file binds every judgment to the exact answer it rated. Retrieved citation rate measures how often a RAG answer names at least one retrieved source ID in brackets.

From the repository root, regenerate the report and figures from the recorded outputs:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
.\.venv\Scripts\python.exe -m shopassist.score_evaluation
```

The reports appear in `outputs/evaluation/`. To run a new experiment locally, use `python -m shopassist.evaluate --output outputs/evaluation/new_predictions.json` with the project Python and the saved Stage 2 adapter. Generate a blank review sheet with `python -m shopassist.score_evaluation --review-template --predictions outputs/evaluation/new_predictions.json`. Score your completed sheet by passing it as `--reviews` together with the new `--predictions` path. The same workflow is in the Stage 4 section of `notebooks/ShopAssist_AI.ipynb`.

On the recorded Windows CPU run, original Qwen with RAG had the highest mean correctness (54.17%) and lowest hallucination rate (25.00%). Fine-tuned Qwen with RAG scored 50.00% correctness and 41.67% hallucination. Both RAG variants retrieved the required evidence on seven of ten answerable questions. Neither variant retrieved the right evidence for the budget-plus-capacity recommendation, the shipping subtotal question, or the incorrect-delivery complaint. Both RAG variants incorrectly confirmed a private refund after receiving only the general refund policy. These failures are recorded in the answer-level judgments.

## Stage 5 · Streamlit chatbot

The Stage 5 section of `notebooks/ShopAssist_AI.ipynb` contains the full interface, theme, and a runnable Streamlit smoke check. To open the interactive app on Windows, run this from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv\Scripts\python.exe -m streamlit run shopassist/app.py --server.address 127.0.0.1
```

Open [the local chatbot](http://127.0.0.1:8501). Try **Compare headphones** for a cited specification table, **Shipping costs** for a policy answer, or type a question. The sidebar starts a new conversation and changes recommendation ranking. **Catalog search** defaults to vector order for quicker local use. Select **Qwen** to load the original model for ranking. **Fine-tuned Qwen** uses the expanded adapter from `outputs/scale/training/adapter/` when present, with the Stage 2 adapter in `outputs/stage2/adapter/` available as a fallback. The first Qwen ranking request can take longer while weights load.

The app uses Stage 3's sourced rendering. Qwen only ranks eligible product records. Stage 5 adds separate private-order routing, handles wording such as “no more than,” and keeps a shipping question with a subtotal on the policy path. The recorded Stage 4 scores use the earlier routing and generation protocol. A short budget follow-up can reuse the previous product category when the category is clear.

Stage 5 is complete when the chat accepts typed questions and starter prompts, preserves history within a session, resets cleanly, displays sources and comparisons, and refuses to confirm private order activity. The app runs locally during this stage.

## Stage 6 · Deployment

The Community Cloud build uses the same Streamlit interface, catalog filters, store policies, and Chroma retrieval. It loads the pinned MiniLM encoder with ONNX Runtime on CPU. The notebook and local app provide the Qwen and LoRA workflows, including training, all four evaluation conditions, and recommendation ranking.

Deploy from GitHub on [Streamlit Community Cloud](https://share.streamlit.io/) using branch `main` and entry point `deploy/streamlit_app.py`. The host reads `deploy/requirements.txt`. Python 3.12 is the tested Linux version. The app builds the index from `data/store/` on first use and downloads the public MiniLM files. [Community Cloud dependency setup](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

To run the hosted profile locally, install `deploy/requirements.txt` and run `python -m streamlit run deploy/streamlit_app.py`. It does not require an adapter or API credentials. For the original and fine-tuned Qwen ranking modes, use the Stage 5 local entry point.

### CPU deployment measurements

The following Windows measurements use models already present in the Hugging Face cache and a fresh Chroma index. Query time is the median of five catalog and policy checks. RSS is sampled after those checks and excludes the Streamlit browser.

| MiniLM export | Load and index | Median query | RSS | Checks |
| --- | ---: | ---: | ---: | ---: |
| ONNX FP32 | 1.606 s | 13.1 ms | 257.6 MiB | 5/5 |
| ONNX AVX2 INT8 | 1.089 s | 9.0 ms | 179.6 MiB | 5/5 |

The hosted profile uses FP32 ONNX to avoid assuming an AVX2 instruction set for the hosted build. The 1.5B Qwen local ranking process was observed using about 3.6 GB of resident memory in Stage 5, and the Windows RAG generation medians were 27.0–29.2 seconds in Stage 4. Those are separate measurements from the five ONNX queries above.

A clean Linux Python 3.12 container with two CPUs and a 1.5 GiB memory limit passed the hosted Streamlit checks for comparison, private refunds, and a budget-plus-capacity recommendation. The app test process peaked at about 431 MiB RSS. See the [release assets](https://github.com/Ahmedhos53/shopassist-ai/releases/tag/v1.0.0) for the benchmark table, charts, and adapter bundle.

### Project discussion

[Architecture diagram](docs/architecture.md) · [University discussion notes](docs/project-discussion.md)

## Expanded study

The scale-study version adds 10,000 public Amazon Berkeley Objects listings alongside Northloop's original 12 products and five policies. The import selects English US-domain records, samples deterministically across product categories, and keeps upstream IDs. Any listed price on an imported product is a **fictional demo price**. See the [ABO attribution and license](docs/abo-attribution.md) and the [import manifest](data/store/catalog_abo_manifest.json).

The separate [100-question benchmark](data/evaluation/scale_benchmark.json) covers price, weight, comparisons, budget recommendations, policies, missing listings, and private status requests. It uses a structured answer format so scores can be reproduced across 400 responses. It reports exact-value accuracy, valid answer format, incorrect concrete values, abstentions, evidence recall, citation rate, and batch-amortized generation time. These measures describe the new structured test and should be interpreted alongside the original free-text study. Model inputs never include benchmark answers or expected source IDs.

The same notebook contains the import, index build, training, and evaluation commands. The expanded QLoRA run used all **11,377 eligible Bitext training examples** after deduplication, placeholder filtering, and a 256-token limit. The RTX 3050 run used **712 optimizer steps** and took 2 hours 29 minutes including final evaluation. Loss on **1,263 held-out Bitext examples** went from **1.378 to 0.800**. The exported adapter was reloaded and verified before answering the 100-question store benchmark.

The expanded catalog has 10,000 ABO rows, plus 12 original products and five policies. A fresh process reopened all 10,017 indexed records. The retrieval-only run found the required records on all 86 answerable questions with labeled evidence. This test includes many exact-SKU lookups and does not measure model answer accuracy; see [retrieval records](data/evaluation/recorded_scale_retrieval.json).

| Configuration | Exact answer | Valid answer type | Incorrect concrete answer | Median batch time per answer |
| --- | ---: | ---: | ---: | ---: |
| Original Qwen | 10% | 85% | 75% | 0.886 s |
| Fine-tuned Qwen | 3% | 60% | 57% | 1.439 s |
| Original Qwen + RAG | 73% | 93% | 20% | 0.734 s |
| Fine-tuned Qwen + RAG | 64% | 68% | 4% | 1.366 s |

Original Qwen with RAG had the highest exact-answer score. The 4% rate for fine-tuned Qwen with RAG counts incorrect answers that could be parsed as a concrete value. Its lower valid-answer rate matters when comparing the two RAG variants. The benchmark contains many exact catalog lookups, and these figures are separate from the original 12-question free-text evaluation. [Scale predictions](data/evaluation/recorded_scale_predictions.json) · [Extended report and figures](https://github.com/Ahmedhos53/shopassist-ai/releases/tag/v2.0.0)

To deploy the expanded app, sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and choose repository `Ahmedhos53/shopassist-ai`, branch `main`, entry point `deploy/streamlit_app.py`, and Python 3.12. The app uses the [prebuilt Chroma snapshot](https://github.com/Ahmedhos53/shopassist-ai/releases/tag/v2.0.0-catalog-preview) when its checksum and catalog revision match. It can rebuild from the public catalog if the snapshot is unavailable.

## Stage 1 completion checks

- The Windows virtual environment passes `pip check`.
- Both Bitext splits are nonempty, cover every retained intent, and share no normalized prompts. Running preparation again produces the same splits.
- The pinned Qwen checkpoint produces a nonempty response and writes its metadata.
- The notebook prepares the same splits and runs Qwen inference with the pinned shared dependencies in Colab.
