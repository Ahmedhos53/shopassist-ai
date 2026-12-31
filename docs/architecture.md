# ShopAssist AI architecture

```mermaid
flowchart TB
    Bitext["Pinned Bitext dataset"] --> Prep["Normalize, deduplicate, split"]
    Prep --> Train["Colab T4 · QLoRA with TRL"]
    Base["Pinned Qwen2.5-1.5B-Instruct"] --> Train
    Train --> Adapter["Verified PEFT adapter + loss history"]
    Catalog["Northloop catalog and policies"] --> Embed["MiniLM embeddings"]
    Embed --> DB["Persistent ChromaDB"]
    Chat["Streamlit chat"] --> Route["Route private cases and apply exact filters"]
    Catalog --> Route
    Route --> Fetch["Retrieve eligible store records"]
    DB --> Fetch
    Fetch --> View["Render store facts, comparison tables and source IDs"]
    Fetch --> Rank["Optional local Qwen ranking"]
    Base --> Rank
    Adapter --> Rank
    Rank --> View
    View --> Chat
    ABO["Public ABO listing metadata"] --> Import["Normalize, deduplicate, and assign labeled demo prices"]
    Import --> Catalog
    Heldout["Independent Northloop benchmark"] --> Eval["Four conditions · adapter and RAG toggled"]
    Base --> Eval
    Adapter --> Eval
    Fetch --> Eval
    Eval --> Report["Reviewed predictions, metrics and charts"]
```

## Runtime profiles

| Profile | Embedding and retrieval | Answer behavior |
| --- | --- | --- |
| Notebook and local app | PyTorch MiniLM and persistent ChromaDB | Cited store records with optional original or fine-tuned Qwen recommendation ranking |
| Community Cloud entry point | ONNX MiniLM and a separate persistent Chroma collection | Cited store records, exact catalog filters, policy answers, and private-order routing |
| Four-way experiment | Stage 4 retrieval over the same fictional store | Greedy Qwen generation with the adapter and retrieved evidence toggled independently |

The hosted build rebuilds its index from the checked-in store records if the host replaces its filesystem. It uses public model files and requires no API keys. The app has no connection to order records or payments.

The expanded profile keeps the original store fixtures, adds selected ABO records, and writes to its own Chroma directory. It serializes index creation across processes. The hosted profile can restore a checksum-verified snapshot for the matching catalog. Expanded experiments use a frozen 100-question structured benchmark and a separate adapter trained on the full eligible Bitext split. The original pilot preserves its own benchmark and reviewed results.
