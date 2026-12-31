"""Retrieve Northloop's store evidence and render answers with source IDs."""

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re

import chromadb
from filelock import FileLock


EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SIMILARITY_FLOOR = 0.45
PRODUCT_TYPES = {
    "headphones": r"headphones?|headsets?",
    "keyboards": r"keyboards?",
    "speakers": r"speakers?",
    "power banks": r"power\s*banks?|portable chargers?",
}
POLICY_TOPICS = {
    "damage": r"damaged?|cracked?|broken|defective|wrong (?:item|order)|incorrect (?:item|order)",
    "shipping": r"shipp(?:ing|ed)|deliver(?:ed|y)|dispatch|tracking|arrive|arrival|parcel|get(?:s)? here",
    "returns": r"return(?:s|ing|ed)?|send (?:it|this|my order) back|final.sale",
    "refunds": r"refund(?:s|ed)?|reimburse(?:ment|d)?|money back",
    "support": r"complain(?:t|ts)?|human|support|customer service|representative",
}
FEATURES = {
    "noise cancellation": r"noise cancel(?:l?ing|l?ation)|anc|block(?:ing)? out noise",
    "water resistant": r"water.resistan(?:t|ce)",
    "wireless": r"wireless",
    "wired": r"wired",
    "mechanical": r"mechanical",
    "compact": r"compact",
    "portable": r"portable",
    "usb-c": r"usb[ -]?c",
    "backlit": r"backlit|backlighting",
    "multipoint": r"multipoint",
    "microphone": r"microphone|mic",
}
SPEC_LABELS = {"battery_hours": ("Battery life", "hours"), "weight_g": ("Weight", "g"),
               "power_w": ("Power", "W"), "capacity_mah": ("Capacity", "mAh")}
COMPARISONS = ("at least", "at most", "up to", "less than", "more than", "under", "over", "below", "above", "exactly")
OPERATOR = "|".join(COMPARISONS)
MONEY = r"(?:usd\s*|\$\s*)?([0-9]+(?:\.[0-9]{1,2})?)(?:\s*(?:usd|dollars?))?"
SPEC_UNITS = {"battery_hours": r"hours?|hrs?", "weight_g": r"grams?|g", "power_w": r"watts?|w", "capacity_mah": r"mah"}


def matches(pattern, value):
    return re.search(rf"\b(?:{pattern})\b", value, re.IGNORECASE)


def meets(value, operator, threshold):
    if value is None:
        return False
    if operator == "exactly":
        return value == threshold
    if operator == "at least":
        return value >= threshold
    if operator in ("at most", "up to"):
        return value <= threshold
    if operator in ("more than", "over", "above"):
        return value > threshold
    return value < threshold


def cents(amount):
    return int(Decimal(amount) * 100)


def product_constraints(question):
    budget = []
    unit_suffix = rf"\s*(?:{'|'.join(SPEC_UNITS.values())})\b"
    price_range = re.search(rf"\bbetween\s+{MONEY}\s+and\s+{MONEY}(?!\d|\.\d)", question)
    if price_range and not re.match(unit_suffix, question[price_range.end():]):
        lower, upper = map(cents, price_range.groups())
        budget.extend((("at least", lower), ("at most", upper)))
    for match in re.finditer(rf"\b({OPERATOR}|within|budget(?:\s+of)?)\s*:?\s+{MONEY}(?!\d|\.\d)", question):
        if not re.match(unit_suffix, question[match.end():]):
            operator, amount = match.groups()
            budget.append(("at most" if operator.startswith("budget") or operator == "within" else operator, cents(amount)))
    if not budget:
        stated_price = re.search(r"(?:\$\s*|\busd\s+)(\d+(?:\.\d{1,2})?)(?!\d|\.\d)", question)
        if stated_price:
            budget.append(("at most", cents(stated_price[1])))

    specs = []
    for field, unit in SPEC_UNITS.items():
        for operator, number in re.findall(rf"\b(?:({OPERATOR})\s+)?(\d+)\s*(?:{unit})\b", question):
            specs.append((field, operator or "at least", int(number)))
    return budget, specs


def describe_product(row):
    specs = [f"{SPEC_LABELS[key][0]}: {value} {SPEC_LABELS[key][1]}" for key, value in row["specs"].items()]
    if row.get("demo_price"):
        facts = [row["description"], *specs, *row["features"]]
        return (f"{row['name']} ({row['sku']}) — demo price ${row['price_cents'] / 100:.2f} USD. "
                + "; ".join(fact.rstrip(".") for fact in facts) + ".")
    return (
        f"{row['name']} ({row['sku']}) — ${row['price_cents'] / 100:.2f} USD. "
        f"{row['description']} {'; '.join(specs)}. Features: {', '.join(row['features'])}."
    )


class MiniLM:
    def __init__(self):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION)
        self.model = AutoModel.from_pretrained(EMBEDDER, revision=EMBEDDER_REVISION, use_safetensors=True).eval()

    def __call__(self, texts):
        import torch

        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
        with torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1).to(tokens.dtype)
            pooled = (tokens * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            return torch.nn.functional.normalize(pooled, dim=1).tolist()


class StoreRag:
    def __init__(self, store_dir, db_dir, embedder=None, abo_catalog=None):
        products = json.loads((store_dir / "catalog.json").read_text(encoding="utf-8"))
        self.original_products = {row["sku"]: row for row in products}
        if abo_catalog is not None:
            products += json.loads(abo_catalog.read_text(encoding="utf-8"))
        policies = json.loads((store_dir / "policies.json").read_text(encoding="utf-8"))
        self.products = {row["sku"]: row for row in products}
        if len(products) != len(self.products):
            raise ValueError("Catalog contains duplicate product IDs.")
        self.category_aliases = dict(PRODUCT_TYPES)
        self.titles = defaultdict(list)
        for row in products:
            if row.get("dataset") == "ABO":
                category = row["category"]
                if category not in self.category_aliases:
                    self.category_aliases[category] = re.escape(category) + ("" if category.endswith("s") else "s?")
                words = tuple(re.findall(r"\w+", row["name"].casefold()))
                if len(words) >= 3:
                    self.titles[words].append(row["sku"])
        self.title_lengths = sorted({len(words) for words in self.titles}, reverse=True)
        self.evidence = {
            **{row["sku"]: {"kind": "product", "title": row["name"], "text": describe_product(row)} for row in products},
            **{f"policy-{row['id']}": {"kind": "policy", "title": row["title"], "text": row["text"]} for row in policies},
        }
        embedding_version = getattr(embedder, "index_version", EMBEDDER_REVISION)
        fingerprint = sha256(json.dumps([embedding_version, self.evidence], sort_keys=True).encode()).hexdigest()[:16]
        self.embedder = MiniLM() if embedder is None else embedder
        db_dir.mkdir(parents=True, exist_ok=True)
        with FileLock(str(db_dir / ".shopassist-build.lock")):
            client = chromadb.PersistentClient(path=str(db_dir))
            self.collection = client.get_or_create_collection(
                name=f"northloop-{fingerprint}", embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
            )
            if self.collection.count() != len(self.evidence):
                indexed = set(self.collection.get(include=[])["ids"])
                missing = [item for item in self.evidence if item not in indexed]
                for start in range(0, len(missing), 64):
                    ids = missing[start:start + 64]
                    docs = [f"{self.evidence[item]['title']}. {self.evidence[item]['text']}" for item in ids]
                    self.collection.upsert(ids=ids, documents=docs, embeddings=self.embedder(docs))

    def named_products(self, text):
        known = [sku for sku, row in self.original_products.items()
                 if matches(re.escape(sku), text) or matches(re.escape(row["name"]), text)]
        known.extend(item.upper() for item in re.findall(r"\babo-[a-z0-9]{10}\b", text)
                     if item.upper() in self.products)
        tokens = tuple(re.findall(r"\w+", text))
        for length in self.title_lengths:
            for start in range(len(tokens) - length + 1):
                known.extend(self.titles.get(tokens[start:start + length], ()))
        return list(dict.fromkeys(known))

    def retrieve(self, question, allowed, limit=3):
        if not allowed:
            return []
        results = self.collection.query(
            query_embeddings=self.embedder([question]), ids=allowed,
            n_results=min(limit, len(allowed)), include=["distances"],
        )
        return [(item, 1 - distance) for item, distance in zip(results["ids"][0], results["distances"][0])]

    def answer_policies(self, question, topics):
        candidates = [f"policy-{topic}" for topic in topics]
        retrieved = [item for item, _ in self.retrieve(question, candidates, limit=len(candidates))]
        return self.render(retrieved, retrieved)

    def answer(self, question, select=None):
        text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", question.casefold().strip())
        known = self.named_products(text)
        categories = [name for name, terms in self.category_aliases.items() if matches(terms, text)]
        if self.titles and re.search(r"\babo-[a-z0-9]{10}\b", text) and not known:
            return self.render([], [], "I couldn’t find that listing ID in the Northloop catalog.")
        topics = [key for key, terms in POLICY_TOPICS.items() if matches(terms, text)]
        if "damage" in topics and not matches(r"shipping|shipping costs?", text):
            topics = [topic for topic in topics if topic != "shipping"]
        compare = matches(r"compare|versus|vs\.?|difference between", text)
        recommend = matches(r"recommend(?:ation|ations)?|suggest|best|looking for|cheapest|affordable", text)
        budget, specs = product_constraints(text)
        features = [feature for feature, terms in FEATURES.items() if matches(terms, text)]
        excluded = [feature for feature in features if matches(rf"(?:without|no)\s+(?:{FEATURES[feature]})", text)]
        features = [feature for feature in features if feature not in excluded]

        if not topics and (re.search(r"\d+\s*(?:gb|tb|inches?)\b", text)
                           or matches(r"waterproof|bluetooth|colou?rs?", text)):
            return self.render([], [], "The Northloop catalog does not list that specification.")
        if not known and not categories and not recommend and not topics and not budget and not specs and not features:
            if not matches(r"price|cost|specs?|specifications?", text):
                ranked_policies = self.retrieve(question, [item for item in self.evidence if item.startswith("policy-")], limit=1)
                if ranked_policies and ranked_policies[0][1] >= 0.48:
                    item = ranked_policies[0][0]
                    return self.render([item], [item])
            return self.render([], [], "I couldn't identify a matching product or store policy. Try a product name, SKU, category, or a support question.")
        if topics and not compare and not (recommend or budget or specs):
            if matches(r"process|issue|submit|open|look up|check my", text) and "support" not in topics:
                topics.append("support")
            # An explicit multi-policy question gets every referenced policy.
            return self.answer_policies(question, topics)
        if matches(r"eur|gbp|cad|aud|egp|euros?|pounds sterling|yen", text) or any(symbol in text for symbol in "€£¥"):
            return self.render([], [], "The store catalog lists prices in USD. Please give your budget in USD.")
        if compare and len(known) < 2:
            return self.render([], [], "Please give the names or SKUs of at least two catalog products to compare.")

        available = known or list(self.products)
        eligible = [sku for sku in available if (
            (not categories or self.products[sku]["category"] in categories)
            and all(meets(self.products[sku]["price_cents"], operator, value) for operator, value in budget)
            and all(meets(self.products[sku]["specs"].get(key), operator, value) for key, operator, value in specs)
            and all(feature in self.products[sku]["features"] for feature in features)
            and all(feature not in self.products[sku]["features"] for feature in excluded)
        )]
        if not eligible or (compare and len(eligible) != len(known)):
            return self.render([], [], "The catalog has no match for those constraints. Try another budget, specification, or product.")

        if known:
            retrieved = [sku for sku in self.collection.get(ids=eligible)["ids"]]
            ordered = [sku for sku in eligible if sku in retrieved]
            return self.render(ordered, ordered)
        if matches(r"cheapest|lowest price|least expensive", text) and (
            categories or features or specs or matches(r"products?|items?", text)
        ):
            ordered = sorted(self.collection.get(ids=eligible)["ids"], key=lambda sku: self.products[sku]["price_cents"])
            return self.render(ordered[:1], ordered[:3])

        ranked = self.retrieve(question, eligible)
        contextual = not (categories or specs or features or excluded)
        retrieved = [sku for sku, similarity in ranked if not contextual or similarity >= SIMILARITY_FLOOR]
        if not retrieved:
            return self.render([], [], "I couldn't find a relevant catalog item. What product type or features are you looking for?")
        selected = retrieved
        if select and len(retrieved) > 1:
            choice = select(question, [self.evidence[item]["text"] for item in retrieved])
            if choice in range(len(retrieved)):
                selected = [retrieved[choice], *(item for item in retrieved if item != retrieved[choice])]
        return self.render(selected, retrieved)

    def render(self, selected, retrieved, fallback=""):
        return {
            "answer": "\n\n".join(f"{self.evidence[item]['text']} [{item}]" for item in selected) or fallback,
            "sources": [
                {"id": item, "title": self.evidence[item]["title"],
                 **({"url": self.products[item]["source_url"]} if "source_url" in self.products.get(item, {}) else {})}
                for item in selected
            ],
            "retrieved_ids": retrieved,
        }


def qwen_selector(adapter):
    import torch

    from shopassist.baseline import load_qwen

    model = tokenizer = None

    @torch.inference_mode()
    def select(question, options):
        nonlocal model, tokenizer
        if model is None:
            model, tokenizer = load_qwen("cuda" if torch.cuda.is_available() else "cpu", adapter)
        evidence = "\n".join(f"{index}. {text}" for index, text in enumerate(options, 1))
        messages = [
            {"role": "system", "content": "Pick the catalog option that best meets the request. Return only its number."},
            {"role": "user", "content": f"Customer request: {question}\nAvailable options:\n{evidence}"},
        ]
        inputs = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt",
        ).to(model.device)
        output = model.generate(**inputs, do_sample=False, max_new_tokens=6, temperature=None, top_p=None, top_k=None)
        reply = tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
        match = re.fullmatch(r"([1-9])\.?", reply)
        return int(match[1]) - 1 if match else None

    return select


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--store-dir", type=Path, default=Path("data/store"))
    parser.add_argument("--db-dir", type=Path, default=Path("data/chroma"))
    parser.add_argument("--abo-catalog", type=Path, help="Include normalized ABO listings in the index.")
    parser.add_argument("--adapter", type=Path, help="Optional Stage 2 adapter for recommendation ranking.")
    parser.add_argument("--retrieval-only", action="store_true", help="Use vector order without Qwen ranking.")
    args = parser.parse_args()
    store = StoreRag(args.store_dir, args.db_dir, abo_catalog=args.abo_catalog)
    select = None if args.retrieval_only else qwen_selector(args.adapter)
    for question in args.questions:
        print(json.dumps({"question": question, **store.answer(question, select)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
