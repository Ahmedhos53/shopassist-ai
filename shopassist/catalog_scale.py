"""Build a reproducible Northloop catalog from public ABO listing metadata."""

import argparse
from collections import Counter, defaultdict, deque
from decimal import Decimal, InvalidOperation
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tarfile
from urllib.request import urlopen


SOURCE = "https://amazon-berkeley-objects.s3.amazonaws.com/archives/abo-listings.tar"
LICENSE = "https://creativecommons.org/licenses/by/4.0/"
GRAMS = {"grams": Decimal(1), "kilograms": Decimal(1000), "pounds": Decimal("453.59237"),
         "ounces": Decimal("28.349523125")}


def english(entries):
    return next((" ".join(entry["value"].split()) for entry in entries
                 if isinstance(entry.get("value"), str) and entry.get("language_tag", "en_US").startswith("en")), "")


def normalize(row):
    asin = row.get("item_id", "")
    name = english(row.get("item_name", []))
    category = english(row.get("product_type", [])).casefold().replace("_", " ")
    if row.get("domain_name") != "amazon.com" or not re.fullmatch(r"[A-Z0-9]{10}", asin) or not name or not category:
        return None
    attributes = {key: english(row.get(key, [])) for key in ("brand", "color", "material")}
    features = [f"{key}: {value}" for key, value in attributes.items() if value]
    specs = {}
    for weight in row.get("item_weight", []):
        factor = GRAMS.get(weight.get("unit"))
        if factor is None:
            continue
        try:
            value = int(round(Decimal(str(weight.get("value"))) * factor))
        except (InvalidOperation, ValueError, OverflowError):
            continue
        if value > 0:
            specs["weight_g"] = value
            break
    return {
        "sku": f"ABO-{asin}", "name": name, "category": category,
        "price_cents": 1900 + int(sha256(asin.encode()).hexdigest()[:8], 16) % 28000,
        "description": f"Catalog category: {category}.", "specs": specs, "features": features,
        "demo_price": True, "source_url": f"https://www.amazon.com/dp/{asin}", "dataset": "ABO",
    }


def read_rows(path):
    unique = {}
    with tarfile.open(path, "r:*") as archive:
        for member in sorted(archive.getmembers(), key=lambda item: item.name):
            if not member.isfile() or not member.name.startswith("listings/metadata/") or not member.name.endswith(".json.gz"):
                continue
            with gzip.open(archive.extractfile(member), "rt", encoding="utf-8") as stream:
                for line in stream:
                    item = normalize(json.loads(line))
                    if item:
                        unique.setdefault(item["sku"], item)
    return unique


def select(rows, limit):
    categories = defaultdict(deque)
    for row in sorted(rows.values(), key=lambda item: sha256(item["sku"].encode()).hexdigest()):
        categories[row["category"]].append(row)
    active = deque(categories[key] for key in sorted(categories))
    selected = []
    while active and len(selected) < limit:
        group = active.popleft()
        selected.append(group.popleft())
        if group:
            active.append(group)
    if len(selected) != limit:
        raise ValueError(f"Requested {limit:,} records but only {len(selected):,} were eligible.")
    return sorted(selected, key=lambda row: row["sku"])


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(".tmp")
    if isinstance(value, list):
        rows = ",\n".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in value)
        rendered = f"[\n{rows}\n]\n"
    else:
        rendered = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    target.write_text(rendered, encoding="utf-8")
    target.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("outputs/scale/abo-listings.tar"))
    parser.add_argument("--output", type=Path, default=Path("data/store/catalog_abo.json"))
    parser.add_argument("--limit", type=int, default=10000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("Use a positive catalog size.")
    if not args.archive.exists():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.archive.with_suffix(".partial")
        with urlopen(SOURCE, timeout=60) as upstream, temporary.open("wb") as out:
            shutil.copyfileobj(upstream, out)
        temporary.replace(args.archive)
    candidates = read_rows(args.archive)
    rows = select(candidates, args.limit)
    with args.archive.open("rb") as stream:
        source_hash = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            source_hash.update(block)
    write_json(args.output, rows)
    manifest = {"source": SOURCE, "source_sha256": source_hash.hexdigest(), "license": LICENSE,
                "eligible_unique_us_listings": len(candidates), "indexed_catalog_rows": len(rows),
                "category_counts": dict(sorted(Counter(row["category"] for row in rows).items())),
                "changes": "Selected English US listings, normalized fields and weights, and generated fictional prices."}
    write_json(args.output.with_name("catalog_abo_manifest.json"), manifest)
    print(f"Selected {len(rows):,} listings from {len(candidates):,} eligible US products.")


if __name__ == "__main__":
    main()
