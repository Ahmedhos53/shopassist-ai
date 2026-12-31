"""Live chat routing for the sourced Northloop assistant."""

import re

from shopassist.rag import POLICY_TOPICS, SPEC_LABELS, matches


def reply(store, question, select=None, previous_sources=()):
    text = question.casefold()
    topics = [topic for topic, terms in POLICY_TOPICS.items() if matches(terms, text)]
    order_or_refund = matches(r"orders?|refunds?|packages?|ticket|shipment", text)
    mentions_private_case = matches(r"my (?:private\s+)?(?:orders?|refunds?|packages?|ticket|shipment)|nl[- ]?\d+|order (?:id|number|#)", text)
    asks_status = matches(r"track|tracking|status|credited|processed|where is|where['’]s|has .* shipped|when will .* (?:arrive|ship|be delivered)|(?:come|gone) through|refunded yet", text)
    asks_action = matches(r"(?:cancel|change|process|issue|submit|open|check|track|look up)\s+(?:my|the|this|a)\s+(?:orders?|refunds?|ticket|shipment)", text)
    if order_or_refund and ((mentions_private_case and asks_status) or asks_action):
        result = store.answer_policies(question, ["support"])
        result["answer"] = "I can’t check a private order or confirm a refund.\n\n" + result["answer"]
        return result

    if "damage" not in topics and matches(r"(?:item|delivery|order|product)\s+(?:was|is|arrived)\s+(?:wrong|incorrect|damaged|broken)", text):
        topics.append("damage")
    if "damage" in topics and not matches(r"shipping cost|free shipping|express shipping", text):
        topics = [topic for topic in topics if topic != "shipping"]
    shopping_request = matches(r"compare|recommend|suggest|cheapest|looking for", text)
    if topics and not shopping_request:
        return store.answer_policies(question, topics)

    # Normalize inclusive bounds before the catalog parser applies its exact filters.
    query = re.sub(r"\b(?:no|not) more than\b", "at most", question, flags=re.IGNORECASE)
    query = re.sub(r"\b(?:no|not) less than\b", "at least", query, flags=re.IGNORECASE)
    previous = [store.products[item] for item in dict.fromkeys(previous_sources) if item in store.products]
    categories = {row["category"] for row in previous}
    has_category = any(matches(terms, text) for terms in store.category_aliases.values())
    if not has_category and len(categories) == 1 and re.match(
        r"\s*(?:what about\s+|how about\s+|anything\s+)?(?:under|below|within|up to|at most|no more than)\b", text
    ):
        query = f"Recommend {next(iter(categories))} {query}"
    elif len(previous) == 1 and matches(r"it|its|that one|this model", text) and not has_category:
        query = f"{previous[0]['sku']}: {query}"
    result = store.answer(query, select)
    products = [store.products[source["id"]] for source in result["sources"] if source["id"] in store.products]
    if len(products) > 1 and matches(r"compare|versus|vs|difference between", text):
        attributes = [key for key in SPEC_LABELS if any(key in product["specs"] for product in products)]
        result["comparison"] = [
            {
                "Product": product["name"],
                "USD": f"${product['price_cents'] / 100:.2f}" + (" (demo)" if product.get("demo_price") else ""),
                **{SPEC_LABELS[key][0]: (f"{product['specs'][key]} {SPEC_LABELS[key][1]}"
                                         if key in product["specs"] else "—") for key in attributes},
                "Features": ", ".join(product["features"]), "Source": product["sku"],
            }
            for product in products
        ]
    return result
