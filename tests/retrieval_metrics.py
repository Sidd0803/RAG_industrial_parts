"""Retrieval-only metrics, separate from evaluate.py's end-to-end recall@5."""


def recall_at_k(relevant_skus: list[str], retrieved_chunks: list[dict], k: int) -> float:
    """True recall: fraction of all relevant SKUs present in the top-k.

    For single-relevant-doc queries this is 0 or 1. For multi-doc queries,
    retrieving 1 of 5 relevant docs scores 0.2, not 1.0.
    """
    retrieved_skus = {c["sku"] for c in retrieved_chunks[:k]}
    found = sum(1 for sku in relevant_skus if sku in retrieved_skus)
    return found / len(relevant_skus)


def hit_rate_at_k(relevant_skus: list[str], retrieved_chunks: list[dict], k: int) -> int:
    """1 if at least one relevant SKU is present in the top-k, else 0."""
    retrieved_skus = {c["sku"] for c in retrieved_chunks[:k]}
    return 1 if any(sku in retrieved_skus for sku in relevant_skus) else 0


def reciprocal_rank(relevant_skus: list[str], retrieved_chunks: list[dict]) -> float:
    relevant = set(relevant_skus)
    for i, chunk in enumerate(retrieved_chunks, start=1):
        if chunk["sku"] in relevant:
            return 1.0 / i
    return 0.0
