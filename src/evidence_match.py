"""Deterministic evidence matching for answer-evidence retrieval evaluation.

An evidence requirement is satisfied when a single retrieved chunk (with the
matching SKU) contains BOTH the normalized anchor and the normalized value.
Distinct requirements may be satisfied by different chunks; a single
requirement's anchor and value must co-occur in the same chunk.

Matching is normalized for case, whitespace, punctuation, unicode quotes, and
dash variants. It never requires exact sentences or ordering.
"""

import re
import unicodedata

# Map unicode dash/quote variants to ASCII before normalizing.
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—―−"), "-")
_QUOTES = {
    ord("‘"): "'", ord("’"): "'",
    ord("“"): '"', ord("”"): '"',
}


def normalize(text: str) -> str:
    """Normalize text for tolerant containment matching.

    Lowercases, unifies unicode quotes/dashes, strips punctuation to spaces,
    and collapses whitespace. Digits and currency-relevant characters are kept
    as their own tokens via the surrounding-space treatment.
    """
    if text is None:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.translate(_DASHES).translate(_QUOTES)
    text = text.lower()
    # Drop digit-grouping separators so "2,500" / "2.500" / "2500" all unify.
    text = re.sub(r"(?<=\d)[,.](?=\d)", "", text)
    # Replace any run of non-alphanumeric chars with a single space. This makes
    # "$2,500", "$2500" and "2500" comparable, and ignores punctuation/line breaks.
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return f" {text.strip()} "  # pad so token-boundary substring checks are safe


def _contains(haystack_norm: str, needle: str) -> bool:
    n = normalize(needle).strip()
    if not n:
        return False
    return f" {n} " in haystack_norm


def requirement_satisfied(requirement: dict, chunks: list[dict]) -> bool:
    """True if some chunk with the matching SKU contains both anchor and value.

    `requirement` = {"sku", "anchor", "value"}. `chunks` = retrieved chunks,
    each with at least {"sku", "text"}.
    """
    sku = requirement["sku"]
    anchor = requirement["anchor"]
    value = requirement["value"]
    for c in chunks:
        if c.get("sku") != sku:
            continue
        hay = normalize(c.get("text", ""))
        if _contains(hay, anchor) and _contains(hay, value):
            return True
    return False


def evaluate_requirements(requirements: list[dict], chunks: list[dict]) -> dict:
    """Evaluate a list of requirements against retrieved chunks.

    Returns satisfied count, total, per-requirement booleans, fractional
    coverage, and a binary evidence_hit (all requirements satisfied).
    """
    results = [requirement_satisfied(r, chunks) for r in requirements]
    total = len(requirements)
    satisfied = sum(results)
    return {
        "evidence_hit": total > 0 and satisfied == total,
        "coverage": (satisfied / total) if total else 0.0,
        "satisfied": satisfied,
        "total": total,
        "per_requirement": results,
    }


def document_hit(relevant_skus: list[str], chunks: list[dict]) -> bool:
    """Legacy SKU-only metric: any chunk of any relevant doc was retrieved."""
    retrieved = {c.get("sku") for c in chunks}
    return any(sku in retrieved for sku in relevant_skus)
