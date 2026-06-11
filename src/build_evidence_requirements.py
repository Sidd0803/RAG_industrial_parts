"""Build and validate answer-evidence requirements for the golden test set.

For each golden query, derive the MINIMAL distinguishing facts needed to answer,
sourced ONLY from structured corpus fields (never from the question or the
generated answer). Each requirement is {sku, anchor, value}; a requirement is
later satisfied when a retrieved chunk with that SKU contains both the
normalized anchor and value.

Every derived anchor and value is validated to occur verbatim (after
normalization) in the source document_text. The build FAILS LOUDLY and lists
every query that cannot be mapped uniquely.

Run:  python src/build_evidence_requirements.py
Out:  data_new/evidence_requirements_150.json
"""

import json
import sys
from pathlib import Path

from evidence_match import normalize

ROOT = Path(__file__).parent.parent
GOLDEN_PATH = ROOT / "data_new" / "company_policy_golden_test_set_150.json"
CORPUS_PATH = ROOT / "data_new" / "company_policy_rag_corpus_1000" / "data" / "corpus.jsonl"
OUT_PATH = ROOT / "data_new" / "evidence_requirements_150.json"

# Generic values that must never stand alone as a requirement value without a
# distinguishing anchor (they recur across hundreds of documents).
GENERIC_VALUES = {"current", "$500", "5 business days", "n/a", ""}


def load_corpus() -> dict:
    docs = {}
    with open(CORPUS_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                docs[d["sku"]] = d
    return docs


def _norm_contains(doc_text: str, needle: str) -> bool:
    hay = normalize(doc_text)
    n = normalize(needle).strip()
    return bool(n) and f" {n} " in hay


def _req(sku, anchor, value):
    return {"sku": sku, "anchor": anchor, "value": value}


# --- per-type derivation ---------------------------------------------------

def derive(item: dict, docs: dict) -> tuple[list[dict], list[str]]:
    """Return (requirements, errors). Errors make the build fail."""
    qt = item["query_type"]
    skus = item["relevant_skus"]
    errors = []
    reqs = []

    def primary():
        return docs.get(skus[0])

    if qt == "single_policy_lookup":
        d = primary()
        pd = d["policy_details"]
        # The query asks for a specific field; map the field label to its value.
        # Determine which field from the query text.
        q = item["query"].lower()
        # policy_details fields (live in the Policy Details section)
        field_map = {
            "standard limit or threshold": ("Standard Limit Or Threshold", pd.get("standard_limit_or_threshold")),
            "approval required": ("Approval Required", pd.get("approval_required")),
            "eligibility": ("Eligibility", pd.get("eligibility")),
            "submission": ("Submission Or Review Deadline", pd.get("submission_or_review_deadline")),
        }
        # metadata fields (live in the preamble block); anchor = preamble label.
        meta_map = {
            "owner": ("Owner", d.get("owner")),
            "effective date": ("Effective Date", d.get("effective_date")),
            "system of record": ("System of Record", d.get("system_of_record")),
            "status": ("Status", d.get("status")),
            "last reviewed": ("Last Reviewed", d.get("last_reviewed")),
        }
        chosen = None
        for key, (label, val) in {**meta_map, **field_map}.items():
            if key in q:
                chosen = (label, val)
                break
        if not chosen:
            errors.append(f"{item['query']!r}: could not map single_policy_lookup field from query")
            return reqs, errors
        label, val = chosen
        reqs.append(_req(skus[0], label, val))

    elif qt == "threshold_table":
        d = primary()
        # Determine which threshold tier the query asks about.
        q = item["query"].lower()
        tier = next((t for t in ("low", "medium", "high") if t in q), None)
        if tier is None:
            errors.append(f"{item['query']!r}: could not identify threshold tier")
            return reqs, errors
        row = next((r for r in d["threshold_table"] if r["threshold"] == tier), None)
        if not row:
            errors.append(f"{item['query']!r}: threshold tier {tier!r} not in table")
            return reqs, errors
        # anchor = tier value (the distinguishing label), requirement = rule.
        reqs.append(_req(skus[0], row["value"], row["rule"]))

    elif qt == "approval_workflow":
        d = primary()
        # Map the queried condition to its approver (+ SLA only if asked).
        q = item["query"].lower()
        row = None
        if "within published threshold" in q or "standard request" in q:
            row = next((r for r in d["approval_matrix"]
                        if "within published threshold" in r["condition"]), None)
        else:
            # fall back: match the matrix condition phrase present in the query
            row = next((r for r in d["approval_matrix"]
                        if any(w in q for w in r["condition"].split() if len(w) > 4)), None)
        if not row:
            errors.append(f"{item['query']!r}: could not map approval condition")
            return reqs, errors
        reqs.append(_req(skus[0], row["condition"], row["approver"]))
        if "sla" in q or "how long" in q or "turnaround" in q:
            reqs.append(_req(skus[0], row["condition"], row["sla"]))

    elif qt == "exception_buried_info":
        d = primary()
        notes = (d.get("notes") or "").strip()
        if not notes:
            errors.append(f"{item['query']!r}: exception query but empty notes")
            return reqs, errors
        # Anchor on the Notes section; value = a distinctive phrase from notes.
        phrase = _distinctive_phrase(notes)
        reqs.append(_req(skus[0], "Notes", phrase))

    elif qt == "conflict_recency":
        d = primary()
        sb = d.get("superseded_by_doc_ids") or []
        if sb:
            # Superseded sub-case: status requirement + superseding doc ID.
            reqs.append(_req(skus[0], "Status", d["status"]))
            reqs.append(_req(skus[0], "Superseded By", sb[0]))
        else:
            # Ambiguous sub-case: Notes ambiguity phrase + controlled threshold value.
            notes = (d.get("notes") or "").strip()
            if not notes:
                errors.append(f"{item['query']!r}: conflict_recency without superseded_by or notes")
                return reqs, errors
            reqs.append(_req(skus[0], "Notes", _distinctive_phrase(notes)))

    elif qt == "cross_document_synthesis":
        d = primary()
        related = d.get("related_documents") or []
        if not related:
            errors.append(f"{item['query']!r}: cross_document_synthesis with empty related_documents")
            return reqs, errors
        for rid in related:
            reqs.append(_req(skus[0], "Related Documents", rid))

    elif qt == "multi_condition_eligibility":
        # Each relevant doc's SKU plus the queried distinguishing facts
        # (department/topic/worker type/region) — may occur across that doc's chunks.
        for sku in skus:
            d = docs.get(sku)
            if not d:
                errors.append(f"{item['query']!r}: eligibility relevant sku {sku} missing")
                continue
            reqs.append(_req(sku, "Topic", d["topic"]))
            reqs.append(_req(sku, "Department", d["department"]))

    else:
        errors.append(f"{item['query']!r}: unknown query_type {qt!r}")

    return reqs, errors


def _distinctive_phrase(notes: str) -> str:
    """Pick a short distinctive phrase from a notes field.

    Uses the first clause after an 'Exception:'/'Ambiguous listing:' marker if
    present, else the first sentence, capped to a handful of words so it stays a
    minimal anchor rather than the whole paragraph.
    """
    text = notes.strip()
    for marker in ("Exception:", "Ambiguous listing:"):
        if marker in text:
            text = text.split(marker, 1)[1].strip()
            break
    # first sentence
    for sep in (".", ";"):
        if sep in text:
            text = text.split(sep, 1)[0].strip()
            break
    words = text.split()
    return " ".join(words[:8])


# --- validation ------------------------------------------------------------

def validate(reqs: list[dict], docs: dict, query: str) -> list[str]:
    errors = []
    for r in reqs:
        d = docs.get(r["sku"])
        if not d:
            errors.append(f"{query!r}: requirement sku {r['sku']} not in corpus")
            continue
        if (r["value"] or "").strip().lower() in GENERIC_VALUES and r["anchor"] in ("", None):
            errors.append(f"{query!r}: generic value {r['value']!r} without anchor")
        dt = d["document_text"]
        if not _norm_contains(dt, r["anchor"]):
            errors.append(f"{query!r}: anchor {r['anchor']!r} not found in {r['sku']} document_text")
        if not _norm_contains(dt, r["value"]):
            errors.append(f"{query!r}: value {r['value']!r} not found in {r['sku']} document_text")
    return errors


def main():
    golden = json.load(open(GOLDEN_PATH))
    docs = load_corpus()

    out = []
    all_errors = []
    for item in golden:
        reqs, derive_errors = derive(item, docs)
        all_errors.extend(derive_errors)
        if not reqs and not derive_errors:
            all_errors.append(f"{item['query']!r}: produced zero requirements")
        all_errors.extend(validate(reqs, docs, item["query"]))
        out.append({
            "query": item["query"],
            "query_type": item["query_type"],
            "relevant_skus": item["relevant_skus"],
            "evidence_requirements": reqs,
        })

    if all_errors:
        print(f"BUILD FAILED: {len(all_errors)} unmapped/invalid requirement(s):\n", file=sys.stderr)
        for e in all_errors:
            print("  -", e, file=sys.stderr)
        sys.exit(1)

    json.dump(out, open(OUT_PATH, "w"), indent=2)
    total_reqs = sum(len(o["evidence_requirements"]) for o in out)
    print(f"OK: {len(out)} queries, {total_reqs} requirements -> {OUT_PATH}")


if __name__ == "__main__":
    main()
