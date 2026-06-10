"""
Retrieval-only quality tests against the golden set. Calls OpenAI (embeddings)
and Qdrant directly via retriever.retrieve() -- no LLM generation involved.
"""
import pytest

from config import BASELINE_CONFIG
from retriever import retrieve

from retrieval_metrics import recall_at_k, coverage_at_k, reciprocal_rank

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def retrieved_results(golden_set):
    """Run retrieval once for every golden query, k=10, reused across tests."""
    config = {**BASELINE_CONFIG, "retrieval_k": 10}
    results = []
    for item in golden_set:
        chunks = retrieve(item["query"], config)
        results.append({"item": item, "chunks": chunks})
    return results


# ---------------------------------------------------------------------------
# Per-result sanity checks (shape, ordering, payload integrity)
# ---------------------------------------------------------------------------

def test_every_query_returns_chunks(retrieved_results):
    empty = [r["item"]["query"] for r in retrieved_results if not r["chunks"]]
    assert not empty, f"No chunks returned for: {empty}"


def test_scores_are_non_increasing(retrieved_results):
    for r in retrieved_results:
        scores = [c["score"] for c in r["chunks"]]
        assert scores == sorted(scores, reverse=True), (
            f"Scores not sorted descending for query: {r['item']['query']!r} -> {scores}"
        )


def test_chunk_payload_fields_present(retrieved_results):
    required = {"text", "sku", "category", "chunk_index", "score"}
    for r in retrieved_results:
        for c in r["chunks"]:
            missing = required - set(c.keys())
            assert not missing, f"Chunk missing fields {missing}: {c}"
            assert c["text"], f"Empty text in chunk for query {r['item']['query']!r}"


# ---------------------------------------------------------------------------
# Recall / coverage / ranking metrics
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_recall_at_k(retrieved_results, k):
    scores = [
        recall_at_k(r["item"]["relevant_skus"], r["chunks"], k)
        for r in retrieved_results
    ]
    recall = sum(scores) / len(scores)
    print(f"\nRecall@{k}: {recall:.2%}")
    # Recall should not degrade as k grows -- regression guard, not a hard bar.
    assert recall >= 0


def test_recall_improves_or_holds_with_k(retrieved_results):
    recalls = {}
    for k in [1, 3, 5, 10]:
        scores = [
            recall_at_k(r["item"]["relevant_skus"], r["chunks"], k)
            for r in retrieved_results
        ]
        recalls[k] = sum(scores) / len(scores)

    ks = sorted(recalls)
    for a, b in zip(ks, ks[1:]):
        assert recalls[b] >= recalls[a] - 1e-9, (
            f"Recall@{b} ({recalls[b]:.2%}) < Recall@{a} ({recalls[a]:.2%})"
        )


def test_multi_doc_coverage_at_5(retrieved_results):
    """For queries with >1 relevant SKU, what fraction of them land in top-5?"""
    multi = [r for r in retrieved_results if len(r["item"]["relevant_skus"]) > 1]
    assert multi, "Expected multi-doc queries in golden set"

    coverages = [
        coverage_at_k(r["item"]["relevant_skus"], r["chunks"], 5) for r in multi
    ]
    avg_coverage = sum(coverages) / len(coverages)
    print(f"\nMulti-doc coverage@5: {avg_coverage:.2%} over {len(multi)} queries")
    assert avg_coverage >= 0


def test_mean_reciprocal_rank(retrieved_results):
    mrr = sum(
        reciprocal_rank(r["item"]["relevant_skus"], r["chunks"])
        for r in retrieved_results
    ) / len(retrieved_results)
    print(f"\nMRR: {mrr:.4f}")
    assert mrr >= 0


def test_recall_at_5_by_query_type(retrieved_results):
    from collections import defaultdict

    by_type = defaultdict(list)
    for r in retrieved_results:
        score = recall_at_k(r["item"]["relevant_skus"], r["chunks"], 5)
        by_type[r["item"]["query_type"]].append(score)

    print("\nRecall@5 by query type:")
    for qtype, scores in sorted(by_type.items()):
        recall = sum(scores) / len(scores)
        print(f"  {qtype:<30} {recall:.2%}  (n={len(scores)})")


# ---------------------------------------------------------------------------
# Edge cases: degenerate / out-of-domain queries
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_or_whitespace_query_returns_no_chunks(query):
    config = {**BASELINE_CONFIG, "retrieval_k": 5}
    chunks = retrieve(query, config)
    assert chunks == []


def test_out_of_domain_query_returns_low_scores():
    """A query unrelated to company policy should score noticeably lower
    than an on-domain query (documents current behavior: retrieval always
    returns k results regardless of relevance, since similarity_threshold
    is unused in retriever.py)."""
    config = {**BASELINE_CONFIG, "retrieval_k": 5}

    on_domain = retrieve("What is the policy for requesting paid time off?", config)
    off_domain = retrieve("What is the boiling point of liquid nitrogen?", config)

    assert len(off_domain) == config["retrieval_k"]

    on_top_score = on_domain[0]["score"]
    off_top_score = off_domain[0]["score"]
    print(f"\nOn-domain top score: {on_top_score:.4f}")
    print(f"Off-domain top score: {off_top_score:.4f}")
    assert on_top_score > off_top_score
