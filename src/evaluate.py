"""Answer-evidence retrieval evaluation (no generation).

Primary metric: did top-k retrieval surface the chunk(s) containing the minimal
facts needed to answer? Computed deterministically from evidence_requirements
(see build_evidence_requirements.py) against retrieved chunk TEXT.

Metrics per query:
  document_hit_at_5            legacy SKU-only: any chunk of a relevant doc retrieved
  answer_evidence_hit_at_5     binary: every required fact retrieved
  evidence_coverage_at_5       fractional: satisfied requirements / total
  correct_document_wrong_content   document hit but evidence missed

Three diagnostic buckets (per query and per query_type):
  answer_evidence_retrieved | correct_document_wrong_content | correct_document_absent
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from config import CONFIGS
from retriever import retrieve
from evidence_match import evaluate_requirements, document_hit

ROOT = Path(__file__).parent.parent
REQUIREMENTS_PATH = ROOT / "data_new" / "evidence_requirements_150.json"
RESULTS_DIR = ROOT / "experiments" / "results"


def load_requirements(path: Path) -> list[dict]:
    return json.load(open(path))


def classify(doc_hit: bool, evidence_hit: bool) -> str:
    if evidence_hit:
        return "answer_evidence_retrieved"
    if doc_hit:
        return "correct_document_wrong_content"
    return "correct_document_absent"


def evaluate(config: dict, output_name: str) -> dict:
    items = load_requirements(REQUIREMENTS_PATH)
    total = len(items)
    print(f"Running answer-evidence evaluation on {total} queries (retrieval only)...")

    per_query = []
    for i, item in enumerate(items):
        query = item["query"]
        reqs = item["evidence_requirements"]
        relevant_skus = item["relevant_skus"]

        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                chunks = retrieve(query, config)
                break
            except Exception as e:
                if attempt < 2:
                    print(f"    retry {attempt + 1} after error: {e}")
                    time.sleep(2)
                else:
                    raise
        latency_ms = round((time.perf_counter() - t0) * 1000)

        ev = evaluate_requirements(reqs, chunks)
        doc_hit = document_hit(relevant_skus, chunks)
        bucket = classify(doc_hit, ev["evidence_hit"])

        per_query.append({
            "query": query,
            "query_type": item["query_type"],
            "relevant_skus": relevant_skus,
            "evidence_requirements": reqs,
            "document_hit_at_5": int(doc_hit),
            "answer_evidence_hit_at_5": int(ev["evidence_hit"]),
            "evidence_coverage_at_5": round(ev["coverage"], 4),
            "correct_document_wrong_content": int(doc_hit and not ev["evidence_hit"]),
            "bucket": bucket,
            "requirements_satisfied": ev["per_requirement"],
            "retrieved": [
                {
                    "sku": c["sku"],
                    "score": round(c["score"], 4),
                    "chunk_index": c["chunk_index"],
                    "section_type": c.get("section_type"),
                    "text": c["text"],
                }
                for c in chunks
            ],
            "latency_ms": latency_ms,
        })

        mark = {"answer_evidence_retrieved": "✓",
                "correct_document_wrong_content": "~",
                "correct_document_absent": "✗"}[bucket]
        print(f"  [{i+1:03d}/{total}] {mark} {item['query_type']:<26} {query[:50]}")

    output = _summarize(per_query, config)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{output_name}.json"
    json.dump(output, open(out_path, "w"), indent=2)
    print(f"\nResults saved: {out_path}")
    _print_report(output)
    return output


def _summarize(per_query: list[dict], config: dict) -> dict:
    total = len(per_query)

    def rate(key):
        return round(sum(r[key] for r in per_query) / total, 4)

    buckets = Counter(r["bucket"] for r in per_query)

    by_type = defaultdict(lambda: Counter())
    type_total = Counter()
    for r in per_query:
        by_type[r["query_type"]][r["bucket"]] += 1
        type_total[r["query_type"]] += 1

    return {
        "config": {
            "embedding_model": config["embedding_model"],
            "k": config["retrieval_k"],
            "search_type": config["search_type"],
            "collection_name": config["collection_name"],
            "similarity_threshold": config.get("similarity_threshold"),
        },
        "metrics": {
            "document_hit_at_5": rate("document_hit_at_5"),
            "answer_evidence_hit_at_5": rate("answer_evidence_hit_at_5"),
            "evidence_coverage_at_5": rate("evidence_coverage_at_5"),
            "correct_document_wrong_content": rate("correct_document_wrong_content"),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in per_query) / total),
        },
        "buckets": {
            "answer_evidence_retrieved": buckets["answer_evidence_retrieved"],
            "correct_document_wrong_content": buckets["correct_document_wrong_content"],
            "correct_document_absent": buckets["correct_document_absent"],
        },
        "by_query_type": {
            qt: {
                "total": type_total[qt],
                "answer_evidence_retrieved": by_type[qt]["answer_evidence_retrieved"],
                "correct_document_wrong_content": by_type[qt]["correct_document_wrong_content"],
                "correct_document_absent": by_type[qt]["correct_document_absent"],
            }
            for qt in sorted(type_total)
        },
        "per_query_results": per_query,
    }


def _print_report(output: dict):
    m = output["metrics"]
    b = output["buckets"]
    total = sum(b.values())
    print("\n=== Answer-Evidence Retrieval ===")
    print(f"  document_hit@5:           {m['document_hit_at_5']:.2%}")
    print(f"  answer_evidence_hit@5:    {m['answer_evidence_hit_at_5']:.2%}")
    print(f"  evidence_coverage@5:      {m['evidence_coverage_at_5']:.2%}")
    print(f"  correct_doc_wrong_content:{m['correct_document_wrong_content']:.2%}")
    print(f"\n  Buckets (of {total}):")
    print(f"    answer evidence retrieved:      {b['answer_evidence_retrieved']}")
    print(f"    correct document, wrong content:{b['correct_document_wrong_content']}")
    print(f"    correct document absent:        {b['correct_document_absent']}")
    print("\n  By query type (evidence / wrong-content / absent):")
    for qt, s in output["by_query_type"].items():
        print(f"    {qt:<26} {s['answer_evidence_retrieved']:>2} / "
              f"{s['correct_document_wrong_content']:>2} / {s['correct_document_absent']:>2}"
              f"   (n={s['total']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS.keys(), default="baseline")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = CONFIGS[args.config]
    output_name = args.output or f"{args.config}_evidence"
    print(f"Config: {args.config}  (collection={config['collection_name']})")
    evaluate(config=config, output_name=output_name)
