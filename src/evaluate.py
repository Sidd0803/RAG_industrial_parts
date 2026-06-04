import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from config import BASELINE_CONFIG, CONFIGS
from pipeline import run as pipeline_run

GOLDEN_SET_PATH = Path(__file__).parent.parent / "data_new" / "company_policy_golden_test_set_150.json"
RESULTS_DIR = Path(__file__).parent.parent / "experiments" / "results"


def load_golden_set(path: Path) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def recall_at_k(relevant_skus: list[str], retrieved_chunks: list[dict]) -> int:
    retrieved_skus = {c["sku"] for c in retrieved_chunks}
    return 1 if any(sku in retrieved_skus for sku in relevant_skus) else 0


def evaluate(config: dict = BASELINE_CONFIG, output_name: str = "baseline") -> dict:
    golden = load_golden_set(GOLDEN_SET_PATH)
    per_query_results = []
    total_queries = len(golden)

    print(f"Running evaluation on {total_queries} queries...")

    for i, item in enumerate(golden):
        query = item["query"]
        relevant_skus = item["relevant_skus"]
        query_type = item["query_type"]

        t0 = time.perf_counter()
        for attempt in range(3):
            try:
                result = pipeline_run(query, config)
                break
            except Exception as e:
                if attempt < 2:
                    print(f"    retry {attempt + 1} after error: {e}")
                    time.sleep(2)
                else:
                    raise
        latency_ms = round((time.perf_counter() - t0) * 1000)

        chunks = result["chunks"]
        recall = recall_at_k(relevant_skus, chunks)

        per_query_results.append({
            "query": query,
            "query_type": query_type,
            "relevant_skus": relevant_skus,
            "retrieved_skus": [c["sku"] for c in chunks],
            "retrieved_scores": [round(c["score"], 4) for c in chunks],
            "recall_at_5": recall,
            "answer": result["answer"],
            "ground_truth_answer": item["ground_truth_answer"],
            "latency_ms": latency_ms,
        })

        status = "✓" if recall else "✗"
        print(f"  [{i+1:02d}/{total_queries}] {status} {query_type:<25} {query[:55]}")

    recall_at_5 = round(sum(r["recall_at_5"] for r in per_query_results) / total_queries, 4)
    avg_latency_ms = round(sum(r["latency_ms"] for r in per_query_results) / total_queries)

    output = {
        "config": {
            "chunk_size": config["chunk_size"],
            "chunk_overlap": config["chunk_overlap"],
            "embedding_model": config["embedding_model"],
            "k": config["retrieval_k"],
            "search_type": config["search_type"],
            "collection_name": config["collection_name"],
        },
        "metrics": {
            "recall_at_5": recall_at_5,
            "faithfulness": None,
            "answer_relevance": None,
            "avg_latency_ms": avg_latency_ms,
        },
        "per_query_results": per_query_results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{output_name}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"\nRecall@5:      {recall_at_5:.2%}")
    print(f"Avg latency:   {avg_latency_ms}ms")
    print(f"Results saved: {out_path}")

    _print_failure_summary(per_query_results)

    return output


def _print_failure_summary(results: list[dict]):
    failures = [r for r in results if r["recall_at_5"] == 0]
    print(f"\nFailures: {len(failures)}/{len(results)}")

    from collections import Counter
    by_type = Counter(r["query_type"] for r in failures)
    total_by_type = Counter(r["query_type"] for r in results)

    print("\nFailure rate by query type:")
    for qtype, fail_count in sorted(by_type.items(), key=lambda x: -x[1]):
        total = total_by_type[qtype]
        print(f"  {qtype:<25} {fail_count}/{total}  ({fail_count/total:.0%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS.keys(), default="baseline")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    config = CONFIGS[args.config]
    output_name = args.output or args.config
    print(f"Config: {args.config}  (chunk_size={config['chunk_size']}, overlap={config['chunk_overlap']})")
    evaluate(config=config, output_name=output_name)
