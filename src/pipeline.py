import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI

from config import BASELINE_CONFIG
from retriever import retrieve

LOG_PATH = Path(__file__).parent.parent / "experiments" / "results" / "query_log.jsonl"

PROMPT_TEMPLATE = """\
You are a company policy assistant for Meridian Dynamics.
Answer the question using ONLY the policy information provided below.
If the answer is not contained in the provided context, say "I don't have that information."
Cite the Document ID of the policy you are referencing.

Context:
{context}

Question: {query}"""


def _build_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(f"[SKU: {c['sku']}]\n{c['text']}" for c in chunks)


def _append_log(entry: dict):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def run(query: str, config: dict = BASELINE_CONFIG) -> dict:
    chunks = retrieve(query, config)

    if not chunks:
        answer = "I don't have that information."
        _append_log({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "retrieved_chunks": [],
            "answer": answer,
        })
        return {"answer": answer, "chunks": []}

    prompt = PROMPT_TEMPLATE.format(context=_build_context(chunks), query=query)

    answer = OpenAI().chat.completions.create(
        model=config["llm_model"],
        messages=[{"role": "user", "content": prompt}],
    ).choices[0].message.content

    _append_log({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "retrieved_chunks": chunks,
        "answer": answer,
    })

    return {"answer": answer, "chunks": chunks}


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) or "What is the pressure rating of VLV-1000?"
    result = run(query)
    print(f"\nAnswer:\n{result['answer']}\n")
    print("Retrieved chunks:")
    for c in result["chunks"]:
        print(f"  [{c['score']:.3f}] {c['sku']} — {c['text'][:80]}...")
