import argparse
import json
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from config import BASELINE_CONFIG, CONFIGS, QDRANT_URL, QDRANT_API_KEY

CORPUS_PATH = Path(__file__).parent.parent / "data_new" / "company_policy_rag_corpus_1000" / "data" / "corpus.jsonl"


def load_documents(path: Path) -> list[dict]:
    docs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


# Section headers present in every policy document. The preamble (metadata block
# before "Summary:") becomes a leading chunk; each header below starts a new chunk
# and stays attached to its body.
SECTION_HEADERS = [
    "Summary:",
    "Body:",
    "Policy Details:",
    "Approval Matrix:",
    "Threshold Table:",
    "Examples:",
]
_SECTION_PATTERN = re.compile(
    r"(?=^(?:" + "|".join(re.escape(h) for h in SECTION_HEADERS) + r"))",
    re.MULTILINE,
)


def _split_sections(text: str) -> list[str]:
    return [part.strip() for part in _SECTION_PATTERN.split(text) if part.strip()]


def chunk_documents(docs: list[dict], config: dict) -> list[dict]:
    if config.get("chunk_strategy") == "section":
        split = _split_sections
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )
        split = splitter.split_text

    chunks = []
    for doc in docs:
        for i, text in enumerate(split(doc["document_text"])):
            chunks.append({
                "text": text,
                "sku": doc["sku"],
                "category": doc["category"],
                "chunk_index": i,
            })
    return chunks


def embed_chunks(chunks: list[dict], config: dict) -> list[list[float]]:
    client = OpenAI()
    embeddings = []
    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch_texts = [c["text"] for c in chunks[i : i + batch_size]]
        response = client.embeddings.create(model=config["embedding_model"], input=batch_texts)
        embeddings.extend([item.embedding for item in response.data])
        print(f"  Embedded {min(i + batch_size, len(chunks))}/{len(chunks)}")
    return embeddings


def upsert_to_qdrant(chunks: list[dict], embeddings: list[list[float]], config: dict):
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)

    if client.collection_exists(config["collection_name"]):
        client.delete_collection(config["collection_name"])

    client.create_collection(
        collection_name=config["collection_name"],
        vectors_config=VectorParams(size=len(embeddings[0]), distance=Distance.COSINE),
    )

    batch_size = 50
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_embeddings = embeddings[i : i + batch_size]
        points = [
            PointStruct(
                id=i + j,
                vector=batch_embeddings[j],
                payload={
                    "text": batch_chunks[j]["text"],
                    "sku": batch_chunks[j]["sku"],
                    "category": batch_chunks[j]["category"],
                    "chunk_index": batch_chunks[j]["chunk_index"],
                },
            )
            for j in range(len(batch_chunks))
        ]
        client.upsert(collection_name=config["collection_name"], points=points)
        print(f"  Upserted {min(i + batch_size, len(chunks))}/{len(chunks)}")

    info = client.get_collection(config["collection_name"])
    print(f"Collection '{config['collection_name']}': {info.points_count} vectors")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIGS.keys(), default="baseline")
    args = parser.parse_args()
    config = CONFIGS[args.config]
    print(f"Config: {args.config}  (chunk_size={config['chunk_size']}, overlap={config['chunk_overlap']})")

    if not CORPUS_PATH.exists():
        print(f"Corpus not found at {CORPUS_PATH}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading documents from {CORPUS_PATH}...")
    docs = load_documents(CORPUS_PATH)
    print(f"  Loaded {len(docs)} documents")

    print("Chunking...")
    chunks = chunk_documents(docs, config)
    print(f"  Produced {len(chunks)} chunks")

    print("Embedding...")
    embeddings = embed_chunks(chunks, config)

    print("Upserting to Qdrant...")
    upsert_to_qdrant(chunks, embeddings, config)

    print("Done.")


if __name__ == "__main__":
    main()
