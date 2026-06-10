from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from qdrant_client import QdrantClient

from config import BASELINE_CONFIG, QDRANT_URL, QDRANT_API_KEY


def retrieve(query: str, config: dict = BASELINE_CONFIG) -> list[dict]:
    if not query.strip():
        return []

    embedding = OpenAI().embeddings.create(
        model=config["embedding_model"],
        input=[query],
    ).data[0].embedding

    results = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=30).query_points(
        collection_name=config["collection_name"],
        query=embedding,
        limit=config["retrieval_k"],
        score_threshold=config["similarity_threshold"],
        with_payload=True,
    ).points

    return [
        {
            "text": r.payload["text"],
            "sku": r.payload["sku"],
            "category": r.payload["category"],
            "chunk_index": r.payload["chunk_index"],
            "score": r.score,
        }
        for r in results
    ]
