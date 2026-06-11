import os

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise EnvironmentError("OPENAI_API_KEY is not set. Add it to your .env file.")

QDRANT_URL = os.environ.get("QDRANT_URL")
if not QDRANT_URL:
    raise EnvironmentError("QDRANT_URL is not set. Add it to your .env file.")

QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
if not QDRANT_API_KEY:
    raise EnvironmentError("QDRANT_API_KEY is not set. Add it to your .env file.")

BASELINE_CONFIG = {
    "chunk_size": 512,
    "chunk_overlap": 50,
    "embedding_model": "text-embedding-3-small",
    "retrieval_k": 5,
    "search_type": "vector",
    "similarity_threshold": 0.5,
    "llm_model": "gpt-4o",
    "collection_name": "policy_baseline",
}

CHUNK_256_CONFIG = {
    **BASELINE_CONFIG,
    "chunk_size": 256,
    "chunk_overlap": 25,
    "collection_name": "policy_chunk_256",
}

CHUNK_1024_CONFIG = {
    **BASELINE_CONFIG,
    "chunk_size": 1024,
    "chunk_overlap": 100,
    "collection_name": "policy_chunk_1024",
}

SECTION_CONFIG = {
    **BASELINE_CONFIG,
    "chunk_strategy": "section",
    "collection_name": "policy_section",
}

CONFIGS = {
    "baseline": BASELINE_CONFIG,
    "chunk_256": CHUNK_256_CONFIG,
    "chunk_1024": CHUNK_1024_CONFIG,
    "section": SECTION_CONFIG,
}
