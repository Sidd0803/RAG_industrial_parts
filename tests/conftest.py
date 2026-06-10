import sys
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

GOLDEN_SET_PATH = ROOT / "data_new" / "company_policy_golden_test_set_150.json"
CORPUS_PATH = ROOT / "data_new" / "company_policy_rag_corpus_1000" / "data" / "corpus.jsonl"


@pytest.fixture(scope="session")
def golden_set() -> list[dict]:
    with open(GOLDEN_SET_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="session")
def corpus() -> list[dict]:
    docs = []
    with open(CORPUS_PATH) as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


@pytest.fixture(scope="session")
def corpus_skus(corpus) -> set[str]:
    return {doc["sku"] for doc in corpus}


@pytest.fixture(scope="session")
def qdrant_client():
    import os
    from qdrant_client import QdrantClient
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=30,
    )
