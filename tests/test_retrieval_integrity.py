"""
Fast, no-API-cost checks that the corpus, golden set, and Qdrant collections
are mutually consistent. These catch drift between the corpus and the
golden test set, and gaps in ingestion -- before running any retrieval.
"""
import json

import pytest

from config import CONFIGS


@pytest.fixture(scope="session")
def collection_info(qdrant_client):
    existing = {c.name for c in qdrant_client.get_collections().collections}
    info = {}
    for name, config in CONFIGS.items():
        coll = config["collection_name"]
        if coll not in existing:
            info[name] = None
            continue
        info[name] = qdrant_client.get_collection(coll)
    return info


def test_all_configured_collections_exist(collection_info):
    missing = [name for name, info in collection_info.items() if info is None]
    assert not missing, f"Missing Qdrant collections for configs: {missing}"


def test_collections_are_non_empty(collection_info):
    for name, info in collection_info.items():
        assert info.points_count > 0, f"Collection for config '{name}' has 0 points"


def test_golden_set_skus_exist_in_corpus(golden_set, corpus_skus):
    referenced_skus = set()
    for item in golden_set:
        referenced_skus.update(item["relevant_skus"])

    missing = referenced_skus - corpus_skus
    assert not missing, f"Golden set references SKUs not in corpus: {sorted(missing)}"


def test_golden_set_doc_ids_match_skus(golden_set):
    """sku is documented as an alias for doc_id -- confirm golden set agrees."""
    mismatches = []
    for item in golden_set:
        if sorted(item["relevant_doc_ids"]) != sorted(item["relevant_skus"]):
            mismatches.append(item["query"])

    assert not mismatches, f"relevant_doc_ids != relevant_skus for: {mismatches}"


def test_corpus_skus_are_unique(corpus):
    skus = [doc["sku"] for doc in corpus]
    duplicates = {s for s in skus if skus.count(s) > 1}
    assert not duplicates, f"Duplicate SKUs in corpus: {duplicates}"


@pytest.mark.parametrize("config_name", list(CONFIGS.keys()))
def test_collection_skus_cover_corpus(config_name, qdrant_client, corpus_skus):
    """Every corpus document should have at least one chunk in each collection."""
    config = CONFIGS[config_name]
    collection = config["collection_name"]

    seen_skus = set()
    next_offset = None
    while True:
        points, next_offset = qdrant_client.scroll(
            collection_name=collection,
            limit=1000,
            offset=next_offset,
            with_payload=["sku"],
        )
        seen_skus.update(p.payload["sku"] for p in points)
        if next_offset is None:
            break

    missing = corpus_skus - seen_skus
    assert not missing, (
        f"{config_name} ({collection}): {len(missing)} corpus SKUs have no "
        f"chunks, e.g. {sorted(missing)[:5]}"
    )


@pytest.mark.parametrize("config_name", list(CONFIGS.keys()))
def test_collection_payload_schema(config_name, qdrant_client):
    """Spot-check that payloads have the fields retriever.py depends on."""
    config = CONFIGS[config_name]
    collection = config["collection_name"]

    points, _ = qdrant_client.scroll(
        collection_name=collection,
        limit=20,
        with_payload=True,
    )
    assert points, f"No points returned from {collection}"

    required_fields = {"text", "sku", "category", "chunk_index"}
    for p in points:
        missing_fields = required_fields - set(p.payload.keys())
        assert not missing_fields, (
            f"{collection}: point {p.id} missing fields {missing_fields}"
        )
        assert p.payload["text"], f"{collection}: point {p.id} has empty text"
