# Meridian Dynamics Company Policy RAG Corpus, 1,000 Documents

Synthetic internal-policy corpus for RAG retrieval, chunking, reranking, and answer-generation evaluation.

## Files
- data/corpus.jsonl
- data/corpus.json
- data/corpus_index.csv
- data/documents.txt
- data/golden_test_set.json
- data/messiness_manifest.json
- data/schema.json

## Nuance added
Policy hierarchy, regional overrides, worker-type applicability, status/supersession, approval matrices, threshold tables, examples, cross-document dependencies, buried exceptions, and conflicting details.

## Compatibility
The fields sku, product_name, and category remain as aliases for doc_id, title, and normalized department.

Do not index messiness_flags for leakage-free evaluation.
