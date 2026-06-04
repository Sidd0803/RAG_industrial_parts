# Meridian Dynamics Company Policy RAG Corpus

Synthetic internal-policy dataset for testing RAG pipelines.

## Use case

A company-wide employee policy assistant that answers questions across HR, IT, Finance, Legal, Security, Procurement, Facilities, Engineering/Product, Sales/Customer Success, and Data Governance/Privacy.

## Files

- `data/corpus.jsonl`: one policy document object per line.
- `data/corpus.json`: full corpus as a JSON array.
- `data/corpus_index.csv`: inspection index for filtering and debugging.
- `data/documents.txt`: rendered plain-text documents for simple loaders.
- `data/golden_test_set.json`: 50 QA pairs for retrieval/evaluation.
- `data/messiness_manifest.json`: counts and definitions of injected messiness.

## Compatibility with prior SKU corpus

Each document includes `doc_id`, `sku` as an alias of `doc_id`, `title`, `product_name` as an alias of `title`, `department`, `category`, and `document_text`.

Do not index `messiness_flags` in a serious benchmark if you want to avoid label leakage.

## Golden test set distribution

- `single_policy_lookup`: 10
- `multi_condition_eligibility`: 10
- `exception_buried_info`: 10
- `approval_workflow`: 8
- `conflict_recency`: 7
- `cross_document_synthesis`: 5
