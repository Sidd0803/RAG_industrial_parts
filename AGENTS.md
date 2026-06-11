# AGENTS.md

## Project Notes

### Active corpus
The active corpus is `data/raw/corpus.jsonl` — a 200-document synthetic dataset of internal company policies for a fictional company called **Meridian Dynamics** (HR, IT, Finance, Legal, Security, Procurement, Facilities, Engineering, Sales, Data Governance). This replaced the original industrial parts corpus, which was too templated and produced a uniform embedding space unsuitable for meaningful retrieval experiments.

The policy corpus is better suited to semantic search: documents vary in length, structure, and vocabulary, and the query types (eligibility checks, approval workflows, buried exceptions, cross-document synthesis) are naturally semantic rather than identifier-based.

The corpus is backward-compatible with the original pipeline: `sku` is an alias for `doc_id`, `category` is the normalized department, and `document_text` is the same field. No pipeline code needed to change.

The project description (`industrial_parts_rag_project_brief_updated.md`) still references the industrial parts domain — treat it as structural guidance only. The active domain is company policy.

### Build approach
Build in layers — one stage at a time, verify it works before moving to the next. Do not scaffold future stages ahead of time.
