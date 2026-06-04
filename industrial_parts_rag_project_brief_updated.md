# Company Policy RAG Agent — Project Brief

## For Claude Code Handoff

---

## Overview

Build a RAG-powered Q\&A agent for a company policy assistant. The system ingests a synthetic corpus of \~200 internal policy documents for a fictional company called **Meridian Dynamics** (covering HR, IT, Finance, Legal, Security, Procurement, Facilities, Engineering, Sales, and Data Governance), chunks and indexes them into a vector store, and answers natural language queries from employees.

This project is designed as a **deliberate practice environment** for RAG system design decisions — chunking strategy, embedding choice, retrieval mechanics, hybrid search, evaluation, and observability. Every architectural decision should be logged, measured against a baseline, and documentable.

The policy domain is well-suited to semantic search: documents vary in length, structure, and vocabulary, and queries naturally require semantic understanding (eligibility checks, approval workflows, exception handling, cross-policy synthesis).

---

## Primary Learning Goals

1. Practice chunking strategy experiments (fixed-size vs. semantic vs. sentence-boundary)  
2. Practice retrieval experiments (pure vector vs. hybrid search vs. reranking)  
3. Build and use a golden test set for rigorous evaluation (Recall@k, faithfulness)  
4. Implement production-grade observability (query logging, latency tracking, failure handling)  
5. Write tests that prove the pipeline works — unit, integration, and regression

---

## Tech Stack

- **Language:** Python 3.11+  
- **Vector store:** Qdrant (local via Docker)  
- **Embeddings:** OpenAI `text-embedding-3-small` (baseline), with option to swap in `sentence-transformers`  
- **LLM:** OpenAI GPT-4o via API  
- **Chunking / document processing:** LangChain text splitters  
- **Orchestration:** LangChain LCEL or LangGraph (keep simple — this is RAG-first, not agent-first)  
- **Evaluation:** RAGAS library  
- **Logging:** Loguru  
- **UI:** Streamlit (lightweight query interface)  
- **Testing:** pytest  
- **Experiment tracking:** local JSON logs (no MLflow needed at this scale)  
- **Containerization:** Docker Compose (Qdrant \+ app)

---

## Corpus Design

### Synthetic Dataset (\~200 documents)

The corpus is `data/raw/corpus.jsonl` — 200 internal policy documents for Meridian Dynamics, generated with deliberate messiness to stress-test the pipeline.

#### Departments (~20–30 documents each)

Human Resources, Information Technology, Finance, Legal & Compliance, Security, Procurement, Facilities, Engineering & Product, Sales & Customer Success, Data Governance & Privacy

#### Per-Document Schema

Each document contains:

- `doc_id` / `sku`: unique identifier (e.g. `HR-PAID-TIME-OFF-001`)  
- `title` / `product_name`: policy title  
- `department` / `category`: department and normalized category  
- `document_text`: fully rendered text fed to the chunker  
- `body`, `policy_details`, `notes`: structured fields (not indexed — content flows through `document_text`)  
- `related_documents`, `tags`, `messiness_flags`, `near_duplicate_of`: metadata for eval and debugging

#### Deliberate Messiness Injected

- **10 documents** — `buried_exception`: critical exception appears only in the `Notes` field  
- **10 documents** — `near_duplicate`: resembles another policy but differs by region, date, or threshold  
- **10 documents** — `short_sparse_memo`: very short with minimal metadata  
- **10 documents** — `long_verbose_policy`: 500+ word body before the decisive rule appears  
- **5 documents** — `missing_approval_metadata`: approval required in body text but blank in structured fields  
- **5 documents** — `conflicting_or_ambiguous`: body and policy\_details contradict each other

Do not store `messiness_flags` in the vector store payload — keep it in the index CSV for post-hoc eval analysis only.

---

## Golden Test Set (50 QA pairs)

Stored at `data/golden_test_set.json`. Each QA pair has:

- `query`: natural language question  
- `ground_truth_answer`: the correct answer  
- `relevant_skus` / `relevant_doc_ids`: list of document IDs that must be retrieved for correct answer  
- `query_type`: tag for analysis

### Query Type Distribution

| Type | Count | Example |
| :---- | :---- | :---- |
| single\_policy\_lookup | 10 | "For SEC-PRODUCTION-SYSTEM-018, what approval is required?" |
| multi\_condition\_eligibility | 10 | "Which policies require both manager and legal sign-off?" |
| exception\_buried\_info | 10 | Questions where the answer is only in the Notes field |
| approval\_workflow | 8 | "What is the approval chain for a procurement over $50k?" |
| conflict\_recency | 7 | Queries where two policies conflict and the newer one governs |
| cross\_document\_synthesis | 5 | Queries requiring information from 2+ documents |

---

## Project Structure

industrial-parts-rag/

├── data/

│   ├── raw/                    \# Generated product documents (.txt or .json)

│   ├── golden\_test\_set.json    \# 50 QA pairs with ground truth

│   └── reference/              \# Any lookup tables

├── src/

│   ├── generate\_corpus.py      \# Script to generate synthetic dataset via GPT-4o

│   ├── ingest.py               \# Load, chunk, embed, upsert to Qdrant

│   ├── retriever.py            \# Retrieval logic (vector, hybrid, reranked)

│   ├── pipeline.py             \# End-to-end RAG pipeline (retrieve → generate)

│   ├── evaluate.py             \# Run golden test set, compute metrics, log results

│   └── config.py               \# Centralized config (chunk size, k, model names)

├── experiments/

│   └── results/                \# JSON logs from each experiment run

├── tests/

│   ├── test\_chunking.py

│   ├── test\_retrieval.py

│   └── test\_pipeline.py

├── app.py                      \# Streamlit UI

├── docker-compose.yml          \# Qdrant \+ app

├── requirements.txt

└── README.md                   \# Decision log (see template below)

---

## Build Stages

### Stage 0 — Corpus Generation

Generate the synthetic dataset using GPT-4o. Store each product as a `.txt` file in `data/raw/`. Generate the golden test set simultaneously. Do not proceed to ingestion until both exist.

Validation checkpoint:

- [ ] \~200 product documents exist in `data/raw/`  
- [ ] `golden_test_set.json` has 50 QA pairs with all required fields  
- [ ] At least 40 documents have the deliberate messiness properties described above

---

### Stage 1 — Ingestion Pipeline (Baseline)

Build `ingest.py` with the baseline configuration:

- **Chunking:** `RecursiveCharacterTextSplitter`, chunk\_size=512, overlap=50  
- **Embedding:** `text-embedding-3-small`  
- **Vector store:** Qdrant local, single collection `parts_baseline`  
- **Metadata:** store SKU, category, chunk\_index per vector

Validation checkpoint:

- [ ] All documents ingest without errors  
- [ ] Qdrant collection has expected vector count (\~200 docs × avg chunks per doc)  
- [ ] Spot-check: query "ball valve pressure rating" returns relevant chunks

---

### Stage 2 — Retrieval \+ Generation (Baseline)

Build `retriever.py` (pure vector search, top-5) and `pipeline.py` (retrieve → prompt → generate).

Prompt template:

You are a company policy assistant for Meridian Dynamics.

Answer the question using ONLY the policy information provided below.

If the answer is not contained in the provided context, say "I don't have that information."

Cite the Document ID of the policy you are referencing.

Context:

{retrieved\_chunks}

Question: {query}

Validation checkpoint:

- [ ] Pipeline runs end-to-end on 5 manual test queries  
- [ ] Handles empty retrieval gracefully (no crash, appropriate fallback message)  
- [ ] Logs each query, retrieved chunks, and generated answer to file

---

### Stage 3 — Evaluation Harness

Build `evaluate.py` to run the full golden test set and compute metrics.

Metrics to compute:

- **Recall@5:** Did the correct document ID appear in the top-5 retrieved chunks?  
- **Faithfulness:** Is the answer grounded in retrieved context? (use RAGAS or LLM-as-judge)  
- **Answer relevance:** Does the answer address the question?  
- **Latency:** Per-query end-to-end time

Output: save results to `experiments/results/baseline.json` with this schema:

{

  "config": { "chunk\_size": 512, "overlap": 50, "embedding": "text-embedding-3-small", "k": 5, "search\_type": "vector" },

  "metrics": { "recall\_at\_5": 0.0, "faithfulness": 0.0, "answer\_relevance": 0.0, "avg\_latency\_ms": 0 },

  "per\_query\_results": \[ ... \]

}

Validation checkpoint:

- [ ] `evaluate.py` runs without errors on full 50-query golden set  
- [ ] Baseline metrics are recorded  
- [ ] At least one failure case identified and logged

---

### Stage 3.5 — Fine-tuning context: when RAG isn't enough

This stage doesn't add code. It adds structured thinking that belongs in your README and that you should be able to articulate in an interview.

After running the baseline eval in Stage 3, answer the following in your README decision log:

**Failure mode analysis:** Look at your per-query results. Which query types failed most — single-attribute, compatibility, or buried-info queries? For each failure category, diagnose whether the failure is a retrieval problem (context recall was low — the right chunk wasn't fetched) or a generation problem (the right chunk was fetched but the answer was wrong or hallucinated).

**The fine-tuning vs. RAG decision:** Write a short entry in the decision log under "Why GPT-4o via API rather than a fine-tuned model." Cover: what behavior fine-tuning would change vs. what RAG handles, what a fine-tuning dataset for this domain would need to look like (prompt/completion pairs for parts queries), and at what point a fine-tuned smaller model would outperform a prompted larger one for this use case.

**Embedding fine-tuning note:** The baseline uses `text-embedding-3-small`. Document in the README: what a domain-fine-tuned embedding model would give you that a general-purpose one doesn't, and what you'd need to construct to train one (query/relevant-passage pairs from the parts catalog). You don't need to implement this — you need to be able to explain the tradeoff.

This stage ensures that when an InstaLily engineer asks "why not fine-tune?" you have a grounded answer backed by your actual eval numbers, not a generic response.

---

### Stage 4 — Chunking Experiments

Run two experiments against baseline. Change ONLY chunk size. Everything else stays identical.

**Experiment A:** chunk\_size=256, overlap=25 **Experiment B:** chunk\_size=1024, overlap=100

For each:

1. Create a new Qdrant collection (don't overwrite baseline)  
2. Re-ingest with new chunk config  
3. Run `evaluate.py` against golden test set  
4. Save results to `experiments/results/chunk_256.json` and `chunk_1024.json`

Analysis: compare Recall@5 and faithfulness across all three. Document findings in README.

---

### Stage 5 — Retrieval Experiments

Build on the best-performing chunk config from Stage 4\.

**Experiment C — Hybrid search:** combine vector similarity with BM25 keyword search using LangChain's `EnsembleRetriever`. Test on golden set.

**Experiment D — Reranking:** after top-10 vector retrieval, apply a cross-encoder reranker (use `cross-encoder/ms-marco-MiniLM-L-6-v2` from sentence-transformers) to rerank to top-5.

Save results, update comparison table in README.

---

### Stage 6 — Observability \+ Error Handling

Harden the pipeline for production-like robustness.

- Structured logging with Loguru: every query gets a trace with query text, retrieved chunk IDs, similarity scores, latency breakdown (retrieval ms, generation ms), and final answer  
- Empty retrieval handling: if top chunk similarity score \< 0.5, return a "low confidence" response rather than hallucinating  
- LLM failure handling: retry with exponential backoff on OpenAI API errors  
- Rate limit handling: add a simple token bucket or use tenacity

---

### Stage 7 — Test Suite

Write pytest tests covering:

- `test_chunking.py`: given a known document, assert chunks are within size bounds; assert overlap is correct; assert no chunk is empty  
- `test_retrieval.py`: given a known query, assert correct SKU appears in top-5; test empty corpus returns graceful fallback  
- `test_pipeline.py`: integration test — run 5 golden queries end-to-end, assert answers are non-empty and contain expected SKU citations

Use fixtures and mock OpenAI calls where appropriate to avoid API costs on every test run.

---

### Stage 8 — Streamlit UI

Simple query interface:

- Text input for natural language query  
- Display retrieved chunks (with SKU, similarity score, chunk text)  
- Display generated answer  
- Show latency breakdown  
- A "debug mode" toggle that shows the full prompt sent to the LLM

---

## README Decision Log Template

For each architectural decision, document:

\#\# Decision: \[e.g. Chunk Size\]

\*\*Choice:\*\* 256 tokens with 25 token overlap

\*\*Alternatives considered:\*\*

\- 512 tokens (baseline)

\- 1024 tokens

\*\*Why I chose this:\*\*

\[Your reasoning\]

\*\*Evidence:\*\*

| Config | Recall@5 | Faithfulness | Latency |

|--------|----------|--------------|---------|

| 512    | 0.71     | 0.84         | 310ms   |

| 256    | 0.78     | 0.81         | 290ms   |

| 1024   | 0.68     | 0.87         | 340ms   |

\*\*Tradeoff:\*\*

Smaller chunks improve retrieval precision but occasionally cut off context needed for multi-attribute answers. 256 was the best balance for this corpus.

\*\*What I'd do with more time:\*\*

Test semantic chunking (split on paragraph/section boundaries rather than token count).

---

## Config Object (centralize in `config.py`)

BASELINE\_CONFIG \= {

    "chunk\_size": 512,

    "chunk\_overlap": 50,

    "embedding\_model": "text-embedding-3-small",

    "retrieval\_k": 5,

    "search\_type": "vector",  \# "vector" | "hybrid" | "reranked"

    "similarity\_threshold": 0.5,

    "llm\_model": "gpt-4o",

    "collection\_name": "parts\_baseline"

}

All experiment configs should be diffs from this baseline. Never hardcode values outside `config.py`.

---

### Stage 9 — Deployment

Deploy the full system to Railway so it's accessible via a public URL. The target state: anyone with the URL can open the Streamlit UI, run queries against the indexed catalog, and get answers — without touching your machine.

---

#### Architecture Decision: Ingestion vs. Runtime Indexing

Before deployment, make an explicit architectural decision and document it in the README:

**Ingestion is a one-time job, not an app startup step.**

`ingest.py` runs once, populates Qdrant with embeddings, and the app never re-indexes. The Streamlit app only queries against an already-populated collection. This matters because:

- Re-embedding 200 documents on every cold start is wasteful and slow  
- It mirrors how production RAG systems work (catalog updates are pipeline jobs, not app logic)  
- It forces you to think about data freshness as a separate concern

Document this decision in the README under "Architecture Decisions."

---

#### Dockerfile (app)

FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install \--no-cache-dir \-r requirements.txt

COPY . .

EXPOSE 8501

HEALTHCHECK CMD curl \--fail http://localhost:8501/\_stcore/health || exit 1

CMD \["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"\]

---

#### docker-compose.yml (local dev)

version: "3.9"

services:

  qdrant:

    image: qdrant/qdrant:latest

    ports:

      \- "6333:6333"

    volumes:

      \- qdrant\_storage:/qdrant/storage

  app:

    build: .

    ports:

      \- "8501:8501"

    environment:

      \- OPENAI\_API\_KEY=${OPENAI\_API\_KEY}

      \- QDRANT\_HOST=qdrant

      \- QDRANT\_PORT=6333

    depends\_on:

      \- qdrant

volumes:

  qdrant\_storage:

---

#### Railway Deployment Steps

1. **Qdrant on Railway**  
     
   - Deploy Qdrant as a standalone Railway service using the `qdrant/qdrant` Docker image  
   - Attach a Railway volume at `/qdrant/storage` for persistence — this ensures your indexed collection survives redeployments  
   - Note the internal Railway URL (e.g. `qdrant.railway.internal:6333`) — this is what your app service connects to

   

2. **App service on Railway**  
     
   - Connect your GitHub repo to Railway  
   - Railway auto-detects the Dockerfile and builds the image  
   - Set environment variables in Railway's dashboard (never in code):  
       
     OPENAI\_API\_KEY=sk-...  
       
     QDRANT\_HOST=qdrant.railway.internal  
       
     QDRANT\_PORT=6333  
       
     QDRANT\_COLLECTION=parts\_baseline

     
3. **Run ingestion as a one-time Railway job**  
     
   - After both services are live, run `ingest.py` once as a Railway one-off command  
   - This populates Qdrant on the Railway volume with your embedded corpus  
   - Verify via Qdrant's dashboard (`/dashboard` on the Qdrant service URL) that the collection exists and vector count looks right

   

4. **Confirm public URL is live**  
     
   - Railway assigns a public URL to your app service (e.g. `industrial-parts-rag.up.railway.app`)  
   - Test 5 queries from the golden test set via the public URL  
   - Add the URL to the top of your README

---

#### Secrets Management Checklist

- [ ] No API keys anywhere in code or committed files  
- [ ] `.env` is in `.gitignore`  
- [ ] All secrets set via Railway environment variables dashboard  
- [ ] `config.py` reads from `os.environ` with clear error messages if a variable is missing:

import os

OPENAI\_API\_KEY \= os.environ.get("OPENAI\_API\_KEY")

if not OPENAI\_API\_KEY:

    raise EnvironmentError("OPENAI\_API\_KEY is not set. Add it to your environment or Railway dashboard.")

---

#### Health Check \+ Graceful Startup

Add a startup check in `app.py` that verifies Qdrant is reachable and the collection exists before rendering the query UI. If not, show a clear error state rather than a crash:

from qdrant\_client import QdrantClient

import streamlit as st

@st.cache\_resource

def get\_qdrant\_client():

    client \= QdrantClient(host=os.environ\["QDRANT\_HOST"\], port=int(os.environ\["QDRANT\_PORT"\]))

    collections \= \[c.name for c in client.get\_collections().collections\]

    if os.environ\["QDRANT\_COLLECTION"\] not in collections:

        st.error("Vector store not initialized. Run ingest.py first.")

        st.stop()

    return client

---

#### What This Demonstrates to InstaLily

| Signal | How it shows up |
| :---- | :---- |
| Production thinking | Ingestion separated from serving |
| Secrets hygiene | Zero keys in code or git history |
| Persistence | Qdrant data survives deploys via Railway volume |
| Operability | Health check, graceful error states |
| Shipping | Public URL they can actually open |

Add the public URL prominently at the top of your README. An interviewer who can click a link and run queries against your system in 30 seconds gets a fundamentally different impression than one who has to clone and run locally.

---

## What Success Looks Like

At the end of this project you should be able to:

1. Share a public Railway URL where the system is live and queryable  
2. Run `evaluate.py` and show a comparison table across at least 4 experiment configs  
3. Point to your README and explain every architectural decision with evidence — including the fine-tuning vs. RAG analysis from Stage 3.5  
4. Run `pytest` and have the test suite pass  
5. Demo the Streamlit UI answering queries about specific SKUs  
6. Explain what broke during retrieval experiments and why — not just what worked  
7. Walk through the deployment architecture: what runs where, how secrets are managed, why ingestion is separate from serving  
8. Answer "why not fine-tune?" with a grounded response backed by your eval numbers

The goal is not a polished product. The goal is a system you understand deeply enough to defend every decision under questioning — including the infrastructure decisions.  
