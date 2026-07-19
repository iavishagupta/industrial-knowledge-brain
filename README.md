# Operations Brain
### AI-Powered Industrial Knowledge Intelligence Platform
**ET AI Hackathon 2026 — Problem Statement 8**

Turns a plant's scattered documents — maintenance logs, safety SOPs, regulatory
standards, inspection reports — into one queryable, continuously-updated
intelligence layer, instead of 7–12 disconnected systems nobody has time to
cross-reference by hand.

---

## What it does

| Capability | Maps to problem statement | Where |
|---|---|---|
| **Expert Knowledge Copilot** | RAG-powered conversational layer with source citations, mobile-friendly | `/api/chat`, Copilot tab |
| **Universal Document Ingestion & Knowledge Graph** | Entity extraction (equipment, permits, standards, gas detectors) + cross-document relationship graph | `/api/graph`, Graph tab |
| **Quality & Regulatory Compliance Intelligence** | Rule-based + LLM-augmented gap detection against OISD/SOP/API standards | `/api/compliance`, Compliance tab |
| **Document corpus management** | Upload/ingest .txt and .pdf, auto-classification | `/api/ingest/*`, Documents tab |

### The demo story

The bundled sample corpus (`sample_data/`) is deliberately built so that **no
single document reveals the safety gap** — you have to connect three of them:

1. A **maintenance log** mentions hot work permit `HW-5502` was issued near
   gas detector `GD-C17` with no gas-clearance cross-check logged.
2. The **safety SOP** defines that cross-check as mandatory within 30 minutes
   of hot work, per OISD-STD-105.
3. An **inspection report**, filed weeks later, independently notices the
   same gap — and flags that it still hasn't been formally escalated per the
   SOP's 24-hour non-conformance rule.

The Compliance agent catches this automatically the moment all three
documents are ingested — surfacing in seconds what took a human inspector
weeks to notice manually. This is the core "data present, but unacted upon"
failure mode named in the problem statement, made concrete.

---

## Architecture

```
                    ┌─────────────────────────┐
                    │   Frontend (SPA)         │
                    │   Copilot / Graph /      │
                    │   Compliance / Documents │
                    └────────────┬─────────────┘
                                 │ REST + SSE
                    ┌────────────▼─────────────┐
                    │   FastAPI application      │
                    └──┬──────┬──────┬──────┬────┘
           ┌───────────┘      │      │      └───────────┐
           ▼                  ▼      ▼                   ▼
   ┌───────────────┐  ┌──────────┐ ┌──────────────┐ ┌──────────────┐
   │ Ingestion      │  │ Retriever│ │ Knowledge     │ │ Compliance    │
   │ (chunk+classify)│ │ (TF-IDF) │ │ Graph Agent   │ │ Agent         │
   └───────┬────────┘  └────┬─────┘ │ (entities +   │ │ (rules + LLM  │
           │                │       │  relations)   │ │  gap analysis)│
           ▼                ▼       └───────┬───────┘ └───────┬───────┘
   ┌────────────────────────────────────────┴─────────────────┘
   │                    In-memory Store                         │
   │        (documents · chunks · entities · relations)         │
   └──────────────────────────┬───────────────────────────────┘
                               │
                       ┌───────▼────────┐
                       │  Claude API     │  (ANTHROPIC_API_KEY)
                       │  answer         │  optional — falls back to
                       │  synthesis +    │  extractive/regex mode if
                       │  entity extract │  unset, so demo never breaks
                       └─────────────────┘
```

**Design choices made for the hackathon timeframe, with a clear production
upgrade path noted in code comments:**

- **Retrieval**: TF-IDF + cosine similarity (`backend/retriever.py`) —
  zero external dependencies or model downloads, runs entirely offline,
  swap-in point clearly marked for dense embeddings (sentence-transformers /
  Voyage / OpenAI) in production.
- **Storage**: in-memory (`backend/store.py`) — swap for Postgres+pgvector
  (chunks) and Neo4j/Memgraph (graph) at scale; the interface is already
  shaped like a repository so this is a backend swap, not a rewrite.
- **LLM**: Claude (`claude-sonnet-4-6`) for answer synthesis and
  higher-recall entity extraction, layered on top of deterministic regex
  extraction and rule-based compliance checks so the platform still produces
  useful, auditable output with **zero API key configured** — important for
  a live judged demo where network/API reliability shouldn't be the risk.
- **Compliance rules**: written as small, named, independently-testable
  functions (`backend/compliance.py`) — this is what makes the platform's
  output auditable to a safety officer or regulator, versus an opaque LLM
  verdict.

---

## Running it

```bash
cd backend
pip install -r requirements.txt

# optional — unlocks LLM-synthesized answers and higher-recall entity
# extraction; without it, the platform runs fully offline in extractive mode
export ANTHROPIC_API_KEY=sk-ant-...

uvicorn app:app --reload --port 8000
```

Open **http://localhost:8000** — go to the **Documents** tab and click
**Load sample corpus**, then try the Copilot, Knowledge Graph, and
Compliance tabs.

To try your own documents: **Documents → Upload document** (.txt or .pdf).

---

## Scalability path

- Retrieval: TF-IDF → hybrid BM25 + dense embeddings → managed vector DB
  (pgvector/Pinecone) once corpus exceeds single-machine memory.
- Graph: co-occurrence-based relations → typed ontology (equipment→permit
  `covers`, permit→standard `governed-by`) backed by a graph database once
  entity volume justifies dedicated infra.
- Ingestion: synchronous per-request → async queue (e.g. Celery/SQS) for
  bulk backfills of a plant's full historical archive.
- Multi-tenancy: current store is single-corpus; partitioning by facility ID
  is a straightforward addition to `store.py` given the repository-style
  interface.

## Evaluation focus (per problem statement)

- **Entity extraction accuracy**: regex layer gives deterministic recall on
  structured tags (equipment IDs, permit numbers, standard references); LLM
  layer adds recall on unstructured mentions (people, hazard conditions).
- **Query answer quality**: every Copilot answer is required (via system
  prompt) to cite specific source excerpts — no citation, no claim.
- **Compliance gap detection accuracy**: rule functions are independently
  testable and demonstrated against a corpus with a known, planted gap.
- **Time-to-answer vs traditional search**: cross-document questions that
  would require manually reading 3+ documents are answered in one query.
