# Operations Brain — Pitch Summary

**Problem, in one line:** Indian industrial plants operate across 7–12
disconnected document systems; professionals lose ~35% of working hours
searching for information that already exists somewhere in the
organisation, and 25% of experienced engineers retire within a decade,
taking undocumented knowledge with them.

**What we built:** a unified intelligence layer that ingests any
combination of maintenance logs, safety procedures, regulatory standards,
and inspection reports, and makes their *collective* knowledge queryable,
graph-linked, and continuously compliance-checked — not just
individually searchable.

## Judging criteria

**Innovation (25%)** — Most document-QA tools stop at retrieval. Operations
Brain adds a compliance layer that actively cross-references documents
against each other to surface non-conformances no single document reveals
— the demo corpus shows a real safety gap (a hot-work permit issued without
a logged gas-clearance check) that only becomes visible when three separate
documents are read together. That's the actual "data present, unacted upon"
failure pattern named in the problem brief, solved rather than described.

**Business impact (25%)** — Every minute an engineer spends re-deriving
information that exists on file is a minute not spent on the work itself.
A copilot that answers with citations in seconds, plus a compliance agent
that runs on every ingest instead of only at audit time, converts knowledge
fragmentation from a standing cost into a one-time ingestion step.

**Technical excellence (20%)** — Full RAG pipeline (chunk → retrieve →
cite → synthesize), regex + LLM entity extraction feeding a real
relationship graph, and independently-testable compliance rule functions —
all runnable with zero external API keys (graceful extractive/regex
fallback), so reliability isn't a demo-day risk.

**Scalability (15%)** — Every component is built behind an interface
(retriever, store, entity extractor) with a named, documented swap-in for
its production-scale equivalent (dense embeddings + vector DB, graph
database, async ingestion queue) — see README "Scalability path".

**User experience (15%)** — One interface, four views (Copilot / Graph /
Compliance / Documents), designed around how a plant engineer actually
thinks about the problem — ask a question, see the relationships, see the
flags, see the source documents. Citations are clickable, not just footnotes.

## Suggested demo flow (3 minutes)

1. **Documents tab** → "Load sample corpus" (4 documents, ~2 seconds).
2. **Compliance tab** → point at the auto-surfaced HW-5502 gas-clearance
   gap — explain it spans 3 documents no one cross-referenced manually.
3. **Copilot tab** → ask *"Was hot work permit HW-5502 issued safely?"* —
   show the cited, multi-document answer.
4. **Knowledge Graph tab** → click the `HW-5502` node — show it's linked to
   `GD-C17`, `P-204`, and `OISD-STD-105` across all three source documents.
5. Close on the scalability path slide (from README) — this is a pattern,
   not a one-off script.
