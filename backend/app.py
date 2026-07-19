from __future__ import annotations
import json
import os

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from store import store
from ingestion import ingest_document, read_pdf_bytes
from retriever import retriever
import knowledge_graph as kg
import compliance
import llm

app = FastAPI(title="Industrial Knowledge Intelligence Platform")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SAMPLE_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "sample_data")


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

@app.post("/api/ingest/sample-corpus")
def ingest_sample_corpus():
    """Loads the bundled demo documents (maintenance log, SOP, regulatory
    excerpt, inspection report) so judges can see a working cross-document
    story without needing to upload anything."""
    if not os.path.isdir(SAMPLE_DATA_DIR):
        raise HTTPException(404, "sample_data directory not found")
    loaded = []
    for fname in sorted(os.listdir(SAMPLE_DATA_DIR)):
        path = os.path.join(SAMPLE_DATA_DIR, fname)
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        doc = ingest_document(fname, text)
        kg_result = kg.process_document(doc)
        loaded.append({"filename": fname, "doc_id": doc.id, "doc_type": doc.doc_type, **kg_result})
    retriever.mark_dirty()
    findings = compliance.run_compliance_scan()
    return {"loaded": loaded, "compliance_findings": len(findings), "llm_available": llm.llm_available()}


@app.post("/api/ingest/upload")
async def ingest_upload(file: UploadFile = File(...)):
    raw = await file.read()
    if file.filename.lower().endswith(".pdf"):
        text = read_pdf_bytes(raw)
    else:
        text = raw.decode("utf-8", errors="ignore")
    if not text.strip():
        raise HTTPException(400, "Could not extract any text from the uploaded file")
    doc = ingest_document(file.filename, text)
    kg_result = kg.process_document(doc)
    retriever.mark_dirty()
    findings = compliance.run_compliance_scan()
    return {"doc_id": doc.id, "doc_type": doc.doc_type, **kg_result, "compliance_findings": len(findings)}


@app.get("/api/documents")
def list_documents():
    return [
        {"id": d.id, "filename": d.filename, "doc_type": d.doc_type, "ingested_at": d.ingested_at, "chars": len(d.text)}
        for d in store.documents.values()
    ]


@app.get("/api/stats")
def stats():
    return {**store.stats(), "llm_available": llm.llm_available()}


# ---------------------------------------------------------------------------
# Expert Knowledge Copilot (RAG chat)
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    question: str
    top_k: int = 5


@app.post("/api/chat")
def chat(req: ChatRequest):
    results = retriever.search(req.question, top_k=req.top_k)
    context_chunks = [
        {"id": f"S{i+1}", "filename": r.filename, "text": r.text, "doc_id": r.doc_id, "score": round(r.score, 3)}
        for i, r in enumerate(results)
    ]
    answer = llm.synthesize_answer(req.question, context_chunks)
    return {
        "answer": answer,
        "sources": [{k: c[k] for k in ("id", "filename", "doc_id", "score")} for c in context_chunks],
        "llm_available": llm.llm_available(),
    }


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE streaming variant — mirrors the async/SSE pattern used elsewhere
    so the copilot feels responsive even on longer synthesized answers."""
    results = retriever.search(req.question, top_k=req.top_k)
    context_chunks = [
        {"id": f"S{i+1}", "filename": r.filename, "text": r.text, "doc_id": r.doc_id, "score": round(r.score, 3)}
        for i, r in enumerate(results)
    ]
    sources = [{k: c[k] for k in ("id", "filename", "doc_id", "score")} for c in context_chunks]

    def event_gen():
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        answer = llm.synthesize_answer(req.question, context_chunks)
        # stream word-by-word for a responsive feel even though generation
        # above is not itself token-streamed (kept simple for the prototype;
        # swap for the Anthropic streaming API in production).
        for word in answer.split(" "):
            yield f"event: token\ndata: {json.dumps(word + ' ')}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Knowledge Graph
# ---------------------------------------------------------------------------

@app.get("/api/graph")
def get_graph():
    return kg.graph_snapshot()


# ---------------------------------------------------------------------------
# Compliance
# ---------------------------------------------------------------------------

@app.get("/api/compliance")
def get_compliance():
    return {"findings": store.compliance_findings}


@app.post("/api/compliance/rescan")
def rescan_compliance():
    findings = compliance.run_compliance_scan()
    return {"findings": findings}


# ---------------------------------------------------------------------------
# Static frontend
# ---------------------------------------------------------------------------

FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.isdir(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
