"""
Universal Document Ingestion & Knowledge Graph Agent.

Extracts entities (equipment tags, permits, regulatory standards, gas
detectors, and — when an LLM is available — people and hazard conditions)
from each document, and links them into a shared graph so relationships
that span multiple documents (e.g. a permit mentioned in a maintenance log
AND in an inspection report) become visible and queryable.
"""
from __future__ import annotations
import re

from store import store, Document
import llm

CO_OCCURRENCE_WINDOW = 400  # characters, for inferring "mentioned near" relations


def process_document(doc: Document) -> dict:
    regex_entities = llm.extract_entities_regex(doc.text)
    llm_entities = llm.extract_entities_llm(doc.text) or {}

    merged: dict[str, list[str]] = {}
    for d in (regex_entities, llm_entities):
        for etype, names in d.items():
            merged.setdefault(etype, [])
            for n in names:
                if n not in merged[etype]:
                    merged[etype].append(n)

    created_entities = []
    for etype, names in merged.items():
        for name in names:
            ent = store.get_or_create_entity(name, etype, doc.id)
            created_entities.append(ent)

    # Infer co-occurrence relations: entities appearing within CO_OCCURRENCE_WINDOW
    # chars of each other in the source text are linked as "co-occurs-with".
    # This is what surfaces cross-document patterns like "permit X issued near gas
    # detector Y reading" without needing a hand-built ontology.
    positions = []
    for ent in created_entities:
        idx = doc.text.lower().find(ent.name.lower())
        if idx >= 0:
            positions.append((idx, ent))

    positions.sort(key=lambda p: p[0])
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            idx_a, ent_a = positions[i]
            idx_b, ent_b = positions[j]
            if idx_b - idx_a > CO_OCCURRENCE_WINDOW:
                break
            if ent_a.id == ent_b.id:
                continue
            store.add_relation(ent_a.id, ent_b.id, "co-occurs-with", doc.id)

    return {"doc_id": doc.id, "entities_found": len(created_entities), "by_type": {k: len(v) for k, v in merged.items()}}


def graph_snapshot() -> dict:
    nodes = [
        {
            "id": ent.id,
            "label": ent.name,
            "type": ent.type,
            "doc_count": len(ent.doc_ids),
        }
        for ent in store.entities.values()
    ]
    # Dedup relations (same pair+label across many docs) into weighted edges
    edge_weights: dict[tuple, dict] = {}
    for rel in store.relations:
        key = tuple(sorted([rel.source, rel.target])) + (rel.label,)
        if key not in edge_weights:
            edge_weights[key] = {"source": rel.source, "target": rel.target, "label": rel.label, "weight": 0, "doc_ids": set()}
        edge_weights[key]["weight"] += 1
        edge_weights[key]["doc_ids"].add(rel.doc_id)

    edges = [
        {**v, "doc_ids": list(v["doc_ids"])} for v in edge_weights.values()
    ]
    return {"nodes": nodes, "edges": edges}
