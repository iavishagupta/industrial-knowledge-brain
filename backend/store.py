"""
In-memory data store for the hackathon prototype.

In production this is where you'd swap in Postgres + pgvector (or a managed
vector DB) for chunks/embeddings, and a graph database (Neo4j / Memgraph) for
the knowledge graph. Kept in-memory here so the whole thing runs with zero
external services for the demo.
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Document:
    id: str
    filename: str
    doc_type: str  # maintenance_log | safety_procedure | regulatory | inspection_report | other
    text: str
    ingested_at: str


@dataclass
class Chunk:
    id: str
    doc_id: str
    filename: str
    doc_type: str
    text: str
    chunk_index: int


@dataclass
class Entity:
    id: str
    name: str
    type: str  # equipment | permit | standard | gas_reading | person | hazard | date
    doc_ids: list = field(default_factory=list)


@dataclass
class Relation:
    source: str  # entity id
    target: str  # entity id
    label: str
    doc_id: str


class Store:
    def __init__(self):
        self._id_counter = itertools.count(1)
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.entities: dict[str, Entity] = {}
        self.entities_by_name: dict[str, str] = {}
        self.relations: list[Relation] = []
        self.compliance_findings: list[dict] = []

    def next_id(self, prefix: str) -> str:
        return f"{prefix}_{next(self._id_counter):05d}"

    def get_or_create_entity(self, name: str, etype: str, doc_id: str) -> Entity:
        key = f"{etype}:{name.strip().lower()}"
        eid = self.entities_by_name.get(key)
        if eid:
            ent = self.entities[eid]
            if doc_id not in ent.doc_ids:
                ent.doc_ids.append(doc_id)
            return ent
        eid = self.next_id("ent")
        ent = Entity(id=eid, name=name.strip(), type=etype, doc_ids=[doc_id])
        self.entities[eid] = ent
        self.entities_by_name[key] = eid
        return ent

    def add_relation(self, source_id: str, target_id: str, label: str, doc_id: str):
        self.relations.append(Relation(source=source_id, target=target_id, label=label, doc_id=doc_id))

    def stats(self) -> dict:
        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "entities": len(self.entities),
            "relations": len(self.relations),
            "compliance_findings": len(self.compliance_findings),
        }


store = Store()
