"""
Thin wrapper around the Anthropic API for two roles in this platform:
  1. Answer synthesis for the Expert Knowledge Copilot (grounded on retrieved chunks)
  2. Structured entity extraction for the Knowledge Graph agent

If ANTHROPIC_API_KEY is not set, both fall back to deterministic, fully
offline behavior (extractive summarization / regex extraction) so the demo
never breaks during judging because of a missing key or a flaky network.
Set ANTHROPIC_API_KEY to unlock full LLM-quality synthesis and extraction.
"""
from __future__ import annotations
import json
import os
import re

MODEL = "claude-sonnet-4-6"

_client = None
_client_checked = False


def _get_client():
    global _client, _client_checked
    if _client_checked:
        return _client
    _client_checked = True
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        _client = None
        return None
    try:
        import anthropic

        _client = anthropic.Anthropic(api_key=api_key)
    except Exception:
        _client = None
    return _client


def llm_available() -> bool:
    return _get_client() is not None


def synthesize_answer(question: str, context_chunks: list[dict]) -> str:
    """context_chunks: [{id, filename, text}] — id is the short citation tag e.g. [S1]"""
    client = _get_client()
    context_block = "\n\n".join(f"[{c['id']}] ({c['filename']})\n{c['text']}" for c in context_chunks)

    if client is None:
        return _extractive_fallback(question, context_chunks)

    system = (
        "You are the Expert Knowledge Copilot for an industrial plant's Operations Brain. "
        "Answer ONLY using the numbered source excerpts provided. Every factual claim must end "
        "with a citation tag like [S1] or [S2, S3] referencing the excerpt(s) it comes from. "
        "If the excerpts don't contain the answer, say so plainly instead of guessing. "
        "Be concise and operational — this is read by field technicians and engineers, not executives."
    )
    user = f"Question: {question}\n\nSource excerpts:\n{context_block}"

    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=700,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
    except Exception as e:
        return _extractive_fallback(question, context_chunks) + f"\n\n(LLM call failed, showing extractive fallback: {e})"


def _extractive_fallback(question: str, context_chunks: list[dict]) -> str:
    if not context_chunks:
        return "No relevant source material was found in the knowledge base for this question."
    lines = [f"Based on {len(context_chunks)} matching source excerpt(s):"]
    for c in context_chunks:
        snippet = c["text"].strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:260].rsplit(" ", 1)[0] + "..."
        lines.append(f"- {snippet} [{c['id']}]")
    lines.append(
        "\n(Set ANTHROPIC_API_KEY to enable synthesized, natural-language answers instead of raw excerpts.)"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Entity extraction
# ---------------------------------------------------------------------------

ENTITY_PATTERNS = {
    "equipment": re.compile(r"\b([A-Z]{1,3}-\d{2,4})\b"),
    "permit": re.compile(r"\b((?:WP|HW|NM)-\d{3,6})\b"),
    "standard": re.compile(r"\b(OISD-STD-\d+|SOP-[A-Z]+-\d+|ISO \d+|API \d+|Factory Act 1948(?:, Section \d+)?)\b"),
    "gas_detector": re.compile(r"\b(GD-[A-Z0-9]+)\b"),
}


def extract_entities_regex(text: str) -> dict[str, list[str]]:
    found: dict[str, list[str]] = {}
    for etype, pattern in ENTITY_PATTERNS.items():
        matches = sorted(set(pattern.findall(text)))
        if matches:
            found[etype] = matches
    return found


def extract_entities_llm(text: str) -> dict[str, list[str]] | None:
    """Optional higher-recall extraction via Claude. Returns None if no API key."""
    client = _get_client()
    if client is None:
        return None
    system = (
        "Extract industrial entities from the text as compact JSON only, no prose. "
        'Schema: {"equipment": [...], "permit": [...], "standard": [...], "gas_detector": [...], '
        '"person": [...], "hazard_condition": [...]}. Use short strings, IDs/tags where present. '
        "Omit empty categories. Output JSON only."
    )
    try:
        resp = client.messages.create(
            model=MODEL,
            max_tokens=500,
            system=system,
            messages=[{"role": "user", "content": text[:4000]}],
        )
        raw = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        raw = raw.strip()
        raw = re.sub(r"^```json|```$", "", raw, flags=re.MULTILINE).strip()
        return json.loads(raw)
    except Exception:
        return None
