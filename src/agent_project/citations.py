"""Deterministic citation verification for evidence-grounded RAG answers.

Ensures in ordinary Python code that every citation included in the agent's
answer corresponds strictly to a retrieved document fragment or an executed
domain tool observation from the current graph state.
"""

from __future__ import annotations
import json
import re
from typing import Any, Dict, List, Optional, Sequence, Set

# Match standalone [...] tags (excluding markdown links [...](...))
_BRACKET_TAG_RE = re.compile(r"\[([^\[\]]+)\](?!\()")
_DOC_REF_RE = re.compile(r"^[A-Za-z0-9_.\-]+\.(?:md|txt|pdf|docx)(?:#chunk-\d+)?$", re.IGNORECASE)
_TOOL_REF_RE = re.compile(r"^tool:[A-Za-z0-9_]+$")
_NUMERIC_OR_SOURCE_RE = re.compile(r"^(?:[1-9]\d?|source:.+)$", re.IGNORECASE)


def extract_citation_tokens(text: str) -> List[str]:
    """Extract citation candidate tokens from standalone `[...]` tags."""
    tokens: List[str] = []
    for match in _BRACKET_TAG_RE.finditer(text):
        raw_inside = match.group(1).strip()
        if not raw_inside:
            continue
        parts = [p.strip() for p in re.split(r"[,;]", raw_inside) if p.strip()]
        for part in parts:
            if (
                _DOC_REF_RE.match(part)
                or _TOOL_REF_RE.match(part)
                or _NUMERIC_OR_SOURCE_RE.match(part)
            ):
                tokens.append(part)
    return tokens


def strip_rejected_citations(text: str, rejected: Sequence[str]) -> str:
    """Remove unverified citation markers from text so no fake source remains visible."""
    if not rejected:
        return text
    rejected_set = set(rejected)

    def _replace(match: re.Match[str]) -> str:
        raw_inside = match.group(1).strip()
        parts = [p.strip() for p in re.split(r"[,;]", raw_inside) if p.strip()]
        kept = [p for p in parts if p not in rejected_set]
        if len(kept) == len(parts):
            return match.group(0)
        if not kept:
            return ""
        return "[" + ", ".join(kept) + "]"

    cleaned = _BRACKET_TAG_RE.sub(_replace, text)
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned.strip()


def verify_answer_citations(
    answer_text: str,
    retrieved_chunks: Sequence[Dict[str, Any]],
    tool_observations: Sequence[Dict[str, Any]] = (),
) -> Dict[str, Any]:
    """Validate that answer citations exclusively reference retrieved chunks or executed tools."""
    allowed_sources: Set[str] = {str(c["source"]) for c in retrieved_chunks if "source" in c}
    allowed_chunk_ids: Set[str] = {str(c["chunk_id"]) for c in retrieved_chunks if "chunk_id" in c}
    allowed_tools: Set[str] = {
        f"tool:{obs['tool_name']}"
        for obs in tool_observations
        if obs.get("status") == "success" and obs.get("tool_name")
    }
    allowed_all = allowed_sources | allowed_chunk_ids | allowed_tools

    tokens = extract_citation_tokens(answer_text)
    verified: List[str] = []
    rejected: List[str] = []

    for tok in tokens:
        if tok in allowed_all:
            if tok not in verified:
                verified.append(tok)
        else:
            if tok not in rejected:
                rejected.append(tok)

    is_valid = len(rejected) == 0 and len(verified) > 0
    sanitized = strip_rejected_citations(answer_text, rejected)

    return {
        "is_valid": is_valid,
        "has_any_citation": len(tokens) > 0,
        "verified_citations": verified,
        "rejected_citations": rejected,
        "allowed_sources": sorted(allowed_sources),
        "allowed_chunk_ids": sorted(allowed_chunk_ids),
        "sanitized_answer": sanitized,
    }


def format_rag_chunks(
    chunks: Sequence[Dict[str, Any]],
    *,
    max_chars: Optional[int] = None,
    compact: bool = False,
) -> str:
    """Format retrieved RAG fragments consistently for evidence assessment and repair prompts."""
    if not chunks:
        return "(No document fragments retrieved)"
    lines: List[str] = []
    for c in chunks:
        text = str(c.get("text", ""))
        if max_chars is not None:
            text = text[:max_chars]
        if compact:
            lines.append(f"- [{c['chunk_id']}] ({c['source']}): {text}")
        else:
            lines.append(
                f"- ID: [{c['chunk_id']}] | Source: {c['source']} | Section: {c.get('section', '')} "
                f"| Similarity: {c.get('score', 0.0)}\n  Content: {text}"
            )
    return "\n".join(lines)


def format_tool_observations(tool_obs: Sequence[Dict[str, Any]]) -> str:
    """Format domain tool observations consistently for grounded RAG synthesis."""
    if not tool_obs:
        return "(No domain tool observations)"
    return "\n".join(
        f"- Tool [tool:{obs['tool_name']}] | Status: {obs.get('status')}\n"
        f"  Result: {json.dumps(obs.get('result'), ensure_ascii=False)}"
        for obs in tool_obs
    )
