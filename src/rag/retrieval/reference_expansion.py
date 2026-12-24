"""General cross-reference expansion for queries referencing tables or equations.

When a user asks about a Table/Equation (e.g. "Can Table X be reproduced from Equation Y?")
and the retrieved chunks mention another Equation/Table inside the same document that is
not yet in top_k, this fetches that referenced chunk via BM25 within the same doc_id.
No document IDs, table numbers, or questions are hardcoded.
"""

from __future__ import annotations

import re

from rag.store.bm25_store import PersistentBM25Store
from rag.store.qdrant_store import ScoredChunk

_REF_MENTION_RE = re.compile(
    r"\b(Table|Equation|Eq\.)\s*\(?(\d+)\)?",
    re.IGNORECASE,
)


def _normalize_ref_label(kind: str, num: str) -> str:
    prefix = "table" if kind.lower().startswith("t") else "equation"
    return f"{prefix} {num}"


def _extract_refs_from_text(text: str) -> list[tuple[str, str]]:
    """Return ordered unique (canonical_label, search_phrase) pairs found in text."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for kind, num in _REF_MENTION_RE.findall(text):
        canon = _normalize_ref_label(kind, num)
        if canon in seen:
            continue
        seen.add(canon)
        phrase = f"({num}) equation" if canon.startswith("equation") else f"Table {num}."
        out.append((canon, phrase))
    return out


def _chunk_defines_ref(chunk: ScoredChunk, canon_label: str) -> bool:
    """Return True if chunk actually contains the definition/body of the ref (not just mention)."""
    kind, num = canon_label.split()
    txt = chunk.text
    if kind == "table":
        has_label = bool(re.search(rf"(?im)^\s*Table\s+{num}\.", txt))
        return bool(chunk.chunk_type == "table" and has_label) or (has_label and "|" in txt)
    # Equation definition: contains the display equation number "(num)" near '='.
    return bool(re.search(rf"=\s*[^\n]{{0,120}}\({num}\)|\(\s*{num}\s*\)\s*$", txt, re.M))


def expand_cross_references(
    query: str,
    hits: list[ScoredChunk],
    bm25_store: PersistentBM25Store,
    *,
    top_k: int = 5,
    max_added: int = 2,
) -> list[ScoredChunk]:
    """Append missing Table/Equation definitions mentioned by retrieved or requested text."""
    if not hits:
        return hits

    primary_doc_id = hits[0].doc_id
    requested: list[tuple[str, str, str]] = []
    seen_requested: set[tuple[str, str]] = set()

    for canon, phrase in _extract_refs_from_text(query):
        key = (primary_doc_id, canon)
        if key not in seen_requested:
            seen_requested.add(key)
            requested.append((primary_doc_id, canon, phrase))

    for hit in hits:
        for canon, phrase in _extract_refs_from_text(hit.text):
            key = (hit.doc_id, canon)
            if key not in seen_requested:
                seen_requested.add(key)
                requested.append((hit.doc_id, canon, phrase))

    if not requested:
        return hits

    existing_ids = {h.chunk_id for h in hits}
    missing_refs = [
        (doc_id, canon, phrase)
        for doc_id, canon, phrase in requested
        if not any(h.doc_id == doc_id and _chunk_defines_ref(h, canon) for h in hits)
    ]

    added: list[ScoredChunk] = []
    for doc_id, canon, phrase in missing_refs:
        if len(added) >= max_added:
            break
        candidates = bm25_store.search(phrase, top_k=40)
        match = next(
            (
                c
                for c in candidates
                if c.doc_id == doc_id
                and c.chunk_id not in existing_ids
                and _chunk_defines_ref(c, canon)
            ),
            None,
        )
        # Fallback: scan same-document chunks when display equation markers like "(7)"
        # get tokenized without punctuation in BM25.
        if match is None:
            for ch in bm25_store._chunks:  # noqa: SLF001
                if ch.doc_id != doc_id or ch.chunk_id in existing_ids:
                    continue
                sc = ScoredChunk(
                    chunk_id=ch.chunk_id,
                    doc_id=ch.doc_id,
                    title=ch.title,
                    year=ch.year,
                    section=ch.section,
                    page=ch.page,
                    end_page=ch.end_page,
                    chunk_type=ch.chunk_type,
                    token_count=ch.token_count,
                    text=ch.text,
                    prefixed_text=ch.prefixed_text,
                    score=0.0,
                    rank=0,
                    source="cross_ref_expanded",
                )
                if _chunk_defines_ref(sc, canon):
                    match = sc
                    break
        if match is not None:
            existing_ids.add(match.chunk_id)
            added.append(match.model_copy(update={"source": "cross_ref_expanded"}))

    if not added:
        return hits

    merged = list(hits)
    for new_ch in added:
        merged.append(new_ch.model_copy(update={"rank": len(merged) + 1}))
    return merged
