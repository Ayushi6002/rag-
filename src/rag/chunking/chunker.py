"""Section-aware tokenizer-counted chunker enforcing the 420-token hard limit.

Key guarantees:
- Counts tokens using the real embedding model tokenizer (including title/section prefix).
- Never exceeds hard_max_tokens (420) on ANY chunk (text, table, or equation).
- Long tables split by rows and repeat caption + header row on every split chunk.
- Deterministic UUID5 chunk_id values so re-runs produce identical IDs.
- Manual overrides are applied ONLY when verified_by_user is True.
- References and audit_notes are never included in searchable chunks.
"""

from __future__ import annotations

import hashlib
import unicodedata
import uuid
from typing import Any

from rag.chunking.schemas import Chunk
from rag.config import ChunkingConfig
from rag.extraction.schemas import ExtractedDocument, ExtractedTable, TypedBlock

CHUNK_UUID_NAMESPACE = uuid.UUID("9e8c3f12-4b61-4f5a-8a2c-51e7a1d0b223")
TINY_CHUNK_THRESHOLD = 80


def normalize_searchable_text(text: str) -> str:
    """Apply Unicode NFKC normalization for searchable text (ligatures, compatibility glyphs).

    Preserves standard math operators (e.g. ∑, ∏, ≥, ≤, ∈, −) and Greek letters.
    Raw extracted text inside ExtractedDocument is never mutated.
    """
    return unicodedata.normalize("NFKC", text)


def _count_tokens(tokenizer: Any, text: str) -> int:
    # Include special tokens [CLS]/[SEP] for accurate BGE / CrossEncoder budgeting.
    return len(tokenizer.encode(text, add_special_tokens=True, truncation=False))


def _truncate_or_slice_tokens(tokenizer: Any, text: str, max_tokens: int) -> list[str]:
    """Split an arbitrarily long text strictly into pieces of <= max_tokens (no special tokens)."""
    token_ids: list[int] = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not token_ids:
        return []
    safe_step = max(16, max_tokens)
    pieces: list[str] = []
    for start in range(0, len(token_ids), safe_step):
        piece = tokenizer.decode(token_ids[start : start + safe_step], skip_special_tokens=True)
        if piece.strip():
            pieces.append(piece.strip())
    return pieces


def _make_prefix(title: str, year: int | None, section: str, max_chars: int = 180) -> str:
    short_title = title.strip()
    if len(short_title) > 90:
        short_title = short_title[:87].rstrip() + "..."
    year_str = f" ({year})" if year else ""
    short_sec = section.strip()
    if len(short_sec) > 65:
        short_sec = short_sec[:62].rstrip() + "..."
    prefix = f"[{short_title}{year_str} | {short_sec}]\n"
    return prefix[:max_chars]


def _make_chunk_id(
    doc_id: str,
    section: str,
    page: int,
    chunk_type: str,
    chunk_index: int,
    prefixed_text: str,
) -> str:
    digest = hashlib.sha256(prefixed_text.encode("utf-8")).hexdigest()[:16]
    key = f"{doc_id}|{section}|{page}|{chunk_type}|{chunk_index}|{digest}"
    return str(uuid.uuid5(CHUNK_UUID_NAMESPACE, key))


def _format_table_row(row: list[str]) -> str:
    return "| " + " | ".join(cell.strip() for cell in row) + " |"


def _load_verified_overrides(
    manual_overrides: dict[str, Any] | None,
) -> tuple[dict[str, str], set[str], dict[tuple[str, int, int], str], set[str]]:
    """Separate verified overrides (applied) from unverified overrides (flagged only)."""
    verified_eq: dict[str, str] = {}
    unverified_eq: set[str] = set()
    verified_cells: dict[tuple[str, int, int], str] = {}
    unverified_tables: set[str] = set()

    if not manual_overrides:
        return verified_eq, unverified_eq, verified_cells, unverified_tables

    for entry in manual_overrides.get("overrides", []):
        is_verified = bool(entry.get("verified_by_user", False))
        t_type = entry.get("target_type")
        t_id = str(entry.get("target_id", ""))
        plain = str(entry.get("plain_text", ""))
        if t_type == "equation":
            if is_verified:
                verified_eq[t_id] = plain
            else:
                unverified_eq.add(t_id)
        elif t_type == "table_cell":
            if is_verified:
                r_idx = int(entry.get("row_index", 0))
                c_idx = int(entry.get("col_index", 0))
                verified_cells[(t_id, r_idx, c_idx)] = plain
            else:
                unverified_tables.add(t_id)

    return verified_eq, unverified_eq, verified_cells, unverified_tables


def _chunk_table(
    *,
    tbl: ExtractedTable,
    doc_id: str,
    title: str,
    year: int | None,
    section: str,
    tokenizer: Any,
    hard_max: int,
    verified_cells: dict[tuple[str, int, int], str],
    unverified_tables: set[str],
    start_index: int,
) -> list[Chunk]:
    """Keep table whole with caption; if over hard_max, split by rows and repeat header."""
    prefix = _make_prefix(title, year, section)
    has_unverified = tbl.table_id in unverified_tables
    applied_override = False

    # Copy rows so we never mutate the extracted document in memory.
    rows: list[list[str]] = []
    for r_idx, r in enumerate(tbl.rows):
        new_r = list(r)
        for c_idx in range(len(new_r)):
            key = (tbl.table_id, r_idx, c_idx)
            if key in verified_cells:
                new_r[c_idx] = verified_cells[key]
                applied_override = True
        rows.append(new_r)

    # Normalize searchable text with NFKC (raw doc text remains unchanged).
    caption_line = normalize_searchable_text(
        tbl.caption.strip() if tbl.caption else f"Table {tbl.table_number}"
    )
    header_lines: list[str] = [caption_line]
    if tbl.headers:
        header_lines.append(_format_table_row([normalize_searchable_text(h) for h in tbl.headers]))
        header_lines.append("| " + " | ".join("---" for _ in tbl.headers) + " |")
    header_block = "\n".join(header_lines)
    rows = [[normalize_searchable_text(c) for c in r] for r in rows]

    rows_block = "\n" + "\n".join(_format_table_row(r) for r in rows) if rows else ""
    full_body = header_block + rows_block
    full_prefixed = prefix + full_body
    full_tokens = _count_tokens(tokenizer, full_prefixed)

    if full_tokens <= hard_max:
        cid = _make_chunk_id(doc_id, section, tbl.page, "table", start_index, full_prefixed)
        return [
            Chunk(
                chunk_id=cid,
                doc_id=doc_id,
                title=title,
                year=year,
                section=section,
                page=tbl.page,
                end_page=tbl.page,
                chunk_type="table",
                chunk_index=start_index,
                table_id=tbl.table_id,
                table_part=1,
                table_total_parts=1,
                has_unverified_formula=has_unverified,
                manual_override_applied=applied_override,
                token_count=full_tokens,
                text=full_body,
                prefixed_text=full_prefixed,
            )
        ]

    # Split table by rows, repeating caption + header on every chunk.
    row_groups: list[list[str]] = []
    current_group: list[str] = []
    for row in rows:
        row_text = _format_table_row(row)
        candidate = prefix + header_block + "\n" + "\n".join(current_group + [row_text])
        if current_group and _count_tokens(tokenizer, candidate) > hard_max:
            row_groups.append(current_group)
            current_group = [row_text]
        else:
            # Guard against a single row + header exceeding hard_max.
            if not current_group and _count_tokens(tokenizer, candidate) > hard_max:
                overhead = _count_tokens(tokenizer, prefix + header_block + "\n")
                budget = max(24, hard_max - overhead - 4)
                for piece in _truncate_or_slice_tokens(tokenizer, row_text, budget):
                    row_groups.append([piece])
            else:
                current_group.append(row_text)
    if current_group:
        row_groups.append(current_group)

    total_parts = len(row_groups)
    out: list[Chunk] = []
    for part_idx, grp in enumerate(row_groups, 1):
        body = header_block + "\n" + "\n".join(grp)
        prefixed = prefix + body
        tok_count = _count_tokens(tokenizer, prefixed)
        # Final safety clamp in case decode/re-encode adds a boundary token.
        while tok_count > hard_max and len(body) > 40:
            body = body[:-20].rstrip()
            prefixed = prefix + body
            tok_count = _count_tokens(tokenizer, prefixed)
        idx = start_index + part_idx - 1
        cid = _make_chunk_id(doc_id, section, tbl.page, "table", idx, prefixed)
        out.append(
            Chunk(
                chunk_id=cid,
                doc_id=doc_id,
                title=title,
                year=year,
                section=section,
                page=tbl.page,
                end_page=tbl.page,
                chunk_type="table",
                chunk_index=idx,
                table_id=tbl.table_id,
                table_part=part_idx,
                table_total_parts=total_parts,
                has_unverified_formula=has_unverified,
                manual_override_applied=applied_override,
                token_count=tok_count,
                text=body,
                prefixed_text=prefixed,
            )
        )
    return out


def chunk_document(
    doc: ExtractedDocument,
    *,
    tokenizer: Any,
    config: ChunkingConfig,
    year: int | None = None,
    manual_overrides: dict[str, Any] | None = None,
) -> list[Chunk]:
    """Chunk an ExtractedDocument by section with strict <= hard_max_tokens guarantee."""
    hard_max = config.hard_max_tokens
    target_max = config.target_max_tokens
    overlap_tokens = max(20, int(round(config.target_min_tokens * config.overlap_ratio)))

    verified_eq, unverified_eq, verified_cells, unverified_tables = _load_verified_overrides(
        manual_overrides
    )

    chunks: list[Chunk] = []
    chunk_counter = 0

    # Group sequential body blocks by section while keeping tables separate.
    # References are already separated out of doc.blocks in extraction.
    buffer_blocks: list[TypedBlock] = []
    buffer_section = "Front Matter"
    buffer_has_unverified_eq = False
    buffer_applied_override = False

    def _flush_buffer() -> None:
        nonlocal chunk_counter, buffer_blocks, buffer_has_unverified_eq, buffer_applied_override
        if not buffer_blocks:
            return

        prefix = _make_prefix(doc.title, year, buffer_section)
        prefix_overhead = _count_tokens(tokenizer, prefix)
        body_budget = max(40, target_max - prefix_overhead)
        body_hard_budget = max(40, hard_max - prefix_overhead - 2)

        # Build (page, piece_text) units respecting token limits.
        units: list[tuple[int, str]] = []
        for blk in buffer_blocks:
            txt = normalize_searchable_text(blk.text.strip())
            if not txt:
                continue
            if _count_tokens(tokenizer, txt) <= body_hard_budget:
                units.append((blk.page, txt))
            else:
                for piece in _truncate_or_slice_tokens(tokenizer, txt, body_hard_budget):
                    units.append((blk.page, piece))

        if not units:
            buffer_blocks = []
            buffer_has_unverified_eq = False
            buffer_applied_override = False
            return

        current_units: list[tuple[int, str]] = []
        current_tokens = 0

        def _emit(group: list[tuple[int, str]]) -> None:
            nonlocal chunk_counter
            if not group:
                return
            body = "\n\n".join(u[1] for u in group).strip()
            if not body:
                return
            prefixed = prefix + body
            tok_count = _count_tokens(tokenizer, prefixed)
            # Final hard safety check — never emit an oversized chunk.
            if tok_count > hard_max:
                allowed = max(32, hard_max - prefix_overhead - 4)
                slices = _truncate_or_slice_tokens(tokenizer, body, allowed)
                for s_text in slices:
                    p_txt = prefix + s_text
                    tc = _count_tokens(tokenizer, p_txt)
                    while tc > hard_max and len(s_text) > 20:
                        s_text = s_text[:-15].rstrip()
                        p_txt = prefix + s_text
                        tc = _count_tokens(tokenizer, p_txt)
                    chunk_counter += 1
                    cid = _make_chunk_id(
                        doc.doc_id, buffer_section, group[0][0], "text", chunk_counter, p_txt
                    )
                    chunks.append(
                        Chunk(
                            chunk_id=cid,
                            doc_id=doc.doc_id,
                            title=doc.title,
                            year=year,
                            section=buffer_section,
                            page=group[0][0],
                            end_page=group[-1][0],
                            chunk_type="text",
                            chunk_index=chunk_counter,
                            has_unverified_formula=buffer_has_unverified_eq,
                            manual_override_applied=buffer_applied_override,
                            token_count=tc,
                            text=s_text,
                            prefixed_text=p_txt,
                        )
                    )
                return

            chunk_counter += 1
            cid = _make_chunk_id(
                doc.doc_id, buffer_section, group[0][0], "text", chunk_counter, prefixed
            )
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    doc_id=doc.doc_id,
                    title=doc.title,
                    year=year,
                    section=buffer_section,
                    page=group[0][0],
                    end_page=group[-1][0],
                    chunk_type="text",
                    chunk_index=chunk_counter,
                    has_unverified_formula=buffer_has_unverified_eq,
                    manual_override_applied=buffer_applied_override,
                    token_count=tok_count,
                    text=body,
                    prefixed_text=prefixed,
                )
            )

        for pg, unit_txt in units:
            u_toks = _count_tokens(tokenizer, unit_txt)
            if current_units and (current_tokens + u_toks > body_budget):
                _emit(current_units)
                # Build ~12% overlap tail from the previous chunk's units.
                overlap_group: list[tuple[int, str]] = []
                ov_toks = 0
                for prev_pg, prev_txt in reversed(current_units):
                    pt = _count_tokens(tokenizer, prev_txt)
                    if ov_toks + pt <= overlap_tokens:
                        overlap_group.insert(0, (prev_pg, prev_txt))
                        ov_toks += pt
                    elif not overlap_group:
                        # Slice tail tokens of the last unit for overlap.
                        ids = tokenizer.encode(prev_txt, add_special_tokens=False, truncation=False)
                        tail = tokenizer.decode(ids[-overlap_tokens:], skip_special_tokens=True)
                        if tail.strip():
                            overlap_group.append((prev_pg, tail.strip()))
                            ov_toks = _count_tokens(tokenizer, tail.strip())
                        break
                    else:
                        break
                current_units = overlap_group
                current_tokens = ov_toks

            current_units.append((pg, unit_txt))
            current_tokens += u_toks

        if current_units:
            _emit(current_units)

        buffer_blocks = []
        buffer_has_unverified_eq = False
        buffer_applied_override = False

    for block in doc.blocks:
        if block.section == "References":
            continue

        if block.block_type == "table" and block.table is not None:
            _flush_buffer()
            chunk_counter += 1
            table_chunks = _chunk_table(
                tbl=block.table,
                doc_id=doc.doc_id,
                title=doc.title,
                year=year,
                section=block.section,
                tokenizer=tokenizer,
                hard_max=hard_max,
                verified_cells=verified_cells,
                unverified_tables=unverified_tables,
                start_index=chunk_counter,
            )
            chunks.extend(table_chunks)
            chunk_counter += len(table_chunks) - 1
            continue

        if block.block_type == "heading":
            _flush_buffer()
            buffer_section = block.section
            continue

        if block.section != buffer_section and buffer_blocks:
            _flush_buffer()
        buffer_section = block.section

        # Apply equation manual override ONLY if verified_by_user is True.
        if block.block_type == "equation" and block.equation is not None:
            eq_id = block.equation.equation_id
            if eq_id in verified_eq:
                updated_block = block.model_copy(
                    update={"text": f"Equation ({block.equation.equation_number}): "
                                    f"{verified_eq[eq_id]}"}
                )
                buffer_blocks.append(updated_block)
                buffer_applied_override = True
            else:
                if eq_id in unverified_eq or block.equation.is_garbled:
                    buffer_has_unverified_eq = True
                buffer_blocks.append(block)
            continue

        buffer_blocks.append(block)

    _flush_buffer()
    return _merge_tiny_chunks(chunks, tokenizer=tokenizer, hard_max=hard_max)


def _merge_tiny_chunks(
    chunks: list[Chunk],
    *,
    tokenizer: Any,
    hard_max: int,
    min_tokens: int = TINY_CHUNK_THRESHOLD,
) -> list[Chunk]:
    """Merge tiny text chunks (<80 tokens) with a neighbor in the same section if <= hard_max."""
    if len(chunks) <= 1:
        return chunks

    merged: list[Chunk] = []
    for ch in chunks:
        if (
            merged
            and ch.chunk_type == "text"
            and merged[-1].chunk_type == "text"
            and ch.doc_id == merged[-1].doc_id
            and ch.section == merged[-1].section
            and (ch.token_count < min_tokens or merged[-1].token_count < min_tokens)
        ):
            prev = merged[-1]
            prefix = _make_prefix(prev.title, prev.year, prev.section)
            combined_body = f"{prev.text.rstrip()}\n\n{ch.text.lstrip()}"
            combined_prefixed = prefix + combined_body
            combined_tokens = _count_tokens(tokenizer, combined_prefixed)
            if combined_tokens <= hard_max:
                new_cid = _make_chunk_id(
                    prev.doc_id,
                    prev.section,
                    prev.page,
                    "text",
                    prev.chunk_index,
                    combined_prefixed,
                )
                merged[-1] = prev.model_copy(
                    update={
                        "chunk_id": new_cid,
                        "end_page": max(prev.end_page, ch.end_page),
                        "has_unverified_formula": (
                            prev.has_unverified_formula or ch.has_unverified_formula
                        ),
                        "manual_override_applied": (
                            prev.manual_override_applied or ch.manual_override_applied
                        ),
                        "token_count": combined_tokens,
                        "text": combined_body,
                        "prefixed_text": combined_prefixed,
                    }
                )
                continue
        merged.append(ch)
    return merged
