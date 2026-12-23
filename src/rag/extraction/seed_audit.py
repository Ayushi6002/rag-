"""Seed document extraction and independent audit runner (Phase 2).

Audit notes are stored strictly separately from extracted paper content;
source values from the PDF are never silently altered or guessed.
"""

from __future__ import annotations

import json
from pathlib import Path

from rag.config import load_settings
from rag.extraction.pdf_extractor import extract_pdf
from rag.extraction.schemas import AuditNote, ExtractedDocument, ExtractedTable


def audit_table_10_vs_equation_7(table_10: ExtractedTable) -> list[AuditNote]:
    """Programmatically check whether Table 10 DI values can follow from Equation (7).

    Equation (7) (p. 15): DI_{j,t} = alpha*E_j + beta*A_{j,t} + gamma*S_{j,t} - delta*C_j
    Weights stated on p. 18: (alpha, beta, gamma, delta) = (0.4, 0.3, 0.2, 0.1)
    Table 10 omits S_{j,2030} and C_j; this check tests feasibility assuming E, A, S, C in [0, 1].
    """
    alpha, beta, gamma, delta = 0.4, 0.3, 0.2, 0.1
    row_checks: list[dict[str, object]] = []
    impossible_count = 0

    for row in table_10.rows:
        if len(row) < 4:
            continue
        occupation = row[0]
        try:
            e_pct = float(row[1])
            a_pct = float(row[2])
            reported_di = float(row[3])
        except ValueError:
            continue

        e_val = e_pct / 100.0
        a_val = a_pct / 100.0
        base_ea = round(alpha * e_val + beta * a_val, 4)
        residual = round(reported_di - base_ea, 4)  # must equal gamma*S - delta*C
        max_possible_residual = gamma  # when S=1.0, C=0.0
        min_possible_residual = -delta  # when S=0.0, C=1.0
        feasible = min_possible_residual <= residual <= max_possible_residual
        if not feasible:
            impossible_count += 1
        row_checks.append(
            {
                "occupation": occupation,
                "E_pct": e_pct,
                "A_2030_pct": a_pct,
                "reported_DI_2030": reported_di,
                "base_0.4E_plus_0.3A": base_ea,
                "implied_0.2S_minus_0.1C": residual,
                "feasible_if_S_C_in_0_1": feasible,
            }
        )

    return [
        AuditNote(
            note_id="audit_table10_eq7_inconsistency",
            category="equation_inconsistency",
            severity="error",
            page=19,
            target_id="table_10",
            summary=(
                "Table 10 DI_{j,2030} values may not follow from Equation (7) with stated weights "
                "(0.4, 0.3, 0.2, 0.1): S_{j,2030} and C_j are omitted from Table 10, and for "
                f"{impossible_count} of {len(row_checks)} occupations the implied residual "
                "(0.2*S - 0.1*C) exceeds +0.20 (impossible if S, C are normalized to [0, 1])."
            ),
            details={
                "equation_ref": "Equation (7) (p. 15)",
                "weights_ref": "Section 5 (p. 18): (0.4, 0.3, 0.2, 0.1)",
                "missing_inputs": ["S_{j,2030} (time savings)", "C_j (complementarity)"],
                "impossible_occupations_under_0_1_norm": impossible_count,
                "per_occupation_checks": row_checks,
            },
        )
    ]


def build_equation_structure_notes(doc: ExtractedDocument) -> list[AuditNote]:
    """Add audit notes for structural equation findings not already caught by control-char scan."""
    existing_ids = {n.note_id for n in doc.audit_notes}
    extra: list[AuditNote] = []

    if "audit_eq_garbled_eq_3" not in existing_ids:
        extra.append(
            AuditNote(
                note_id="audit_eq_garbled_eq_3",
                category="equation_garbled",
                severity="warning",
                page=5,
                target_id="eq_3",
                summary=(
                    "Equation (3) on page 5 has flattened fraction layout and a stray '!' "
                    "character from a LaTeX big delimiter in PyMuPDF text extraction."
                ),
                details={
                    "page": 5,
                    "issue": "fraction layout flattened; delimiter rendered as '!'",
                },
            )
        )

    if "audit_eq_garbled_eq_10" not in existing_ids:
        extra.append(
            AuditNote(
                note_id="audit_eq_garbled_eq_10",
                category="equation_garbled",
                severity="warning",
                page=21,
                target_id="eq_10",
                summary=(
                    "Equation (10) on page 21 dropped the 'DP =' prefix and absolute-value bars "
                    "|...| during block-level extraction (rendered as control chars in raw text)."
                ),
                details={"page": 21, "issue": "missing 'DP =' prefix and abs bars '|...|'"},
            )
        )

    extra.append(
        AuditNote(
            note_id="audit_eq_duplicate_6_8",
            category="equation_inconsistency",
            severity="info",
            page=16,
            target_id="eq_8",
            summary=(
                "Equation (8) on page 16 repeats the same logistic adoption formula already "
                "defined as Equation (6) on page 9."
            ),
            details={"eq_6_page": 9, "eq_8_page": 16},
        )
    )
    return extra


def write_tables_markdown_report(doc: ExtractedDocument, out_path: Path) -> None:
    """Export Tables 1-11 in hand-readable Markdown for manual QA."""
    lines: list[str] = [
        f"# Tables 1–11 Extracted Audit — {doc.title}",
        "",
        f"Source: `{doc.source_filename}` ({doc.page_count} pages)",
        "",
    ]
    for tbl in doc.tables:
        lines.append(f"## {tbl.caption} (p. {tbl.page})")
        lines.append(f"- ID: `{tbl.table_id}` | Method: `{tbl.extraction_method}`")
        lines.append(f"- Shape: {len(tbl.headers)} cols × {len(tbl.rows)} body rows")
        lines.append("")
        if tbl.headers:
            lines.append("| " + " | ".join(tbl.headers) + " |")
            lines.append("| " + " | ".join("---" for _ in tbl.headers) + " |")
        for row in tbl.rows:
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    if doc.audit_notes:
        lines.append("---")
        lines.append("# Separate Audit Notes (Not Paper Claims)")
        lines.append("")
        for note in doc.audit_notes:
            lines.append(
                f"- **[{note.severity.upper()}] {note.note_id}** "
                f"(p. {note.page}, `{note.category}`): {note.summary}"
            )
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_seed_extraction_and_audit() -> tuple[ExtractedDocument, Path, Path]:
    """Run extraction + independent audit on the configured seed PDF."""
    settings = load_settings()
    doc = extract_pdf(settings.paths.seed_pdf)

    table_10 = next((t for t in doc.tables if t.table_number == 10), None)
    if table_10 is not None:
        doc.audit_notes.extend(audit_table_10_vs_equation_7(table_10))
    doc.audit_notes.extend(build_equation_structure_notes(doc))

    settings.paths.extracted_dir.mkdir(parents=True, exist_ok=True)
    json_path = settings.paths.extracted_dir / f"{doc.doc_id}.json"
    md_path = settings.paths.extracted_dir / "tables_1_to_11_audit.md"

    json_path.write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    write_tables_markdown_report(doc, md_path)
    return doc, json_path, md_path


if __name__ == "__main__":
    extracted, out_json, out_md = run_seed_extraction_and_audit()
    print(f"Saved JSON: {out_json}")
    print(f"Saved Audit MD: {out_md}")
    print(
        f"Summary: pages={extracted.page_count} blocks={len(extracted.blocks)} "
        f"tables={len(extracted.tables)} equations={len(extracted.equations)} "
        f"refs={len(extracted.references)} audit_notes={len(extracted.audit_notes)}"
    )
    print("\n--- AUDIT NOTES ---")
    for n in extracted.audit_notes:
        print(f"  [{n.severity}] {n.note_id} (p.{n.page}): {n.summary}")
    print("\n--- TABLES 5, 9, 10 ---")
    for num in (5, 9, 10):
        t = next(tbl for tbl in extracted.tables if tbl.table_number == num)
        print(f"\n=== TABLE {num} JSON ===")
        print(json.dumps(t.model_dump(), indent=2, ensure_ascii=False))
