"""A reviewer-facing audit report. The point is trust: every extracted value is
shown next to the exact source text it came from and its confidence, and every
reconciliation decision shows its reasons. That traceability is what lets a tax
professional sign off on an automated result.
"""
from __future__ import annotations

from .generate import Batch
from .pipeline import Result
from .schema import SCALAR_FIELDS


def audit_report(batch: Batch, res: Result, max_docs: int = 6) -> str:
    n_docs = len(res.invoices)
    status_counts: dict[str, int] = {}
    for m in res.matches.values():
        status_counts[m.status] = status_counts.get(m.status, 0) + 1
    errors = [f for f in res.flags if f.severity == "error"]
    warnings = [f for f in res.flags if f.severity == "warning"]

    lines = ["# Invoice reconciliation — audit report", "",
             f"Processed **{n_docs} documents** against **{len(batch.transactions)} "
             f"bank transactions**.", "",
             f"- Matched: {status_counts.get('matched', 0)} · "
             f"Ambiguous: {status_counts.get('ambiguous', 0)} · "
             f"Unmatched: {status_counts.get('unmatched', 0)}",
             f"- Flags: {len(errors)} errors, {len(warnings)} warnings", ""]

    if res.flags:
        lines += ["## Flags to review", "",
                  "| Invoice | Severity | Issue | Detail |", "|---|---|---|---|"]
        for f in sorted(res.flags, key=lambda x: x.severity):
            lines.append(f"| {f.invoice_number} | {f.severity} | {f.code} | {f.message} |")
        lines.append("")

    lines += ["## Documents (sample)", ""]
    for doc_id in list(res.extractions)[:max_docs]:
        ex, m = res.extractions[doc_id], res.matches[doc_id]
        lines.append(f"### {res.invoices[doc_id].invoice_number or doc_id}")
        lines.append("")
        lines.append("| Field | Value | Read from source | Conf |")
        lines.append("|---|---|---|---|")
        for fld in SCALAR_FIELDS:
            fo = ex.fields.get(fld)
            if fo is None:
                continue
            src = fo.source_text.replace("|", "\\|") if fo.source_text else "—"
            val = "—" if fo.value is None else fo.value
            lines.append(f"| {fld} | {val} | \"{src}\" | {fo.confidence:.1f} |")
        lines.append("")
        lines.append(f"**Reconciliation:** {m.status}"
                     + (f" → {m.txn_id}" if m.txn_id else "")
                     + (f" ({'; '.join(m.reasons)})" if m.reasons else ""))
        lines.append("")
    return "\n".join(lines)
