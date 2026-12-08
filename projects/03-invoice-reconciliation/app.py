"""Streamlit UI for belegcheck - the tax-invoice helper.

Run locally:   pip install streamlit && streamlit run app.py
Deploy free:   push to GitHub, then share.streamlit.io -> point it at this file.

The UI leans on the already-tested core (belegcheck.pipeline / metrics / report);
this file is only presentation, so there's no new logic to trust.
"""
from __future__ import annotations

import os
import sys

# import belegcheck from ./src without needing an install (works on Streamlit Cloud)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st  # noqa: E402

from belegcheck.extract import extract  # noqa: E402
from belegcheck.generate import generate  # noqa: E402
from belegcheck.metrics import evaluate  # noqa: E402
from belegcheck.pipeline import run  # noqa: E402
from belegcheck.schema import SCALAR_FIELDS  # noqa: E402

st.set_page_config(page_title="belegcheck · tax-invoice helper", page_icon="🧾", layout="wide")

HIGHLIGHT_COLORS = {
    "invoice_number": "#cfe8ff", "invoice_date": "#d7f5dd", "vendor_name": "#ffe9c7",
    "currency": "#f0d9ff", "subtotal": "#e8e8e8", "tax_amount": "#ffd9d9",
    "total_amount": "#fff3a8",
}


def highlight(text: str, fields) -> str:
    """Render the invoice text with each extracted field's source span marked."""
    spans = sorted([(f.span[0], f.span[1], name) for name, f in fields.items() if f.span],
                   key=lambda x: x[0])
    out, cursor = [], 0
    for start, end, name in spans:
        if start < cursor:   # skip any overlap
            continue
        out.append(_esc(text[cursor:start]))
        color = HIGHLIGHT_COLORS.get(name, "#eee")
        out.append(f'<mark style="background:{color};padding:1px 2px;border-radius:3px" '
                   f'title="{name}">{_esc(text[start:end])}</mark>')
        cursor = end
    out.append(_esc(text[cursor:]))
    return f'<pre style="white-space:pre-wrap;font-family:ui-monospace,monospace;' \
           f'line-height:1.6;font-size:13px">{"".join(out)}</pre>'


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


st.title("🧾 belegcheck")
st.caption("Extract invoice data **with its source**, match it to bank payments, and flag what "
           "doesn't add up — built so a reviewer can verify every number.")

tab_batch, tab_one = st.tabs(["Reconcile a batch", "Extract one invoice"])

with tab_batch:
    c1, c2 = st.columns(2)
    n = c1.slider("Invoices in the batch", 10, 100, 40, step=10)
    seed = c2.number_input("Random seed", 0, 999, 0)
    batch = generate(n=int(n), seed=int(seed))
    res = run(batch)
    ev = evaluate(batch, res)

    status = {"matched": 0, "ambiguous": 0, "unmatched": 0}
    for m in res.matches.values():
        status[m.status] = status.get(m.status, 0) + 1
    errors = [f for f in res.flags if f.severity == "error"]
    warnings = [f for f in res.flags if f.severity == "warning"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents", len(res.invoices))
    m2.metric("Matched to a payment", status["matched"])
    m3.metric("Unmatched", status["unmatched"])
    m4.metric("Flags", f"{len(errors)} / {len(warnings)}", help="errors / warnings")

    st.subheader("Flags to review")
    if res.flags:
        st.dataframe(
            [{"Invoice": f.invoice_number, "Severity": f.severity, "Issue": f.code,
              "Detail": f.message} for f in sorted(res.flags, key=lambda x: x.severity)],
            use_container_width=True, hide_index=True)
    else:
        st.success("No issues found.")

    st.subheader("Documents")
    for doc_id in list(res.extractions)[:12]:
        ex, mt = res.extractions[doc_id], res.matches[doc_id]
        inv = res.invoices[doc_id]
        badge = {"matched": "✅", "ambiguous": "⚠️", "unmatched": "❌"}[mt.status]
        with st.expander(f"{badge} {inv.invoice_number or doc_id} — {mt.status}"):
            left, right = st.columns([1, 1])
            left.markdown("**Extracted fields** (value · confidence)")
            left.dataframe(
                [{"Field": f, "Value": ex.value(f),
                  "Confidence": f"{ex.fields[f].confidence:.1f}"}
                 for f in SCALAR_FIELDS if f in ex.fields],
                use_container_width=True, hide_index=True)
            right.markdown("**Source document** (highlights = what was read)")
            right.markdown(highlight(ex.text, ex.fields), unsafe_allow_html=True)
            reasons = "; ".join(mt.reasons) if mt.reasons else "—"
            st.caption(f"Reconciliation: **{mt.status}**"
                       + (f" → {mt.txn_id}" if mt.txn_id else "") + f" · {reasons}")

    with st.sidebar:
        st.header("How good is it?")
        st.caption("Graded against the synthetic answer key.")
        st.metric("Reconciliation F1", ev["reconciliation"]["match_f1"])
        st.metric("Problems caught", f'{ev["checks"]["caught"]}/{ev["checks"]["planted"]}')
        st.metric("Field accuracy", ev["extraction"]["field_accuracy"])
        st.info("Extraction is near-perfect here because the data is synthetic. On real "
                "PDFs it drops — the extractor is an interface you swap for an LLM.")

with tab_one:
    st.caption("Paste invoice text — see what's extracted and exactly where it came from.")
    default = generate(n=1, seed=7).texts
    sample = list(default.values())[0]
    text = st.text_area("Invoice text", value=sample, height=240)
    if text.strip():
        ex = extract(text)
        a, b = st.columns([1, 1])
        a.markdown("**Extracted**")
        a.dataframe(
            [{"Field": f, "Value": ex.value(f), "Confidence": f"{ex.fields[f].confidence:.1f}",
              "Source": ex.fields[f].source_text or "—"}
             for f in SCALAR_FIELDS if f in ex.fields],
            use_container_width=True, hide_index=True)
        b.markdown("**Source, highlighted**")
        b.markdown(highlight(text, ex.fields), unsafe_allow_html=True)
