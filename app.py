"""Read-only audit of point-in-time NPCI public disclosures. Descriptive statistics only."""
from pathlib import Path
import pandas as pd
import streamlit as st
from qa_checks import run_audit
from stats_engine import (GATES, gate_sensitivity, gated_ranking, outlier_flags, robust_summary,
                          survivorship_gap, weighted_td)

CAVEATS = [
    "Point-in-time public disclosures; later revisions are not reflected.",
    "Survivorship bias: the downtime sheet lists only reporting banks. Absence does not mean zero downtime.",
    "IPO mandate TD% does not generalize to P2P or merchant payment failures.",
    "Outlier flags describe position within this sample. They do not establish cause or future behaviour.",
]
BADGE = {"PASS": "🟢 PASS", "WARN": "🟡 WARN", "FAIL": "🔴 FAIL"}


def build_downtime(df):
    g = df.groupby("bank", as_index=False).agg(
        incidents=("incidents", lambda s: s.sum(min_count=1)),
        hours=("hours", lambda s: s.sum(min_count=1)),
        unparsed=("hours", lambda s: int(s.isna().sum())))
    return g.join(outlier_flags(g["hours"])).sort_values("hours", ascending=False)


def build_memo(a, dtm, sens, gap, gate):
    ipo = a["data"]["ipo"]
    r = gated_ranking(ipo, gate)
    s = robust_summary(dtm["hours"])
    counts = a["checks"]["status"].value_counts()
    top = ", ".join(r.loc[r["rank_1"], "bank"]) or "none eligible"
    lines = ["# NPCI UPI Failure & Bank Latency Audit: decision memo"]
    if a["demo"]:
        lines.append("**FAIL/MISSING_SNAPSHOT: includes demo fixtures. Do not use for decisions.**")
    lines += [
        "## Reconciliation", ", ".join(f"{k}: {counts.get(k, 0)}" for k in BADGE),
        "## Downtime (reporting banks only)",
        f"{len(dtm)} banks, {dtm['incidents'].sum():.0f} incidents, {dtm['hours'].sum():.2f} parsed hours, "
        f"{dtm['unparsed'].sum()} unparsed. Median {s['median']:.2f} h, IQR {s['iqr']:.2f} h per bank.",
        "## IPO mandate TD%",
        f"Weighted TD%: all banks {weighted_td(ipo):.3f}, gated (>= {gate:,}) {weighted_td(r[r['eligible']]):.3f}. "
        f"Highest gated TD%: {top}. Rank-1 changes across gates: {'yes' if sens['rank_1_flip_vs_1000'].any() else 'no'}.",
        f"IPO banks absent from the downtime sheet (names matched ignoring case, spacing and Ltd/Limited): {len(gap)}.",
        "## Decision guidance",
        "Resolve every FAIL before citing figures. Treat flagged banks as items to verify with the source, not findings of fault.",
        "## Caveats"] + [f"- {c}" for c in CAVEATS]
    return "\n\n".join(lines)


def main():
    st.set_page_config(page_title="NPCI UPI Audit", layout="wide")
    st.title("NPCI UPI Failure & Bank Latency Audit")
    st.caption(" ".join(CAVEATS[:3]))
    a = run_audit(Path(__file__).parent / "data")
    if a["demo"]:
        st.error("FAIL/MISSING_SNAPSHOT: one or more workbooks are missing or unreadable. Demo values are NOT NPCI data.")
    ipo = a["data"]["ipo"]
    dtm = build_downtime(a["data"]["downtime"])
    gap = survivorship_gap(ipo["bank"].dropna(), dtm["bank"])
    t1, t2, t3, t4 = st.tabs(["QA Reconciliation", "Bank Downtime Triage",
                              "IPO Mandate TD (Raw vs. Gated)", "Decision Memo & Exports"])
    with t1:
        for col, k in zip(st.columns(3), BADGE):
            col.metric(BADGE[k], int((a["checks"]["status"] == k).sum()))
        st.dataframe(a["checks"].assign(status=a["checks"]["status"].map(BADGE)), hide_index=True)
        st.subheader("Share-sum exceptions")
        st.dataframe(a["shares"][a["shares"]["status"] != "PASS"], hide_index=True)
        st.subheader("Sanitized cells")
        st.dataframe(pd.DataFrame(a["sanitized"].items(), columns=["dataset", "cells"]), hide_index=True)
        st.subheader("Schema and dtype differences")
        st.dataframe(a["diffs"], hide_index=True)
    with t2:
        st.warning("SURVIVORSHIP BIAS: only reporting banks appear. " + CAVEATS[1])
        s = robust_summary(dtm["hours"])
        for col, (label, k) in zip(st.columns(3), [("Median hours", "median"), ("IQR hours", "iqr"), ("MAD hours", "mad")]):
            col.metric(label, f"{s[k]:.2f}")
        st.dataframe(dtm, hide_index=True)
        st.caption("Flags: |modified z| > 3.5, or beyond 1.5 × IQR. No flags are raised when spread is zero. "
                   "Banks with unparsed rows have partial totals.")
        with st.expander(f"{len(gap)} IPO-sheet banks with unknown downtime"):
            st.dataframe(gap, hide_index=True)
    with t3:
        gate = st.radio("Minimum mandates", GATES, index=1, horizontal=True)
        ranked = gated_ranking(ipo, gate)
        c1, c2, c3 = st.columns(3)
        c1.metric("Weighted TD% (raw)", f"{weighted_td(ipo):.3f}")
        c2.metric("Weighted TD% (gated)", f"{weighted_td(ranked[ranked['eligible']]):.3f}")
        c3.metric("Eligible / all banks", f"{int(ranked['eligible'].sum())} / {len(ipo)}")
        left, right = st.columns(2)
        left.subheader("Raw")
        left.dataframe(ipo.sort_values("td_pct", ascending=False), hide_index=True)
        right.subheader("Gated")
        right.dataframe(ranked, hide_index=True)
        sens = gate_sensitivity(ipo)
        st.subheader("Gate sensitivity (compared with 1,000)")
        st.dataframe(sens, hide_index=True)
    with t4:
        memo = build_memo(a, dtm, sens, gap, gate)
        st.markdown(memo)
        prefix = "DEMO_" if a["demo"] else ""
        st.download_button("Download memo (.md)", memo, prefix + "decision_memo.md")
        for name, frame in {"qa_checks": a["checks"], "share_audit": a["shares"], "schema_diffs": a["diffs"],
                            "downtime_triage": dtm, "ipo_gated": ranked, "gate_sensitivity": sens,
                            "survivorship_gap": gap}.items():
            st.download_button(f"Download {name}.csv", frame.to_csv(index=False), f"{prefix}{name}.csv", key=name)


if __name__ == "__main__":
    main()
