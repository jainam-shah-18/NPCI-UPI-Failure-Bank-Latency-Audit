"""Statistics-first audit of point-in-time NPCI public disclosures."""
import base64
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st
from inference import bank_tests, bootstrap_median_ci, permutation_median_test
from qa_checks import run_audit
from stats_engine import gate_sensitivity, gated_ranking, outlier_flags, robust_summary, survivorship_gap, weighted_td

CAVEATS = [
    "Point-in-time public disclosures; later revisions are not reflected.",
    "Survivorship bias: the downtime sheet lists only reporting banks. Absence does not mean zero downtime.",
    "IPO mandate TD% does not generalize to P2P or merchant payment failures.",
    "Tests and flags describe this sample. They do not establish cause or future behaviour.",
]
BADGE = {"PASS": "🟢 PASS", "WARN": "🟡 WARN", "FAIL": "🔴 FAIL"}


NAME, TAGLINE = "UPI Pulse", "Reliability, measured. Not guessed."
TEAL = "#14B8A6"
LOGO = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" rx="16" fill="#14B8A6"/>'
        '<path d="M8 36h12l6-18 11 30 7-18h6" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" '
        'stroke-linejoin="round"/><circle cx="53" cy="30" r="5" fill="#FF6B4A"/></svg>')
LOGO_URI = "data:image/svg+xml;base64," + base64.b64encode(LOGO.encode()).decode()
CSS = """<style>
.block-container {padding-top: 3.5rem; max-width: 1200px;}
[data-testid="stSidebar"] {background: #0F1E3D;}
[data-testid="stSidebar"] * {color: #E8EEF9;}
[data-testid="stSidebar"] [role="radiogroup"] label {width: 100%; padding: .55rem .7rem; border-radius: 8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {background: rgba(20,184,166,.28);}
[data-testid="stMetric"] {border-left: 4px solid #14B8A6; padding-left: .8rem;}
.brand {display: flex; gap: .8rem; align-items: center; margin-bottom: 1.2rem;}
.brand img {width: 48px; height: 48px;}
.brand b {font-size: 1.45rem; display: block; line-height: 1.2;}
.brand span {font-size: .8rem; opacity: .8;}
.hero {background: linear-gradient(120deg, #0F1E3D, #12485A); border-radius: 14px; padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2rem;}
.hero p {color: #C9E9E6; margin: .4rem 0 0;}
.foot {border-top: 1px solid rgba(128,128,128,.3); margin-top: 2.5rem; padding-top: .8rem; font-size: .8rem; opacity: .7;}
</style>"""
HEROES = {
    "Overview": ("What the November 2026 data shows", "The headline findings on UPI reliability, in one place."),
    "Bank failure rates": ("Bank failure rates", "Which banks decline IPO mandates more often than chance would explain?"),
    "Downtime": ("Bank downtime", "Who reported outages, and for how long?"),
    "Transaction trends": ("Transaction trends", "How did UPI volume move?"),
    "Data quality": ("Data quality and method", "Can these numbers be trusted?"),
}


@st.cache_data
def load():
    a = run_audit(Path(__file__).parent / "data")
    tests, pooled = bank_tests(a["data"]["ipo"])
    return a, tests, pooled


def build_downtime(df):
    g = df.groupby("bank", as_index=False).agg(
        incidents=("incidents", lambda s: s.sum(min_count=1)),
        hours=("hours", lambda s: s.sum(min_count=1)),
        unparsed=("hours", lambda s: int(s.isna().sum())))
    g["hours_per_incident"] = g["hours"] / g["incidents"]
    return g.join(outlier_flags(g["hours"])).sort_values("hours", ascending=False)


def kpis(items):
    for col, (label, value) in zip(st.columns(len(items)), items):
        col.container(border=True).metric(label, value)


def table(df, name, demo, config=None):
    st.dataframe(df, hide_index=True, column_config=config)
    st.download_button(f"Download {name}.csv", df.to_csv(index=False), f"{'DEMO_' if demo else ''}{name}.csv", key=name)


def level_shift(daily):
    """Median daily volume up to 8 November and after it. The split was chosen after seeing the chart."""
    day = pd.to_datetime(daily["date"], format="%B %d, %Y", errors="coerce").dt.day
    early, late = daily.loc[day <= 8, "volume_mn"].median(), daily.loc[day > 8, "volume_mn"].median()
    return early, late, 100 * (late / early - 1)


def overview(a, tests, pooled, dtm):
    ipo = a["data"]["ipo"]
    flagged = tests[tests["above_pooled"]]
    top3 = dtm["hours"].head(3).sum() / dtm["hours"].sum()
    kpis([("Pooled IPO mandate TD rate", f"{pooled:.3f}%"), ("Banks significantly above it", f"{len(flagged)} of {len(tests)}"),
          ("Reported downtime", f"{dtm['hours'].sum():.2f} h"), ("Share held by top 3 banks", f"{top3:.0%}")])
    gated = gated_ranking(ipo, 1000)
    findings = [
        f"**Failure rates are uneven.** {int(ipo['td_pct'].eq(0).sum())} of {len(ipo)} banks report a TD rate of 0.00%, "
        f"while the highest reports {ipo['td_pct'].max():.2f}%. The pooled rate is {pooled:.3f}%.",
        f"**Statistically above the pooled rate** (exact binomial, Holm-adjusted p < 0.05): {', '.join(flagged['bank']) or 'none'}.",
        f"**Highest TD% with at least 1,000 mandates:** {', '.join(gated.loc[gated['rank_1'], 'bank']) or 'none'}. "
        "This ranking depends on the volume gate.",
        f"**Downtime is concentrated.** Three banks hold {top3:.0%} of reported hours, and {int(dtm['mad_flag'].sum())} "
        "banks are MAD outliers.",
    ]
    early, late, change = level_shift(a["data"]["daily"])
    if pd.notna(change):
        findings.insert(0, f"**Daily volume shifted down after 8 November.** The median went from {early:.0f} Mn "
                        f"(1-8 Nov) to {late:.0f} Mn (9-30 Nov), a change of {change:+.0f}%.")
    st.subheader("Key findings")
    cols = st.columns(2)
    for i, finding in enumerate(findings):
        cols[i % 2].container(border=True).markdown(finding)
    st.info("Next step for an analyst: verify the flagged banks against the source and request incident-level detail. "
            "These results do not assign fault.")
    memo = "\n\n".join(["# NPCI UPI audit: decision memo"] + (["**DEMO DATA, NOT NPCI**"] if a["demo"] else [])
                       + findings + ["## Caveats"] + [f"- {c}" for c in CAVEATS])
    st.download_button("Download decision memo", memo, "decision_memo.md")


def failure_rates(a, tests, pooled, dtm):
    ipo = a["data"]["ipo"]
    s = robust_summary(ipo["td_pct"])
    kpis([("Median bank TD%", f"{s['median']:.3f}"), ("IQR", f"{s['iqr']:.3f}"), ("Volume-weighted TD%", f"{weighted_td(ipo):.3f}")])
    st.subheader("Funnel view: small banks swing more")
    base = alt.Chart(tests).encode(x=alt.X("mandates:Q", scale=alt.Scale(type="log"), title="Mandates (log scale)"))
    points = base.mark_circle(size=80).encode(
        y=alt.Y("td_pct:Q", scale=alt.Scale(type="symlog", constant=0.05), title="TD %",
                axis=alt.Axis(values=[0, 0.05, 0.2, 0.5, 1, 2, 5, 10, 20], format="~g")),
        color=alt.Color("above_pooled:N", title="Significantly above",
                        legend=alt.Legend(labelExpr="datum.label == 'true' ? 'Yes' : 'No'"),
                        scale=alt.Scale(domain=[False, True], range=["#8a8f98", "#ff6b4a"])),
        tooltip=["bank", "mandates", "failures", "td_pct", "low_95", "high_95"])
    bars = base.mark_rule(color="#8a8f98", strokeWidth=2).encode(y="low_95:Q", y2="high_95:Q")
    line = alt.Chart(pd.DataFrame({"y": [pooled]})).mark_rule(strokeDash=[6, 4], color="gray").encode(y="y:Q")
    st.altair_chart((bars + points + line).interactive())
    st.caption("Bars are 95% Wilson intervals; the dashed line is the pooled rate. Failure counts are rebuilt from "
               "percentages rounded to 0.01, and the binomial test assumes independent failures, which outages can break. "
               "Read p-values as indicative.")
    table(tests, "bank_tests", a["demo"], {c: st.column_config.NumberColumn(format="%.1e") for c in ("p_value", "p_holm")})
    st.subheader("Does the ranking survive a different volume gate?")
    table(gate_sensitivity(ipo), "gate_sensitivity", a["demo"])


def downtime(a, tests, pooled, dtm):
    st.warning(CAVEATS[1])
    lo, hi = bootstrap_median_ci(dtm["hours"])
    kpis([("Median hours per bank", f"{dtm['hours'].median():.2f}"), ("95% bootstrap interval", f"{lo:.2f} to {hi:.2f}"),
          ("Incidents", f"{dtm['incidents'].sum():.0f}")])
    st.altair_chart(alt.Chart(dtm).mark_bar(color=TEAL, cornerRadiusEnd=4).encode(
        x=alt.X("hours:Q", title="Downtime hours"), y=alt.Y("bank:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
        tooltip=["bank", "incidents", "hours", "hours_per_incident"]))
    rho = dtm[["incidents", "hours"]].rank().corr().iloc[0, 1]
    st.markdown(f"Spearman rank correlation between incidents and hours: **{rho:.2f}** "
                f"({len(dtm)} banks, too few to generalize).")
    table(dtm, "downtime_triage", a["demo"])
    with st.expander("Banks with unknown downtime"):
        table(survivorship_gap(a["data"]["ipo"]["bank"].dropna(), dtm["bank"]), "survivorship_gap", a["demo"])


def trends(a, tests, pooled, dtm):
    d = a["data"]["daily"].assign(date=lambda x: pd.to_datetime(x["date"], format="%B %d, %Y", errors="coerce")).dropna(subset=["date"])
    m = a["data"]["monthly"].assign(month=lambda x: pd.to_datetime(x["month"], format="%B-%Y", errors="coerce")).dropna(subset=["month"])
    if d.empty or m.empty:
        st.info("Add the daily and monthly workbooks to see trends.")
        return
    weekend = d["date"].dt.dayofweek >= 5
    diff, p = permutation_median_test(d.loc[~weekend, "volume_mn"], d.loc[weekend, "volume_mn"])
    kpis([("Median daily volume (Mn)", f"{d['volume_mn'].median():.1f}"), ("Weekday minus weekend median (Mn)", f"{diff:+.1f}"),
          ("Permutation p-value", f"{p:.3f}")])
    early, late, change = level_shift(a["data"]["daily"])
    st.markdown(f"**The main pattern is a level shift, not a weekend effect.** Median daily volume was {early:.0f} Mn "
                f"on 1-8 November and {late:.0f} Mn afterwards ({change:+.0f}%). Check the festival calendar and source "
                "notes before explaining it; this data does not show the cause.")
    st.altair_chart(alt.Chart(d).mark_line(point=True, color=TEAL).encode(
        x=alt.X("date:T", title=None), y=alt.Y("volume_mn:Q", scale=alt.Scale(zero=False), title="Daily volume (Mn)")))
    st.caption("One month of consecutive days is not an independent sample, so the weekend test is exploratory.")
    st.subheader("Monthly volume, FY 2025-26")
    st.altair_chart(alt.Chart(m).mark_bar(color=TEAL, cornerRadiusEnd=4).encode(
        x=alt.X("yearmonth(month):O", title=None), y=alt.Y("volume_mn:Q", title="Volume (Mn)")))


def quality(a, tests, pooled, dtm):
    kpis([(BADGE[k], int((a["checks"]["status"] == k).sum())) for k in BADGE])
    table(a["checks"], "qa_checks", a["demo"])
    st.subheader("Method")
    st.markdown("Median, IQR and MAD for spread; modified z-score and IQR fences for outliers; Wilson intervals; "
                "exact binomial tests with Holm correction; bootstrap and permutation procedures with fixed seeds.")
    st.markdown("\n".join(f"- {c}" for c in CAVEATS))


PAGES = {"Overview": overview, "Bank failure rates": failure_rates, "Downtime": downtime,
         "Transaction trends": trends, "Data quality": quality}


def main():
    st.set_page_config(page_title=f"{NAME} | {TAGLINE}", page_icon="📈", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.sidebar.markdown(f'<div class="brand"><img src="{LOGO_URI}" alt="{NAME} logo"><div><b>{NAME}</b>'
                        f'<span>{TAGLINE}</span></div></div>', unsafe_allow_html=True)
    page = st.sidebar.radio("Menu", list(PAGES))
    st.sidebar.divider()
    st.sidebar.caption("Data period: November 2026, with FY 2025-26 monthly context.")
    st.sidebar.caption("Independent project. Not affiliated with NPCI.")
    title, question = HEROES[page]
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{question}</p></div>', unsafe_allow_html=True)
    a, tests, pooled = load()
    if a["demo"]:
        st.error("FAIL/MISSING_SNAPSHOT: workbooks are missing or unreadable. Demo values are NOT NPCI data.")
    PAGES[page](a, tests, pooled, build_downtime(a["data"]["downtime"]))
    st.markdown(f'<div class="foot">{NAME}: statistics on NPCI public disclosures. {CAVEATS[0]}</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
