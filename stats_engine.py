"""Robust, descriptive statistics on point-in-time public disclosures. No models or scores."""
import math
import re
import numpy as np
import pandas as pd

GATES = (500, 1000, 5000)


def robust_summary(s):
    x = pd.to_numeric(s, errors="coerce").dropna()
    if x.empty:
        return dict(n=0, median=np.nan, p25=np.nan, p75=np.nan, iqr=np.nan, mad=np.nan)
    p25, med, p75 = x.quantile([.25, .5, .75])
    return dict(n=len(x), median=med, p25=p25, p75=p75, iqr=p75 - p25, mad=(x - med).abs().median())


def outlier_flags(s, z_cut=3.5):
    """Modified z (0.6745*(x-median)/MAD) and 1.5*IQR fences. Zero spread yields no flags."""
    x = pd.to_numeric(s, errors="coerce")
    r = robust_summary(x)
    out = pd.DataFrame(index=x.index)
    ok = r["mad"] > 0
    out["modified_z"] = 0.6745 * (x - r["median"]) / r["mad"] if ok else np.nan
    out["mad_flag"] = out["modified_z"].abs() > z_cut
    out["iqr_flag"] = ((x < r["p25"] - 1.5 * r["iqr"]) | (x > r["p75"] + 1.5 * r["iqr"])) if r["iqr"] > 0 else False
    return out


def weighted_td(df):
    d = df[["mandates", "td_pct"]].dropna()
    total = d["mandates"].sum()
    return float((d["mandates"] * d["td_pct"]).sum() / total) if total > 0 else np.nan


def gated_ranking(df, gate=1000):
    """Rank 1 is the highest TD%. Banks below the gate get no rank and no alert."""
    out = df.copy()
    out["eligible"] = (out["mandates"] >= gate) & out["td_pct"].notna()
    out["rank"] = out.loc[out["eligible"], "td_pct"].rank(ascending=False, method="min")
    cut = math.ceil(out["eligible"].sum() * 0.10)
    out["rank_1"] = out["rank"].eq(1)
    out["top_decile"] = out["rank"].le(cut)
    return out.sort_values(["rank", "td_pct"], ascending=[True, False])


def gate_sensitivity(df, gates=GATES, base=1000):
    def pick(g):
        r = gated_ranking(df, g)
        return r, set(r.loc[r["rank_1"], "bank"]), set(r.loc[r["top_decile"], "bank"])
    _, b1, bd = pick(base)
    rows = []
    for g in gates:
        r, one, dec = pick(g)
        rows.append({"gate": g, "eligible_banks": int(r["eligible"].sum()),
                     "rank_1": ", ".join(sorted(one)), "weighted_td_pct": weighted_td(r[r["eligible"]]),
                     "rank_1_flip_vs_1000": one != b1,
                     "entered_top_decile": ", ".join(sorted(dec - bd)),
                     "left_top_decile": ", ".join(sorted(bd - dec))})
    return pd.DataFrame(rows)


def survivorship_gap(ipo_banks, downtime_banks):
    """IPO-sheet banks with no downtime row. Absence is NOT evidence of zero downtime."""
    norm = lambda n: re.sub(r"\s+(ltd|limited)\.?$", "", " ".join(str(n).split()).casefold())
    seen = {norm(b) for b in downtime_banks}
    return pd.DataFrame({"bank": sorted(b for b in ipo_banks if norm(b) not in seen),
                         "note": "Not in downtime disclosure; downtime unknown"})
