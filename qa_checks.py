"""Deterministic accounting and hygiene checks. Malformed values stay NaN, never 0."""
import datetime as dt
import re
from pathlib import Path
import numpy as np
import pandas as pd

FILES = {"daily": "daily_stats_nov_2026.xlsx", "ipo": "ipo_mandates_nov_2026.xlsx",
         "downtime": "downtime_nov_2026.xlsx", "monthly": "monthly_stats_fy25_26.xlsx"}
# canonical name -> accepted headers (lower-case letters only). Edit if NPCI wording differs.
SCHEMA = {
    "daily": {"date": ["date", "day"], "volume_mn": ["volumemn", "volumeinmn"], "value_cr": ["valuecr", "valueincr"]},
    "ipo": {"bank": ["remitterbank", "bankname", "remitterbankname"],
            "mandates": ["totalmandates", "mandates", "totalvolume"],
            "approved_pct": ["approved"], "bd_pct": ["bd"], "td_pct": ["td"]},
    "downtime": {"bank": ["nameofthememberbank", "bankname", "bank"], "incidents": ["incidentcount", "incidents", "noofincidents", "numberofincidents"],
                 "duration": ["downtimeinhours", "downtimehhmm", "durationhhmm", "downtime", "duration"]},
    "monthly": {"month": ["month"], "volume_mn": ["volumemn", "volumeinmn"], "value_cr": ["valuecr", "valueincr"]},
}
IGNORED = {"srno", "noofbanksliveonupi"}  # known source columns not audited
LABEL = {"daily": "date", "ipo": "bank", "downtime": "bank", "monthly": "month"}
ADDITIVE = {"daily": ["volume_mn", "value_cr"], "ipo": ["mandates"], "downtime": ["incidents"],
            "monthly": ["volume_mn", "value_cr"]}
BASELINE = {("daily", "volume_mn"): 24715.00, ("daily", "value_cr"): 3112916.56,
            ("ipo", "banks"): 54, ("downtime", "banks"): 10,
            ("downtime", "incidents"): 15, ("downtime", "hours"): 24.25}
TOTAL_RE = re.compile(r"^(grand\s+)?total$", re.I)


def clean_cell(v):
    """Return (cleaned value, was_changed)."""
    if not isinstance(v, str):
        return v, False
    c = " ".join(v.replace("\\t", " ").replace("\u00a0", " ").split())
    return (c or np.nan), c != v


def parse_hhmm(v):
    """Strict HH:MM (or a typed Excel time/duration) to decimal hours, else NaN."""
    if isinstance(v, dt.timedelta):
        return v.total_seconds() / 3600 if v >= dt.timedelta(0) else np.nan
    if isinstance(v, dt.time):
        return v.hour + v.minute / 60 + v.second / 3600
    m = re.fullmatch(r"(\d{1,3}):([0-5]\d)", clean_cell(v)[0]) if isinstance(clean_cell(v)[0], str) else None
    return int(m[1]) + int(m[2]) / 60 if m else np.nan


def to_number(s):
    return pd.to_numeric(s.map(lambda v: v.replace(",", "").rstrip("% ") if isinstance(v, str) else v),
                         errors="coerce")


def _key(h):
    return re.sub(r"[^a-z]", "", str(h).lower())


def read_sheet(path, name):
    """Read the first sheet, locating the header row below any title rows."""
    raw = pd.read_excel(path, header=None, dtype=object, sheet_name=0)
    count = int(raw.map(lambda v: isinstance(v, str) and clean_cell(v)[1]).sum().sum())
    raw = raw.map(lambda v: clean_cell(v)[0])
    aliases = {a: c for c, al in SCHEMA[name].items() for a in al}
    hits = [sum(_key(v) in aliases for v in row) for row in raw.head(15).itertuples(index=False)]
    h = int(np.argmax(hits)) if hits else 0
    body = raw.iloc[h + 1:].dropna(how="all")
    body.columns = [aliases.get(_key(v), str(v)) for v in raw.iloc[h]] if len(raw) else []
    return body.loc[:, ~body.columns.duplicated()].reset_index(drop=True), count


def split_total(df):
    is_total = df.iloc[:, :2].apply(
        lambda r: any(isinstance(v, str) and TOTAL_RE.match(v) for v in r), axis=1
    ) if len(df) else pd.Series(False, index=df.index, dtype=bool)
    return df[~is_total.astype(bool)].copy(), df[is_total.astype(bool)].copy()


def delta_status(delta):
    if pd.isna(delta):
        return "WARN"
    return "PASS" if delta <= 0.01 else "WARN" if delta <= 1 else "FAIL"


def share_audit(df, tol=0.05):
    cols = ["approved_pct", "bd_pct", "td_pct"]
    total = df[cols].sum(axis=1, min_count=3)
    d = (total - 100).abs()
    status = np.where(total.isna(), "WARN", np.where(d <= tol + 1e-9, "PASS", np.where(d <= 0.5, "WARN", "FAIL")))
    return df[["bank"] + cols].assign(share_sum=total, status=status)


def demo_frame(name):
    """Synthetic placeholders so the app renders. NOT NPCI data."""
    banks = [f"DEMO Bank {i:02d}" for i in range(1, 13)]
    if name == "ipo":
        return pd.DataFrame({"bank": banks, "mandates": [300, 800, 1500, 6000] * 3,
                             "approved_pct": 90.0, "bd_pct": 8.0, "td_pct": [2.0] * 12})
    if name == "downtime":
        return pd.DataFrame({"bank": banks[:3], "incidents": 1, "duration": ["01:00", "02:30", "bad"]})
    key = "date" if name == "daily" else "month"
    return pd.DataFrame({key: ["DEMO-1", "DEMO-2", "Total"], "volume_mn": [1, 2, 3], "value_cr": [10, 20, 30]})


def run_audit(data_dir="data"):
    data, checks, diffs, sanitized = {}, [], [], {}
    shares = pd.DataFrame()

    def add(ds, check, status, detail):
        checks.append(dict(dataset=ds, check=check, status=status, detail=detail))

    for name, fname in FILES.items():
        path, demo = Path(data_dir) / fname, False
        try:
            df, sanitized[name] = read_sheet(path, name)
        except Exception as exc:  # missing or unreadable: never crash the app
            df, sanitized[name], demo = demo_frame(name), 0, True
            add(name, "snapshot", "FAIL", f"MISSING_SNAPSHOT: {fname} ({type(exc).__name__}); demo fixture shown")

        missing = [c for c in SCHEMA[name] if c not in df.columns]
        extra = [c for c in df.columns if c not in SCHEMA[name] and _key(c) not in IGNORED]
        diffs += [dict(dataset=name, column=c, issue="missing") for c in missing]
        diffs += [dict(dataset=name, column=c, issue="unexpected") for c in extra]
        add(name, "schema", "FAIL" if missing else "WARN" if extra else "PASS",
            f"missing={missing} unexpected={extra}")
        for c in missing:
            df[c] = np.nan
        rows, total = split_total(df)

        for c in [c for c in SCHEMA[name] if c not in ("bank", "date", "month", "duration")]:
            for part in (rows, total):
                num = to_number(part[c])
                bad = int((part[c].notna() & num.isna()).sum())
                if bad:
                    diffs.append(dict(dataset=name, column=c, issue=f"{bad} non-numeric value(s)"))
                    add(name, f"dtype {c}", "FAIL", f"{bad} non-numeric value(s) kept as NaN")
                part[c] = num
        if name == "ipo":
            pct = ["approved_pct", "bd_pct", "td_pct"]
            if rows[pct].sum(axis=1, min_count=3).median() <= 1.5:  # Excel fraction format
                rows[pct], total[pct] = rows[pct] * 100, total[pct] * 100
            shares = share_audit(rows)
            worst = "FAIL" if "FAIL" in set(shares.status) else "WARN" if "WARN" in set(shares.status) else "PASS"
            add(name, "share sum = 100", worst, f"{int((shares.status != 'PASS').sum())} exception(s)")
        if name == "downtime":
            rows["hours"] = rows["duration"].map(parse_hhmm).astype(float)
            n = int(rows["hours"].isna().sum())
            add(name, "HH:MM parse", "WARN" if n else "PASS", f"{n} malformed/null kept as NaN")
            if rows["incidents"].isna().all() and "incidents" in missing:
                rows["incidents"] = 1  # one row per incident layout

        for c in ADDITIVE[name]:
            if len(total) != 1:
                add(name, f"Total {c}", "WARN", f"expected 1 Total row, found {len(total)}")
                continue
            delta = abs(rows[c].sum(min_count=1) - total[c].iloc[0])
            incomplete = rows[c].isna().any()
            status = delta_status(delta)
            add(name, f"Total {c}", "WARN" if incomplete and status == "PASS" else status,
                f"delta={delta:,.4f}" + ("; blank rows present" if incomplete else ""))

        if not demo:
            actual = {c: rows[c].sum(min_count=1) for c in ADDITIVE[name]}
            if "bank" in rows:
                actual["banks"] = rows["bank"].nunique()
            if "hours" in rows:
                actual["hours"] = rows["hours"].sum(min_count=1)
            for (ds, metric), expected in BASELINE.items():
                if ds == name:
                    got = actual.get(metric, np.nan)
                    ok = pd.notna(got) and abs(got - expected) <= 0.01
                    add(name, f"baseline {metric}", "PASS" if ok else "FAIL", f"got {got}, expected {expected}")
        add(name, "sanitized cells", "PASS", str(sanitized[name]))
        data[name] = rows.reset_index(drop=True)

    return dict(data=data, checks=pd.DataFrame(checks), diffs=pd.DataFrame(diffs, columns=["dataset", "column", "issue"]),
                shares=shares, sanitized=sanitized,
                demo=any("MISSING_SNAPSHOT" in c["detail"] for c in checks))
