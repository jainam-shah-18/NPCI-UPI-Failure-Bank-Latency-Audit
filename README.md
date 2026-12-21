# NPCI UPI Failure & Bank Latency Audit
A read-only, statistics-only audit of point-in-time public disclosures.

**Live app:** https://npci-upi-audit.streamlit.app

## Key findings (November 2026)
- 8 of 54 banks have IPO mandate TD rates significantly above the pooled 0.038% (exact binomial test, Holm-adjusted).
- Median daily volume was 12% lower on 9–30 November than on 1–8 November; the cause isn't established.
- 10 banks reported 24.25 hours of downtime, and the top 3 account for 61%. Banks not listed have unknown downtime.

## Method
Median, IQR, MAD, Wilson intervals, exact binomial tests, bootstrap and permutation procedures.
## Run
    pip install -r requirements.txt
    # the four Nov 2026 / FY25-26 workbooks are in data/
    python scripts/lock_manifest.py
    pytest -q
    streamlit run app.py

Deploy: push to GitHub (with `data/` and `MANIFEST.json`), then in Streamlit Community Cloud choose `app.py`.

## Assumed workbook layout (first sheet)
| File | Columns |
|---|---|
| daily_stats_nov_2026 | Day, Volume (Mn), Value (Cr), one Total row |
| ipo_mandates_nov_2026 | Remitter Bank, Total Mandates, Approved %, BD %, TD % |
| downtime_nov_2026 | Name of the Member Bank, Incident Count, Downtime in hours (HH:MM) |
| monthly_stats_fy25_26 | Month, Volume (Mn), Value (Cr) |

If your headers differ, add them to `SCHEMA` in `qa_checks.py`. A sheet without a Total row gets WARN.

## Rules
- Total delta: PASS <= 0.01, WARN <= 1, else FAIL. Share sum: PASS within 0.05 points, WARN within 0.5, else FAIL.
- Rank 1 is the highest TD%. Default gate is 1,000 mandates; top decile is ceil(10%) of eligible banks.

## Caveats
Survivorship bias applies to downtime. Results do not generalize to P2P or merchant failures.
Bank names are matched exactly (ignoring case, spacing and a trailing Ltd/Limited), so naming variants can overstate the gap.
