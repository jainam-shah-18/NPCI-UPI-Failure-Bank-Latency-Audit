from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import Workbook
from streamlit.testing.v1 import AppTest
from inference import binom_upper, holm, wilson
from qa_checks import FILES, delta_status, parse_hhmm, run_audit, share_audit, split_total
from stats_engine import gate_sensitivity, gated_ranking, outlier_flags, weighted_td


def test_total_row_is_separated_before_summing():
    rows, total = split_total(pd.DataFrame({"date": ["a", "b", "Total"], "v": [1.0, 2.0, 3.0]}))
    assert rows.v.sum() == total.v.iloc[0] == 3
    assert [delta_status(d) for d in (0, 0.5, 2, np.nan)] == ["PASS", "WARN", "FAIL", "WARN"]


def test_share_sum_drift():
    df = pd.DataFrame({"bank": list("abcd"), "approved_pct": [90, 90, 90, np.nan],
                       "bd_pct": 8, "td_pct": [2, 2.3, 5, 2]})
    assert list(share_audit(df).status) == ["PASS", "WARN", "FAIL", "WARN"]


def test_hhmm_strict():
    assert parse_hhmm("\\t02:30\u00a0") == 2.5
    for bad in (None, "", "2.5", "01:75", "1:2", "abc", np.nan):
        assert np.isnan(parse_hhmm(bad))


def test_workbook_sanitizing_and_total(tmp_path):
    wb = Workbook()
    for row in (["Title"], ["Date", "Volume (Mn)", "Value (Cr)"], ["\\t1 Nov", "1,000", 5],
                ["2\u00a0Nov", 2, 5], ["Total", 1002, 10]):
        wb.active.append(row)
    wb.save(tmp_path / FILES["daily"])
    a = run_audit(tmp_path)
    c = a["checks"].query("dataset == 'daily'").set_index("check").status
    assert a["sanitized"]["daily"] == 2
    assert c["Total volume_mn"] == c["Total value_cr"] == "PASS"
    assert c["baseline volume_mn"] == "FAIL"


def test_missing_files_fail_without_crashing(tmp_path):
    a = run_audit(tmp_path)
    assert a["demo"] and a["checks"].detail.str.contains("MISSING_SNAPSHOT").sum() == 4


def test_gate_excludes_low_volume_and_reports_flip():
    df = pd.DataFrame({"bank": ["small", "mid", "big"], "mandates": [999, 1000, 6000], "td_pct": [50.0, 5.0, 1.0]})
    r = gated_ranking(df, 1000).set_index("bank")
    assert not r.loc["small", "rank_1"] and not r.loc["small", "top_decile"]
    assert r.loc["mid", "rank_1"]
    assert gate_sensitivity(df).set_index("gate").rank_1_flip_vs_1000.tolist() == [True, False, True]
    assert weighted_td(df) == (999 * 50 + 1000 * 5 + 6000) / 7999


def test_zero_spread_is_stable():
    f = outlier_flags(pd.Series([2.0, 2.0, 2.0, 2.0, 9.0]))
    assert not f.mad_flag.any() and not f.iqr_flag.any()
    assert not outlier_flags(pd.Series([np.nan])).mad_flag.any()


def test_every_page_renders():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    for page in at.sidebar.radio[0].options:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_inference():
    assert abs(binom_upper(2, 3, 0.5) - 0.5) < 1e-9 and abs(binom_upper(1, 3, 0.5) - 0.875) < 1e-9
    assert holm([0.01, 0.04, 0.03]).round(2).tolist() == [0.03, 0.06, 0.06]
    lo, hi = wilson(0, 100)
    assert lo == 0 and 0.03 < hi < 0.04


def test_locked_snapshot_baselines():
    a = run_audit(Path(__file__).parents[1] / "data")
    assert not a["demo"] and not (a["checks"].status == "FAIL").any()
    assert a["checks"].query("check.str.startswith('baseline')").status.eq("PASS").sum() == 6
