"""The numbers quoted in the README and the two reports, checked against the tables in reports/.

If a table is regenerated and a headline moves, the matching line here fails, so the text cannot drift from the
results without a test noticing.
"""
import json
from pathlib import Path

import pandas as pd
import pytest

R = Path(__file__).resolve().parents[1] / "reports"
P1, P2 = R / "p1", R / "p2"


def _hazard():
    return pd.read_csv(P1 / "eval_monthly_hazard_final.csv").set_index(["cause", "split", "model"])


def test_challenger_edge_shrinks_out_of_time():
    e = _hazard()
    assert e.loc[("sale", "train", "m2"), "auc"] == pytest.approx(0.704, abs=5e-4)
    assert e.loc[("sale", "train", "m1"), "auc"] == pytest.approx(0.650, abs=5e-4)
    assert e.loc[("sale", "oot", "m2"), "auc"] == pytest.approx(0.642, abs=5e-4)
    assert e.loc[("sale", "oot", "m1"), "auc"] == pytest.approx(0.639, abs=5e-4)
    in_sample = e.loc[("sale", "train", "m2"), "auc"] - e.loc[("sale", "train", "m1"), "auc"]
    out_of_time = e.loc[("sale", "oot", "m2"), "auc"] - e.loc[("sale", "oot", "m1"), "auc"]
    assert in_sample > 0.05 and out_of_time < 0.005


def test_new_lien_hazard_is_underpredicted_out_of_time():
    e = _hazard()
    assert e.loc[("new_lien", "oot", "m1"), "pred_over_actual"] == pytest.approx(0.70, abs=0.005)
    assert e.loc[("new_lien", "oot", "m2"), "pred_over_actual"] == pytest.approx(0.74, abs=0.005)
    assert e.loc[("sale", "oot", "m1"), "pred_over_actual"] == pytest.approx(1.04, abs=0.005)


def test_pool_cpr_backtest():
    b = pd.read_csv(P1 / "monthly_cpr_backtest_summary.csv").set_index(["split", "model"])
    assert b.loc[("oot", "m1"), "MAE_monthly_cpr_pp"] == pytest.approx(0.43, abs=0.005)
    assert b.loc[("oot", "m1"), "corr_monthly"] == pytest.approx(0.90, abs=0.005)
    assert b.loc[("oot", "m2"), "MAE_monthly_cpr_pp"] == pytest.approx(0.48, abs=0.005)


def test_time_series_benchmarks():
    t = pd.read_csv(P1 / "ts_benchmark.csv").set_index(["model", "mode"])
    assert t.loc[("hazard: logit + rolling 3-month recalibration", "rolling 1-month-ahead"), "MAE_pp"] == pytest.approx(0.30, abs=0.005)
    assert t.loc[("ARX(1) + PMMS", "rolling 1-month-ahead"), "MAE_pp"] == pytest.approx(0.31, abs=0.005)


def test_replication_and_rate_sensitivity():
    rep = json.loads((P1 / "m1_replication.json").read_text())
    assert rep["sale"]["max_abs_diff_in_se_units_key"] == pytest.approx(0.20, abs=0.005)
    assert rep["new_lien"]["max_abs_diff_in_se_units_key"] == pytest.approx(0.17, abs=0.005)
    lock = json.loads((P1 / "lockin_effects.json").read_text())["lockin_new_lien"]
    assert lock["odds_ratio_per_pp"] == pytest.approx(0.89, abs=0.005)
    assert lock["or_95ci"][0] == pytest.approx(0.86, abs=0.005) and lock["or_95ci"][1] == pytest.approx(0.93, abs=0.005)


def test_published_stress_test():
    s = pd.read_csv(P1 / "stress_summary.csv").set_index(["scenario", "model"])
    assert s.loc[("base (flat at 2025-06)", "m1"), "avg_cpr_count_24m_pct"] == pytest.approx(3.22, abs=0.005)
    assert s.loc[("-200bp", "m1"), "delta_cpr_count_vs_base_pp"] == pytest.approx(1.25, abs=0.005)
    assert s.loc[("+200bp", "m1"), "delta_cpr_count_vs_base_pp"] == pytest.approx(-0.85, abs=0.005)
    assert s.loc[("+200bp", "m2"), "delta_cpr_count_vs_base_pp"] == pytest.approx(-0.18, abs=0.005)
    assert abs(s.loc[("HPI -10% (rates flat)", "m1"), "delta_cpr_count_vs_base_pp"]) < 0.02      # finding F9


def test_twelve_month_forecast():
    c = pd.read_csv(P1 / "cum12_backtest.csv").set_index(["split", "model"])
    assert c.loc[("oot", "m1"), "properties"] == 482037
    assert c.loc[("oot", "m1"), "top_decile_lift"] == pytest.approx(1.45, abs=0.01)
    assert c.loc[("oot", "m2"), "auc_12m"] == pytest.approx(0.581, abs=5e-4)


def test_cash_flow_valuation():
    v = pd.read_csv(P1 / "valuation_risk.csv").set_index(["extension", "model", "prepay"])
    assert v.loc[("last", "m1", "dynamic"), "base_price"] == pytest.approx(85.7, abs=0.05)
    assert v.loc[("last", "m1", "dynamic"), "eff_duration_100"] == pytest.approx(6.80, abs=0.005)
    assert v.loc[("last", "m1", "static"), "eff_duration_100"] == pytest.approx(6.21, abs=0.005)


def test_valuation_challenger_out_of_time_and_out_of_geography():
    a = pd.read_csv(P2 / "accuracy_oot_own_coverage.csv").set_index("estimator")
    assert a.loc["C3 blend (C1+C2)", "MdAPE"] == pytest.approx(0.114, abs=5e-4)
    assert a.loc["Vendor A market value", "MdAPE"] == pytest.approx(0.163, abs=5e-4)
    assert a.loc["Vendor A AVM (champion)", "MdAPE"] == pytest.approx(0.344, abs=5e-4)
    assert a.loc["C3 blend (C1+C2)", "n"] == 591687
    s = pd.read_csv(P2 / "accuracy_spatial_own_coverage.csv").set_index("estimator")
    assert s.loc["C3 blend (C1+C2)", "MdAPE"] == pytest.approx(0.122, abs=5e-4)       # no better out of geography
    assert s.loc["Vendor A market value", "MdAPE"] == pytest.approx(0.120, abs=5e-4)


def test_vendor_diagnostics():
    st = pd.read_csv(P2 / "vendor_staleness_test.csv").set_index("estimator")
    assert st.loc["Vendor A AVM", "slope_on_market_move"] == pytest.approx(-1.02, abs=0.005)
    conf = json.loads((P2 / "vendor_confidence_check.json").read_text())
    assert conf["auc_stated_for_err_gt20"] == pytest.approx(0.50, abs=0.005)
    a = pd.read_csv(P2 / "accuracy_oot_own_coverage.csv").set_index("estimator")
    assert a.loc["Vendor B value", "eq_sale_0.5pct"] == pytest.approx(0.295, abs=5e-4)   # anchored to the sale price


def test_tables_are_small_and_have_no_id_columns():
    """Published tables are aggregates: no identifier or location columns, nothing near record level in size."""
    banned = {"addr_id", "prop_id", "apn", "owner", "name", "address", "lat", "lon", "tract", "fips5"}
    for f in R.rglob("*.csv"):
        df = pd.read_csv(f, nrows=5)
        assert not (banned & {c.lower() for c in df.columns}), f
        assert sum(1 for _ in open(f)) < 2000, f
    for f in R.rglob("*.json"):
        keys = json.dumps(json.loads(f.read_text())).lower()
        assert not any(f'"{b}"' in keys for b in banned), f


def test_more_headlines():
    t = pd.read_csv(P1 / "ts_benchmark.csv").set_index(["model", "mode"])
    assert t.loc[("naive", "static"), "MAE_pp"] == pytest.approx(0.42, abs=0.005)
    c = pd.read_csv(P1 / "cum12_backtest.csv").set_index(["split", "model"])
    assert c.loc[("oot", "m2"), "top_decile_lift"] == pytest.approx(1.50, abs=0.005)
    s = pd.read_csv(P1 / "stress_summary.csv").set_index(["scenario", "model"])
    assert s.loc[("-200bp", "m2"), "delta_cpr_count_vs_base_pp"] == pytest.approx(0.94, abs=0.005)
    ev = json.loads((P2 / "eval_summary.json").read_text())
    lo, mid, hi = ev["bootstrap_oot"]["delta_MdAPE_challenger_minus_mktval"]
    assert (round(lo * 100, 1), round(mid * 100, 1), round(hi * 100, 1)) == (-6.7, -5.4, -4.4)
    assert ev["bootstrap_oot"]["n"] == 454526
    assert ev["bootstrap_oot"]["challenger_MdAPE"][1] == pytest.approx(0.113, abs=5e-4)
    assert ev["bootstrap_oot"]["mktval_MdAPE"][1] == pytest.approx(0.167, abs=5e-4)
    lo, mid, hi = ev["bootstrap_spatial"]["delta_MdAPE_challenger_minus_mktval"]
    assert lo < 0 < hi and round(mid * 100, 1) == 0.1
    assert ev["conformal_oot"]["coverage"] == pytest.approx(0.775, abs=5e-4)
    assert ev["conformal_oot"]["auc_width_for_err_gt20"] == pytest.approx(0.77, abs=0.005)
    ps = pd.read_csv(P2 / "psi_backfill_summary.csv")
    oot = ps[ps.split == "oot"]
    assert len(oot) == 14 and oot.prediction_psi.max() <= 0.012 and oot.max_unexpected_psi.max() <= 0.012
    m = pd.read_csv(P2 / "oot_monthly_MdAPE.csv")
    assert m["C1 LightGBM"].iloc[0] == pytest.approx(0.111, abs=5e-4) and m["C1 LightGBM"].iloc[-1] == pytest.approx(0.129, abs=5e-4)
    d = pd.read_csv(P2 / "disparity_minority_within_tier_oot.csv").set_index("estimator").Q5_minus_Q1_within_tier
    assert d["Vendor A AVM (champion)"] == pytest.approx(-0.091, abs=5e-4) and d["C3 blend (C1+C2)"] == pytest.approx(-0.020, abs=5e-4)
    st = pd.read_csv(P2 / "vendor_staleness_test.csv").set_index("estimator").slope_on_market_move
    others = st.drop("Vendor A AVM")
    assert others.min() == pytest.approx(-1.39, abs=0.005) and others.max() == pytest.approx(-1.35, abs=0.005)
    q = pd.read_csv(P2 / "vendor_accuracy_by_quarter.csv")
    vb = q[q.estimator.str.startswith("Vendor B")].set_index("group")
    assert vb.loc[:"2024Q3", "MdAPE"].max() < 0.003 and vb.loc["2024Q4", "MdAPE"] == pytest.approx(0.064, abs=5e-4)
    a = pd.read_csv(P2 / "accuracy_oot_own_coverage.csv").set_index("estimator")
    assert a.loc["Vendor A AVM (champion)", "median_ratio"] == pytest.approx(0.68, abs=0.005)


REM = P1 / "remediation"


def test_remediation_started_from_the_published_model():
    rep = json.loads((REM / "step0_reproduction.json").read_text())
    assert rep["pass"] and max(rep["sale"], rep["new_lien"]) < 1e-12
    assert rep["oot_cpr_mae_pp"] == pytest.approx(rep["published_oot_cpr_mae_pp"], abs=1e-9)


def test_remediation_plan_was_hashed_and_selection_used_training_months():
    import hashlib
    meta = json.loads((REM / "meta.json").read_text())
    plan = R.parent / "docs" / "prepayment_model_remediation_plan.md"
    assert hashlib.sha256(plan.read_bytes()).hexdigest() == meta["plan_sha256"]
    assert meta["selected_spec"] == "S1"
    sel = pd.read_csv(REM / "step2_selection_validation.csv")
    nl = sel[sel.cause == "new_lien"].set_index("spec").val_logloss
    assert all(nl[s] > nl["S1"] * (1 - 0.001) for s in ["S2", "S3", "S4"])     # no rate term earned its place


def test_remediation_outcomes_as_reported():
    c = json.loads((REM / "closure.json").read_text())
    assert c["F9"]["closed"] is False and c["F2"]["reduced_at_fixed_origin"] is False and c["F2"]["mitigated_by_maintenance"] is False
    assert c["F9"]["hpi_m10_delta_pp"] == pytest.approx(-0.015, abs=5e-4)
    assert c["F9"]["hpi_m20_delta_pp"] == pytest.approx(-0.030, abs=5e-4)
    assert c["F9"]["hpi_p10_delta_pp"] == pytest.approx(0.015, abs=5e-4)
    assert abs(c["F9"]["s1_minus_s0_oot_auc_sale"]) < 0.001 and abs(c["F9"]["s1_minus_s0_oot_auc_new_lien"]) < 0.001
    assert c["F2"]["m1r_walkforward_oot_new_lien_pred_over_actual"] == pytest.approx(0.71, abs=0.005)
    b = pd.read_csv(REM / "step3_4_cpr_backtest.csv").set_index(["model", "split"])
    assert b.loc[("S1 walk-forward", "oot"), "MAE_monthly_cpr_pp"] == pytest.approx(0.43, abs=0.005)
    assert b.loc[("S3 fixed", "oot"), "new_lien_pred_over_actual"] == pytest.approx(0.83, abs=0.005)
    pool = json.loads((REM / "diag_stress_pool_ltv.json").read_text())
    assert pool["median_ltv"] == pytest.approx(0.30, abs=0.005) and pool["share_ltv_lt_0.5"] == pytest.approx(0.91, abs=0.005)


def test_valuation_bottom_decile_and_findings_log():
    d = pd.read_csv(P2 / "accuracy_by_price_tier_oot.csv")
    b = d[(d.group == 1)].set_index("estimator")
    blend = [i for i in b.index if i.startswith("C3")][0]
    mv = [i for i in b.index if "market value" in i][0]
    assert b.loc[blend, "median_ratio"] == pytest.approx(1.41, abs=0.005) and b.loc[blend, "MdAPE"] == pytest.approx(0.413, abs=5e-4)
    assert b.loc[mv, "MdAPE"] == pytest.approx(0.306, abs=5e-4)
    doc = (R.parent / "docs" / "avm_champion_challenger_validation.md").read_text()
    log = doc[doc.index("## 8. Findings log"):]
    assert [f"V{i}" for i in range(1, 11)] == __import__("re").findall(r"^\| (V\d+) \|", log, flags=__import__("re").M)


def test_review_checks_prepayment():
    i = pd.read_csv(P1 / "r4_inference_twoway.csv").set_index(["cause", "term"])
    g = i.loc[("new_lien", "gap_pos")]
    assert g.odds_ratio == pytest.approx(0.89, abs=0.005)
    for lo, hi in [("or_ci95_lo_county", "or_ci95_hi_county"), ("or_ci95_lo_twoway", "or_ci95_hi_twoway"),
                   ("or_ci95_lo_month_jackknife_t", "or_ci95_hi_month_jackknife_t")]:
        assert round(g[lo], 2) == 0.86 and round(g[hi], 2) == 0.93
    assert i.loc[("sale", "pmms"), "ratio_jackknife_to_county"] == pytest.approx(1.78, abs=0.005)
    assert i.loc[("new_lien", "pmms"), "ratio_jackknife_to_county"] == pytest.approx(2.07, abs=0.005)
    assert i.loc[("new_lien", "pmms"), "p_month_jackknife_t"] < 0.001 and i.loc[("new_lien", "pmms_chg3"), "p_month_jackknife_t"] > 0.05
    w = json.loads((P1 / "r4_f2_summary.json").read_text())["windows"]
    assert w["train_states | 2024-01..2024-06"]["new_lien_pred_over_actual_refit_to_2023_12"] == pytest.approx(0.80, abs=0.005)
    pre = w["train_states | 2024-07..2024-08 (OOT, before the Sep-2024 dip)"]
    post = w["train_states | 2024-09..2025-06 (OOT, from the dip)"]
    assert pre["new_lien_pred_over_actual_published"] == pytest.approx(0.815, abs=5e-4)
    assert post["new_lien_pred_over_actual_published"] == pytest.approx(0.68, abs=0.005)
    assert w["train_states | 2024-01..2024-06"]["universe_new_liens_per_sale"] == pytest.approx(0.57, abs=0.005)
    assert post["universe_new_liens_per_sale"] == pytest.approx(0.86, abs=0.005)
    shares = [v["universe_sales_share_lien_dated_from_sale_month_minus1"] for k, v in w.items()
              if k.startswith("train_states | 2024")]
    assert min(shares) >= 0.715 and max(shares) <= 0.735


def test_review_checks_valuation():
    b = json.loads((P2 / "r4_bootstrap_b1000.json").read_text())
    assert b["B"] == 1000
    a = pd.read_csv(P2 / "r4_accuracy_spatial_oot.csv")
    def md(win, est):
        r = a[a.window.str.startswith(win) & a.estimator.str.contains(est, regex=False)]
        return 100 * r.MdAPE.iloc[0]
    assert md("2024-07", "C3") == pytest.approx(12.8, abs=0.05) and md("2024-07", "market value") == pytest.approx(18.5, abs=0.05)
    assert md("2022-05", "C3") == pytest.approx(11.9, abs=0.05) and md("2022-05", "market value") == pytest.approx(9.3, abs=0.05)
    m = pd.read_csv(P2 / "r4_monitoring_backtest.csv")
    oot = m[m.window == "out of time"]
    assert oot[oot.C1_trigger_single_month.astype(str) == "True"].month.min() == "2025-05"
    assert oot[oot.C1_trigger_two_consecutive.astype(str) == "True"].month.min() == "2025-06"
    assert max(oot.prediction_psi_c1.max(), oot.max_psi_inputs_not_expected_to_shift.max()) <= 0.012
    d = pd.read_csv(P2 / "r4_disparity_exante_tier.csv")
    full = d[d["sample"] == "all OOT sales"].set_index(["tier_basis", "estimator"]).Q5_minus_Q1_within_tier
    avm = [e for t_, e in full.index if t_ == "realised_price" and "AVM" in e][0]
    blend = [e for t_, e in full.index if t_ == "realised_price" and e.startswith("C3")][0]
    assert 100 * full[("realised_price", avm)] == pytest.approx(-9.1, abs=0.05)
    ex = d[d.tier_basis != "realised_price"].set_index(["tier_basis", "estimator"])
    assert 100 * ex.loc[("prior_sale_indexed", avm), "Q5_minus_Q1_within_tier"] == pytest.approx(-1.0, abs=0.05)
    assert 100 * ex.loc[("assessor_mv_2021", avm), "Q5_minus_Q1_within_tier"] == pytest.approx(-2.4, abs=0.05)
    assert ex.loc[("prior_sale_indexed", avm), "boot_ci95_hi"] > 0 and ex.loc[("assessor_mv_2021", avm), "boot_ci95_hi"] > 0
    assert 100 * ex.loc[("prior_sale_indexed", blend), "Q5_minus_Q1_within_tier"] == pytest.approx(2.6, abs=0.05)
    t = pd.read_csv(P2 / "r4_accuracy_by_exante_tier.csv")
    c3 = t[(t.decile == 1) & t.estimator.str.startswith("C3")].set_index(["tier_basis", "sample"])
    assert c3.loc[("prior_sale_indexed", "sales with a prior recorded sale"), "MdAPE"] == pytest.approx(0.166, abs=5e-4)
    assert c3.loc[("prior_sale_indexed", "sales with a prior recorded sale"), "median_ratio"] == pytest.approx(0.97, abs=0.005)
    assert c3.loc[("realised_price", "all OOT sales"), "MdAPE"] == pytest.approx(0.413, abs=5e-4)



CITED = [("Shumway", 2001), ("Campbell", 2008), ("Das", 2007), ("Duffie", 2009), ("Demyanyk", 2011), ("Rajan", 2015),
         ("Fuster", 2022), ("Schwartz", 1989), ("Stanton", 1995), ("Deng", 2000), ("Andersen", 2020), ("Berger", 2021),
         ("Avenancio-León", 2022), ("Lucas", 1976), ("Harvey", 2017), ("King", 2001), ("Fonseca", 2024), ("Bailey", 1963),
         ("Romano", 2019), ("Cameron", 2011), ("MacKinnon", 2025),
         # added with the loan-book study: forecasting, stress tests and allowances, loans and regions to the aggregate
         ("Glennon", 2005), ("Hand", 2006), ("Clements", 1996), ("Castle", 2015), ("Meese", 1983), ("Atkeson", 2001),
         ("Welch", 2008), ("Makridakis", 2020), ("Bates", 1969), ("Stock", 2004), ("Smith", 2009), ("Hyndman", 2002),
         ("Wickramasuriya", 2019), ("Diebold", 1995), ("Harvey", 1997), ("Williams", 1971), ("Chatfield", 1993),
         ("Croushore", 2001), ("Guerrieri", 2012), ("Covas", 2014), ("Hirtle", 2016), ("Kapinos", 2016), ("Chae", 2018),
         ("Moulton", 1990), ("Nakamura", 2018), ("Chodorow-Reich", 2020), ("Bachas", 2021)]


def test_every_cited_work_is_in_the_reference_list():
    import re
    root = R.parent
    refs = (root / "docs" / "references.md").read_text()
    text = "\n".join(f.read_text() for f in [root / "README.md"] + sorted((root / "docs").glob("*.md")) if f.name != "references.md")
    for surname, year in CITED:
        assert re.search(r"^- " + re.escape(surname) + r"[^\n]*\. " + str(year) + r"\. ", refs, flags=re.M), (surname, year, "missing from references")
        assert re.search(re.escape(surname) + r"[^()]{0,80}\(?" + str(year), text), (surname, year, "not cited")
    entries = re.findall(r"^- (\S.*)$", refs, flags=re.M)
    assert len(entries) == len(CITED) + 6  # plus IAAO, SR 11-7, SR 26-2, the FASB update, the ACL policy statement, the Fed scenarios
    assert "SR 26-2" in refs and "supersede" in refs.lower()


def test_guide_to_use_quotes_the_tested_numbers():
    """docs/user_guide.md repeats numbers that other tests tie to the tables; they must match the README."""
    root = R.parent
    guide = (root / "docs" / "user_guide.md").read_text(); readme = (root / "README.md").read_text()
    for s in ("$139.1bn", "$1.92bn", "25 of 29", "8 of 16", "$1.1bn", "$4.6bn", "5.22", "7.62", "11.4%", "16.3%", "81_p4x_score.py"):
        assert s in guide and s in readme, s
    assert "3.5% to 4.5%" in guide and "3.5% to 4.5%" in readme
    assert (root / "scripts" / "81_p4x_score.py").exists()


def test_what_a_count_over_eight_windows_can_show():
    """README section 8: how often a six-in-eight rule passes a forecast that is inside its band half or three quarters of the time."""
    from scipy.stats import binom
    passed = lambda prob: 1 - binom.cdf(5, 8, prob)
    assert round(100 * passed(0.5)) == 14 and round(100 * (1 - passed(0.75))) == 32
    readme = (R.parent / "README.md").read_text()
    assert "passed 14% of" in readme and "failed 32% of" in readme
    assert round(0.8 * 16) == 13 and "8 of 16" in readme        # an 80% range should hold about 13 of 16 outcomes



def test_champions_keep_ranking_out_of_time():
    """README lead: champion AUC falls by 0.01-0.07 out of time; flexible challengers lose more."""
    p = _hazard().auc
    drops = [p[(c, "train", "m1")] - p[(c, "oot", "m1")] for c in ("sale", "new_lien")]
    e = pd.read_csv(R / "p3" / "eval_hazard.csv").query("cause == 'co'").set_index(["split", "model"]).auc
    drops.append(e[("in sample 2006-19", "M1 logit")] - e[("out of time 2020-26", "M1 logit")])
    assert round(min(drops), 2) == 0.01 and round(max(drops), 2) == 0.07
    lgb = [p[(c, "train", "m2")] - p[(c, "oot", "m2")] for c in ("sale", "new_lien")]
    lgb.append(e[("in sample 2006-19", "M2 LightGBM")] - e[("out of time 2020-26", "M2 LightGBM")])
    assert max(lgb) > max(drops)


def test_metric_reconciliation_and_disclosure_screen():
    """P05 recomputed metrics; V10 disclosure screen; the refinance-incentive and PSI statements in the text."""
    rec = pd.read_csv(P1 / "r5_eval_reconciliation.csv")
    assert set(rec.metric) == {"brier_x1e4", "logloss"} and set(rec.split) == {"spatial", "spatial_oot"} and set(rec.model) == {"m1"}
    g = pd.read_csv(P1 / "empirical_hazard_by_gap.csv")
    in_money = g[g.gap.isin(["(-6.0, -5.0]", "(-5.0, -4.0]", "(-4.0, -3.0]", "(-3.0, -2.0]", "(-2.0, -1.0]"])]
    assert in_money.rows.sum() == 1_146_780 and in_money.rows.sum() / g.rows.sum() > 0.08
    near = g[g.gap.isin(["(-1.0, 0.0]", "(0.0, 1.0]"])]
    rate = lambda d: (d.rows * d.new_lien).sum() / d.rows.sum()
    assert round(100 * rate(in_money), 3) == 0.138 and round(100 * rate(near), 3) == 0.132   # only about 5% faster
    b = pd.read_csv(P2 / "r5_disclosure_denominator_bridge.csv").set_index("state")
    assert b.passes_as_coded.all()                                      # the screen as coded did not bind
    fail = sorted(b.index[~b.passes_intended_screen])
    assert fail == ["AK", "ID", "IN", "KS", "ME", "MO", "MS", "MT", "NM", "TX", "UT", "WY"]
    assert b.loc["TX", "share_of_all_resales"] == pytest.approx(0.638, abs=5e-4)
    a = pd.read_csv(P2 / "r5_accuracy_by_screen_version.csv")
    def md(split, version, est):
        r = a[(a.split == split) & a.version.str.startswith(version) & a.estimator.str.contains(est, regex=False)]
        return round(100 * r.MdAPE.iloc[0], 1)
    assert (md("oot", "as published", "C3"), md("oot", "as published", "market value")) == (11.4, 16.3)
    assert (md("oot", "excluding the states that fail", "C3"), md("oot", "excluding the states that fail", "market value")) == (10.7, 16.4)
    assert md("spatial", "excluding the states that fail", "C3") == md("spatial", "as published", "C3") == 12.2
    n = pd.read_csv(P2 / "r5_avm_data_counts.csv").value.tolist()
    assert n == [2_418_184, 1_971_173, 10_335_897, 1_286_709, 748_303]      # the second: sales in the 38 jurisdictions that pass the screen
    sp = pd.read_csv(P2 / "r4_accuracy_spatial_oot.csv")
    assert round(100 * sp[sp.window.str.startswith("2024-07")].c3_minus_mktval_MdAPE_common.iloc[0], 1) == -6.1
    t = pd.read_csv(P2 / "r4_accuracy_by_exante_tier.csv")
    c3 = t[(t.decile == 1) & t.estimator.str.startswith("C3")].set_index(["tier_basis", "sample"]).MdAPE
    assert round(100 * c3[("realised_price", "sales with a prior recorded sale")], 1) == 26.2   # same homes as the 16.6%


def test_index_known_at_the_cutoff_and_survival_weighted_cpr():
    """Checks: the as-of house-price index refit (report §5.7) and survival-weighted stress CPR (§6)."""
    e = pd.read_csv(P1 / "r5_asof_index_eval.csv")
    e["v"] = e["index"].str.startswith("as-of").map({True: "asof", False: "pub"})
    w = e.pivot_table(index=["cause", "split", "model"], columns="v", values=["auc", "pred_over_actual"])
    m1 = w.xs("m1", level="model")
    assert (m1[("auc", "asof")] - m1[("auc", "pub")]).abs().max() <= 0.001
    assert (m1[("pred_over_actual", "asof")] - m1[("pred_over_actual", "pub")]).abs().max() <= 0.003
    assert round(w.loc[("new_lien", "train", "m2"), ("auc", "pub")], 3) == 0.704 and round(w.loc[("new_lien", "train", "m2"), ("auc", "asof")], 3) == 0.687
    s = json.loads((P1 / "r5_asof_index_summary.json").read_text())
    assert round(s["gap_pos_odds_ratio"]["new_lien"]["as_of"], 2) == 0.89
    assert round(s["pool_cpr_backtest"]["as_of"]["oot | m1"]["MAE_monthly_cpr_pp"], 2) == 0.43
    c = pd.DataFrame(s["m1_key_coefficients"])
    eq = c[c.term.isin(["log_appr", "est_ltv"])]
    assert ((eq.coef - eq.coef_published).abs() / eq.se_published).max() < 0.1
    st = pd.read_csv(P1 / "stress_summary.csv")
    assert (st.avg_cpr_count_24m_pct - st.avg_cpr_count_survival_weighted_24m_pct).abs().max() <= 0.02
    assert (st.delta_cpr_count_vs_base_pp - st.delta_cpr_survival_weighted_vs_base_pp).abs().max() <= 0.01
    r = st.set_index(["scenario", "model"])
    assert round(r.loc[("-200bp", "m1"), "delta_cpr_survival_weighted_vs_base_pp"], 2) == 1.24


def test_prepayment_and_valuation_sensitivities():
    """Ranking by month, the third exit, recalibration by cause, exact-rank conformal, the unseen-state embedding."""
    m = pd.read_csv(P1 / "r6_auc_by_month.csv").set_index(["split", "cause"])
    assert m.loc[("train", "sale"), "months_lightgbm_ranks_better"] == 26 and m.loc[("oot", "sale"), "months_lightgbm_ranks_better"] == 9
    assert m.loc[("spatial_oot", "sale"), "months_lightgbm_ranks_better"] == 4
    assert round(m.loc[("oot", "sale"), "mean_auc_difference_lgb_minus_logit"], 3) == 0.003
    c = pd.read_csv(P1 / "r6_cum12_third_exit.csv")
    c = c[(c.split == "oot") & (c.model == "m1")].set_index("version")
    cens = c.loc["other transfers removed (censored)"]; pub = c.loc["published (other transfers count as no event)"]
    assert cens.other_transfers_removed == 448 and round(pub.actual_rate_pct, 2) == 3.90 and round(cens.actual_rate_pct, 2) == 3.91
    assert round(pub.auc_12m, 3) == round(cens.auc_12m, 3)
    r = pd.read_csv(P1 / "r6_recalibration_by_cause.csv").set_index(["split", "model", "forecast"]).MAE_monthly_cpr_pp
    q = pd.read_csv(P1 / "r6_recalibration_by_cause.csv").set_index(["split", "model", "forecast"])
    pool, own = q.loc[("oot", "m1", "pool recalibration (t-2..t-4)")], q.loc[("oot", "m1", "recalibration by cause (t-2..t-4)")]
    assert (round(pool.pred_over_actual_sale, 2), round(pool.pred_over_actual_new_lien, 2)) == (1.16, 0.78)   # README use limits
    assert (round(own.pred_over_actual_sale, 2), round(own.pred_over_actual_new_lien, 2)) == (1.04, 0.92)
    assert round(r[("oot", "m1", "recalibration by cause (t-2..t-4)")], 2) == 0.27 and round(r[("oot", "m1", "pool recalibration (t-2..t-4)")], 2) == 0.29
    assert round(r[("spatial_oot", "m1", "recalibration by cause (t-2..t-4)")], 2) == 0.33 and round(r[("spatial_oot", "m1", "pool recalibration (t-2..t-4)")], 2) == 0.32
    q = pd.read_csv(P2 / "r6_conformal_exact_rank.csv")
    assert (q.qhat_shift.abs() < 1e-4).all()          # negligible at n = 166,722
    q = q.set_index(["window", "version"]).coverage
    assert round(q[("hold-out states, out-of-time months", "exact rank ceil((n+1) x 0.8)")], 3) == 0.761
    e = pd.read_csv(P2 / "r6_unseen_state_embedding.csv")
    allm = e[e.window == "all months"].set_index("embedding").c3_blend_mdape
    assert round(100 * allm["as trained"], 1) == 12.2
    others = 100 * allm.drop("as trained")
    assert round(others.min(), 1) == 12.3 and round(others.max(), 1) == 12.7
    late = 100 * e[e.window == "out-of-time months"].set_index("embedding").c3_blend_mdape
    assert round(late["as trained"], 1) == 12.8 and round(late.drop("as trained").min(), 1) == 12.9 and round(late.drop("as trained").max(), 1) == 13.5


def test_valuation_rerun_on_states_that_pass_the_screen():
    """V10: the pipeline re-run without the 12 states that fail the price-disclosure screen (report §9)."""
    a = pd.read_csv(P2 / "r6_screened_accuracy_oot_own_coverage.csv").set_index("estimator")
    blend = [i for i in a.index if i.startswith("C3")][0]; mv = [i for i in a.index if "market value" in i][0]
    assert a.loc[blend, "n"] == 460_745 and round(100 * a.loc[blend, "MdAPE"], 1) == 10.7 and round(100 * a.loc[mv, "MdAPE"], 1) == 16.4
    s = pd.read_csv(P2 / "r6_screened_accuracy_spatial_own_coverage.csv").set_index("estimator")
    assert round(100 * s.loc[blend, "MdAPE"], 1) == 11.9 and round(100 * s.loc[mv, "MdAPE"], 1) == 12.0
    b = json.loads((P2 / "r6_screened_bootstrap_b1000.json").read_text())["bootstrap_B1000"]["delta_MdAPE_challenger_minus_mktval"]
    assert [round(100 * x, 1) for x in (b[0], b[2])] == [-7.9, -5.0] and round(100 * b[1], 1) == -6.5
    m = pd.read_csv(P2 / "r6_screened_r4_monitoring_backtest.csv"); oot = m[m.window == "out of time"]
    assert oot[oot.C1_trigger_single_month.astype(str) == "True"].month.min() == "2025-04"
    assert oot[oot.C1_trigger_two_consecutive.astype(str) == "True"].month.min() == "2025-05"
    assert round(max(m.prediction_psi_c1.max(), m.max_psi_inputs_not_expected_to_shift.max()), 3) == 0.013



def test_checks_added_2026_12_03_prepayment():
    """Report §5.4 (rank of the twelve-month stability design) and §5.7 (LightGBM at a fixed number of trees)."""
    r = pd.read_csv(P1 / "r7_stability_window_rank.csv").set_index(["window", "design", "cause"])
    late, pub, full = "stability: 2023-07..2024-06 only", "as published", "without pmms and pmms_chg3 (full rank)"
    assert (r.loc[("all training months 2022-05..2024-06", pub, "both"), "columns"], r.loc[("all training months 2022-05..2024-06", pub, "both"), "rank"]) == (80, 80)
    assert (r.loc[("stability: 2022-05..2023-06 only", pub, "sale"), "months"], r.loc[("stability: 2022-05..2023-06 only", pub, "sale"), "rank"]) == (14, 80)
    assert (r.loc[(late, pub, "sale"), "months"], r.loc[(late, pub, "sale"), "columns"], r.loc[(late, pub, "sale"), "rank"]) == (12, 80, 78)
    assert (r.loc[(late, full, "sale"), "columns"], r.loc[(late, full, "sale"), "rank"]) == (78, 78)
    for c in ("sale", "new_lien"):                                        # the gap coefficient is identified either way
        assert abs(r.loc[(late, pub, c), "gap_pos"] - r.loc[(late, full, c), "gap_pos"]) < 1e-12
        assert r.loc[(late, pub, c), "gap_pos"] == pytest.approx(r.loc[(late, pub, c), "published_gap_pos"], abs=1e-12)
    assert round(r.loc[(late, pub, "sale"), "se"], 2) == 0.30 and round(r.loc[(late, full, "sale"), "se"], 3) == 0.024
    assert round(r.loc[(late, full, "new_lien"), "se"], 3) == 0.035 and round(r.loc[(late, full, "sale"), "odds_ratio"], 3) == 1.013
    assert round(r.loc[("stability: 2022-05..2023-06 only", pub, "sale"), "se"], 3) == 0.022
    s = pd.read_csv(P1 / "sensitivity_lockin.csv").set_index(["spec", "cause"])
    assert s.loc[(late, "sale"), "se"] == pytest.approx(r.loc[(late, pub, "sale"), "se"], abs=1e-12)

    f = pd.read_csv(P1 / "r7_asof_index_fixed_trees.csv")
    f["ix"] = f["index"].str.startswith("as-of").map({True: "asof", False: "pub"})
    a = f.set_index(["cause", "ix", "trees", "split"])
    assert sorted(f[f.cause == "new_lien"].trees.unique()) == [68, 96] and sorted(f[f.cause == "sale"].trees.unique()) == [125, 131]
    auc = lambda ix, n: round(a.loc[("new_lien", ix, n, "train"), "auc"], 3)
    assert (auc("pub", 96), auc("pub", 68), auc("asof", 96), auc("asof", 68)) == (0.704, 0.687, 0.703, 0.686)
    assert abs(a.loc[("new_lien", "pub", 96, "train"), "auc"] - a.loc[("new_lien", "asof", 96, "train"), "auc"]) < 0.0015   # the index
    assert a.loc[("new_lien", "pub", 96, "train"), "auc"] - a.loc[("new_lien", "pub", 68, "train"), "auc"] > 0.015          # the trees
    pa = lambda ix, n: round(a.loc[("sale", ix, n, "spatial_oot"), "pred_over_actual"], 2)
    assert {pa("pub", 125), pa("pub", 131)} == {0.90} and {pa("asof", 125), pa("asof", 131)} <= {1.05, 1.06}
    rep_ = f.dropna(subset=["auc_in_r5_table"]); gap = (rep_.auc - rep_.auc_in_r5_table).abs()
    assert gap[rep_.ix == "pub"].max() < 5e-4 and gap[rep_.ix == "asof"].max() < 0.004
    doc = (R.parent / "docs" / "prepayment_model_development_and_validation.md").read_text()
    for x in ("1.013 (s.e. 0.024)", "68 new-lien trees against 96", "rank 78 of 80 columns", "at least 1 pp above the market rate"):
        assert x in doc, x
    for c in ("sale", "new_lien"):                                        # z and p of the intercept are left blank after the prior correction
        k = pd.read_csv(P1 / f"m1_coefficients_{c}.csv", index_col=0)
        assert k.loc["const", ["z", "p"]].isna().all() and k.drop("const")[["z", "p"]].notna().all().all()


def test_checks_added_2026_12_03_valuation():
    """Report §4 (full-sample point estimates, prior-sale segment), §7 (hold-out states) and §9 (two counts)."""
    b = json.loads((P2 / "r4_bootstrap_b1000.json").read_text())["point_estimate_full_sample"]
    assert (round(100 * b["challenger_MdAPE"], 1), round(100 * b["mktval_MdAPE"], 1), round(100 * b["avm_MdAPE"], 1)) == (11.3, 16.8, 34.4)
    assert round(100 * b["delta_MdAPE_challenger_minus_mktval"], 1) == -5.5
    ev = json.loads((P2 / "eval_summary.json").read_text())["bootstrap_oot"]
    assert (round(100 * ev["mktval_MdAPE"][1], 1), round(100 * ev["delta_MdAPE_challenger_minus_mktval"][1], 1)) == (16.7, -5.4)
    sp = pd.read_csv(P2 / "r4_accuracy_spatial_oot.csv"); sp = sp[sp.window.str.startswith("all months")].iloc[0]
    assert (round(100 * sp.c3_minus_mktval_MdAPE_common, 1), round(100 * sp.c3_minus_mktval_boot_ci95_lo, 1), round(100 * sp.c3_minus_mktval_boot_ci95_hi, 1)) == (-0.1, -2.6, 1.9)
    g = pd.read_csv(P2 / "accuracy_oot_by_prior_sale.csv").set_index(["group", "estimator"])
    c3 = "C3 blend (C1+C2)"
    assert (round(100 * g.loc[("has prior sale", c3), "MdAPE"], 1), round(100 * g.loc[("no prior sale", c3), "MdAPE"], 1)) == (9.8, 13.9)
    assert g.loc[("has prior sale", c3), "n"] == 324_089 and g.loc[("no prior sale", c3), "n"] == 267_598
    assert g.loc[("has prior sale", "B0 index AVM (prior sale x HPI)"), "coverage"] == 1.0   # the segment is the feature's own condition
    t = pd.read_csv(P2 / "r4_accuracy_by_exante_tier.csv")
    assert t[t["sample"] == "sales with a prior recorded sale"].sample_rows.iloc[0] == 324_089
    assert round(100 * t[t.tier_basis == "assessor_mv_2021"].sample_share_of_oot.iloc[0], 1) == 90.5
    assert round(100 * t[t.tier_basis == "prior_sale_indexed"].sample_share_of_oot.iloc[0], 1) == 54.8
    ps = pd.read_csv(P2 / "psi_backfill_summary.csv"); h = ps[ps.split == "spatial hold-out states"].iloc[0]
    assert (round(h.prediction_psi, 3), round(h.max_unexpected_psi, 2), h.top_unexpected, int(h.n_investigate_unexpected)) == (0.015, 0.38, "baths", 6)
    pb = pd.read_csv(P2 / "psi_backfill.csv"); pb = pb[(pb.split == "spatial hold-out states") & (pb.psi > 0.25)]
    assert int(pb.column.str.startswith("comp_").sum()) == 4 and {"baths", "log_sqft"} <= set(pb.column)
    doc = (R.parent / "docs" / "avm_champion_challenger_validation.md").read_text()
    for x in ("C3 9.8%. Without one: 13.9%", "(90.5%)", "**16.8% (15.7–18.2%)**", "**−5.5 pp (CI −6.7 to −4.4)**", "## Reproduce"):
        assert x in doc, x
