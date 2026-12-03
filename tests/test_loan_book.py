"""Loan-book study: the numbers quoted in the README and docs/loan_book_size_validation.md, checked against
reports/p4/ (registered results) and reports/p4x/ (work after the registered results)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
P4, P4X = ROOT / "reports" / "p4", ROOT / "reports" / "p4x"


def _mal(x):
    return float(np.abs(np.log(x)).mean())


def test_plan_was_hashed_before_any_result_and_is_unchanged():
    rec = json.loads((P4 / "plan_hash.json").read_text())
    assert rec["file"] == "docs/loan_book_plan.md"
    assert hashlib.sha256((ROOT / rec["file"]).read_bytes()).hexdigest() == rec["sha256"]


def test_registered_rules():
    r = json.loads((P4 / "rules_summary.json").read_text())
    assert [(r[k]["within"], r[k]["passed"]) for k in ("P1", "P2", "P3")] == [(2, False), (6, True), (4, False)]
    e = r["P4"]["mean_abs_log_error"]
    assert (round(e["V2a"], 3), round(e["E1"], 3), round(e["N1"], 3), round(e["V2b"], 3)) == (0.158, 0.115, 0.142, 0.158)
    assert r["P4"]["better_benchmark"] == "E1" and round(r["P4"]["dm"]["p"], 2) == 0.15 and not r["P4"]["passed"]
    assert all(v < 1 for v in r["P2"]["ratios"].values()) and sum(v < 0.9 for v in r["P2"]["ratios"].values()) == 7


def test_runoff_of_the_book():
    q = pd.read_csv(P4 / "runoff.csv").query("horizon == 24 and rate_fill == 'median' and scope == 'all'")
    m1 = q.query("model == 'M1' and macro == 'realised'").set_index("origin")
    r0 = q.query("model == 'R0 run rate'")
    assert m1.exit_ratio.between(0.85, 1.15).sum() == 2 and r0.exit_ratio.between(0.85, 1.15).sum() == 2
    assert (round(_mal(m1.exit_ratio), 3), round(_mal(r0.exit_ratio), 3)) == (0.288, 0.230)
    assert m1.remaining_balance_ratio.between(0.90, 1.10).sum() == 7 and round(m1.remaining_balance_ratio["2009-12"], 2) == 0.70
    assert round(m1.exit_ratio["2009-12"], 2) == 3.29
    assert round(m1.book_balance["2009-12"] / 1e9, 1) == 40.6 and round(m1.book_balance["2023-12"] / 1e9, 1) == 109.2
    bm = pd.read_csv(P4 / "runoff_by_maturity.csv")
    long_share = bm[bm.band.isin(["37-84", "over 84"])].groupby("origin").act_payoff_dollars.sum() / bm.groupby("origin").act_payoff_dollars.sum()
    assert round(long_share.min(), 2) == 0.93 and round(long_share.max(), 2) == 0.98


def test_balance_24_months_ahead():
    b = pd.read_csv(P4 / "book.csv").query("model == 'M1' and macro == 'realised' and scope == 'US'")
    t = b.pivot(index="origin", columns="volume", values="bal24_ratio")
    within = t.apply(lambda c: int(c.between(0.90, 1.10).sum()))
    assert (within["V2a"], within["E1"], within["recorded volume"]) == (4, 5, 7)
    assert (round(_mal(t["V2a"]), 3), round(_mal(t["recorded volume"]), 3)) == (0.113, 0.050)
    assert round(t.loc["2009-12", "recorded volume"], 2) == 0.82
    share = b[b.volume == "V2a"].new_share_bal24_act
    assert round(share.min(), 2) == 0.38 and round(share.max(), 2) == 0.45


def test_projection():
    s = pd.read_csv(P4 / "projection_summary.csv").query("scope == 'US' and volume == 'E1'").set_index(["scenario", "model"])
    bn = lambda v: round(v / 1e9, 1)
    assert bn(s.loc[("baseline", "M1"), "balance_2026_09"]) == 128.4
    assert (bn(s.loc[("baseline", "M1"), "balance_2028_12"]), bn(s.loc[("severe", "M1"), "balance_2028_12"])) == (133.5, 135.3)
    assert round(s.loc[("baseline", "M1"), "new_share_balance_2028_12"], 2) == 0.39


def test_after_the_registered_results_volume():
    d = pd.read_csv(P4X / "volume_dev.csv").set_index("method")
    assert [round(d.mean_abs_log_12m[m], 3) for m in ("V2a", "S0", "S1", "V3a", "E1", "C1")] == [0.158, 0.168, 0.126, 0.121, 0.115, 0.113]
    assert round(d.share_below_recorded["V2a"], 2) == 0.91 and round(d.dm_p_vs_E1["C1"], 2) == 0.84
    v = pd.read_csv(P4X / "r2_volume_check.csv").pivot(index="origin", columns="method", values="ratio")
    assert len(v) == 14 and [int(v[m].between(0.75, 1.25).sum()) for m in ("V2a", "E1", "S1", "C1")] == [11, 13, 14, 13]


def test_after_the_registered_results_balance_and_exits():
    b = pd.read_csv(P4X / "r2_book_check.csv")
    t = b.assign(c=b.payoff + "+" + b.volume).pivot(index="origin", columns="c", values="bal24_ratio")
    assert [int(t[c].between(0.90, 1.10).sum()) for c in ("B+V2a", "B+E1", "B+S1", "B+C1", "CRAh+C1", "B+recorded volume")] == [10, 11, 13, 12, 12, 14]
    b1 = pd.read_csv(P4X / "book.csv")
    for s, want in (("development", [4, 5, 7, 7]), ("check", [5, 6, 7, 6])):
        u = b1[(b1.set == s) & (b1.payoff == "B")].pivot(index="origin", columns="volume", values="bal24_ratio")
        assert [int(u[c].between(0.90, 1.10).sum()) for c in ("V2a", "E1", "S1", "C1")] == want
    r = pd.read_csv(P4X / "r2_runoff_check.csv").query("chargeoff == 'M1'").pivot(index="origin", columns="payoff", values="exit_ratio")
    assert [int(r[c].between(0.85, 1.15).sum()) for c in ("B", "CRAh", "RC", "RCh")] == [8, 9, 7, 8]      # none reaches 11 of 14
    assert (round(_mal(r["B"]), 3), round(_mal(r["CRAh"]), 3)) == (0.173, 0.126)
    gain = np.abs(np.log(r["B"])) - np.abs(np.log(r["CRAh"]))
    assert (gain > 0).sum() == 9 and round(gain.nlargest(3).sum() / gain.sum(), 2) == 0.72


def test_after_the_registered_results_young_loans():
    for name, cnt, dol, med in (("r2_chargeoff_new_dev.csv", 0.66, 0.98, 2.1), ("r2_chargeoff_new_check.csv", 0.73, 1.07, 2.8)):
        c = pd.read_csv(P4X / name); x = c[c.chargeoff == "M1vi"]
        assert (round(_mal(x.count_ratio), 2), round(_mal(x.dollar_ratio), 2), round(x.dollar_ratio.median(), 1)) == (cnt, dol, med)
    d = pd.read_csv(P4X / "runoff_dev.csv").query("chargeoff == 'M1' and payoff == 'B'")
    assert round(d.act_exit_chargeoff_balance.sum() / d.act_chargeoff_dollars.sum(), 2) == 0.56


def test_fit_summaries_stand_in_for_the_per_fit_logs():
    s = pd.read_csv(P4 / "volume_fit_summary.csv")
    assert s.fits.sum() == 4560 and s.V2_refit_without_ar.sum() == 17 and s.V2_not_converged.sum() == 0
    assert not (P4 / "volume_fit_log.csv").exists() and not (P4X / "volume_fit_log.csv").exists()


def test_the_balance_is_a_loose_test_of_the_hazards():
    """README and report section 3: exits are a small share of the remaining balance, and a run rate does as well."""
    q = pd.read_csv(P4 / "runoff.csv").query("horizon == 24 and rate_fill == 'median' and scope == 'all'")
    m1 = q.query("model == 'M1' and macro == 'realised'").set_index("origin")
    r0 = q.query("model == 'R0 run rate'").set_index("origin")
    k = m1.act_exit / m1.act_remaining_balance
    assert (round(k.min(), 2), round(k.max(), 2)) == (0.14, 0.40) and 0.25 * k.max() < 0.10
    assert (round(0.2 * k.min(), 2), round(0.2 * k.max(), 2)) == (0.03, 0.08)
    plug = lambda x: (x.book_balance - x.act_amortisation - x.pred_exit) / x.act_remaining_balance
    assert plug(r0).between(0.90, 1.10).sum() == 8 and round(_mal(plug(r0)), 3) == 0.060
    assert round(_mal(m1.remaining_balance_ratio), 3) == 0.085
    gap = (plug(m1) - m1.remaining_balance_ratio).abs()
    assert gap.drop("2009-12").max() < 0.01 and round(gap["2009-12"], 2) == 0.03
    pay = lambda d: d.pred_exit_payoff / d.act_exit_payoff
    held = q.query("model == 'M1' and macro == 'held at origin'").set_index("origin")
    assert (round(_mal(pay(m1)), 3), round(_mal(pay(held)), 3)) == (0.325, 0.281)
    assert (round(pay(m1)["2009-12"], 2), round(pay(held)["2009-12"], 2)) == (4.19, 2.16)
    bm = pd.read_csv(P4 / "runoff_by_maturity.csv")
    past = bm[bm.band == "past maturity"].set_index("origin").loans / bm.groupby("origin").loans.sum()
    assert (round(past.min(), 2), round(past.max(), 2)) == (0.04, 0.11)


def test_where_the_balance_miss_comes_from():
    b = pd.read_csv(P4 / "book.csv").query("model == 'M1' and macro == 'realised' and scope == 'US'")
    v, rec = b[b.volume == "V2a"].set_index("origin"), b[b.volume == "recorded volume"].set_index("origin")
    vol = v.pred_new_volume / v.act_new_volume
    assert round(1 - vol.min(), 2) == 0.31 and vol.max() < 1
    new = rec.pred_bal24_new / rec.act_bal24_new
    assert (round(new.min(), 2), round(new.max(), 2)) == (0.97, 1.00)
    m1 = pd.read_csv(P4 / "runoff.csv").query("horizon == 24 and rate_fill == 'median' and scope == 'all' and model == 'M1' and macro == 'realised'").set_index("origin")
    off = (m1.pred_remaining_balance - m1.act_remaining_balance) / v.act_bal24
    assert [round(off[o], 3) for o in ("2013-12", "2015-12", "2017-12")] == [0.023, 0.026, 0.023]
    assert (round(off[["2011-12", "2019-12", "2021-12", "2023-12"]].max(), 3), round(off[["2011-12", "2019-12", "2021-12", "2023-12"]].min(), 3)) == (-0.024, -0.036)
    assert round(v.bal24_ratio["2013-12"], 4) == 0.9035 and round(v.bal24_ratio["2013-12"] - off["2013-12"], 2) == 0.88


def test_projection_cautions():
    s = pd.read_csv(P4 / "projection_summary.csv").query("scope == 'US' and model == 'M1'").set_index(["scenario", "volume"])
    bn = lambda x: round(x / 1e9, 1)
    assert (bn(s.loc[("baseline", "V2_baseline"), "balance_2028_12"]), bn(s.loc[("severe", "V2_severe"), "balance_2028_12"])) == (134.0, 125.8)
    pv = pd.read_csv(P4 / "projection_volume.csv").query("method == 'E1'")
    by_year = pv.groupby(pv.month.str[:4]).US.sum() / 1e9
    assert (round(by_year["2027"], 1), round(by_year["2028"], 1)) == (24.5, 24.7)
    vm = pd.read_csv(P4 / "volume_monthly.csv").set_index("month")["dollars:US"]
    assert round(vm.loc["2025-09":"2026-08"].sum() / 1e9, 1) == 25.8 and round(vm.loc["2025-01":"2025-12"].sum() / 1e9, 1) == 27.3 and vm["2026-09"] == 0
    rc = pd.read_csv(P4 / "recording_check.csv").set_index("month").ratio
    assert (round(rc["2026-07"], 2), round(rc["2026-08"], 2)) == (0.94, 0.85)


def test_after_the_registered_results_baselines():
    d = pd.read_csv(P4X / "volume_dev.csv").set_index("method"); c = pd.read_csv(P4X / "volume_check.csv").set_index("method")
    for col, tab in (("mean_abs_log_12m", d), ("mean_abs_log_24m_dev", d), ("mean_abs_log_24m_check", c)):
        assert tab.loc["S0", col] > tab.loc["V2a", col] and tab.loc["V3a", col] < tab.loc["S1", col]      # macro terms: direction, not significance
    assert [round(x, 3) for x in (d.mean_abs_log_24m_dev["S0"], d.mean_abs_log_24m_dev["V2a"], c.mean_abs_log_24m_check["S0"], c.mean_abs_log_24m_check["V2a"])] == [0.219, 0.192, 0.242, 0.224]
    assert round(d.dm_p_vs_S1["V3a"], 2) == 0.72
    b1 = pd.read_csv(P4X / "book.csv"); ck = b1[b1.set == "check"]
    rc = ck[(ck.payoff == "RC") & (ck.volume == "C1")].bal24_ratio; reg = ck[(ck.payoff == "B") & (ck.volume == "V2a")].bal24_ratio
    assert rc.between(0.90, 1.10).sum() == 5 and reg.between(0.90, 1.10).sum() == 5
    s1 = pd.concat([pd.read_csv(P4X / "volume_dev_by_origin.csv").query("method == 'S1' and horizon == 24"),
                    pd.read_csv(P4X / "volume_check_by_origin.csv").query("method == 'S1'")]).set_index("origin").ratio
    assert [round(s1[o], 3) for o in ("2013-12", "2015-12", "2014-12")] == [0.775, 0.797, 0.770]
    j = pd.read_csv(P4X / "r2_book_check.csv").query("payoff == 'B' and volume == 'V2a'").bal24_ratio
    assert ((j >= 0.90) & (j < 0.905)).sum() == 3


def _book_and_runoff():
    b = pd.read_csv(P4 / "book.csv").query("scope == 'US' and model == 'M1' and macro == 'realised'")
    q = pd.read_csv(P4 / "runoff.csv").query("horizon == 24 and rate_fill == 'median' and scope == 'all'")
    allq = pd.read_csv(P4 / "runoff.csv").query("horizon == 24 and scope == 'all'")
    return b, q.query("model == 'M1' and macro == 'realised'").set_index("origin"), allq


def test_the_completeness_rule_decides_P2():
    """Report §2 and deviation D1: under the plan's rule as written the 2023-12 origin cannot be scored."""
    rec = json.loads((P4 / "recording_check.json").read_text())
    assert (rec["last_complete_month_plan_rule"], rec["last_complete_month"]) == ("2023-12", "2026-08")
    b, m1, _ = _book_and_runoff()
    v = pd.read_csv(P4 / "volume_dec_origins.csv").query("node == 'US' and horizon == 24 and measure == 'dollars' and method == 'V2a'")
    keep = lambda s: s[s.index != "2023-12"]
    p1 = keep(m1.exit_ratio).between(0.85, 1.15).sum()
    p2 = keep(v.set_index("origin").ratio).between(0.75, 1.25).sum()
    p3 = keep(b[b.volume == "V2a"].set_index("origin").bal24_ratio).between(0.90, 1.10).sum()
    assert (p1, p2, p3) == (2, 5, 4)
    sys.path.insert(0, str(ROOT / "src"))
    from mval.p4 import dm_hln
    u = pd.read_csv(P4 / "volume_us_by_origin.csv").query("recon == 'MinT' and horizon == 12 and measure == 'dollars'")
    x = u.pivot(index="origin", columns="method", values="abs_log")
    x = x[x.index <= "2022-12"]
    assert len(x) == 53 and [round(x[m].mean(), 3) for m in ("V2a", "E1", "N1")] == [0.156, 0.116, 0.146]
    assert round(dm_hln((x.V2a - x.E1).to_numpy(), h=4)["p"], 2) == 0.22


def test_the_volume_shortfall_is_in_loan_size():
    v = pd.read_csv(P4 / "volume_dec_origins.csv").query("node == 'US' and horizon == 24")
    d = v[v.measure == "dollars"].pivot(index="origin", columns="method", values="ratio")
    c = v[v.measure == "count"].pivot(index="origin", columns="method", values="ratio")
    size = d / c
    assert (round(c.V2a.min(), 2), round(c.V2a.max(), 2), round(c.V2a.mean(), 2)) == (0.85, 1.42, 1.04)
    assert (round(size.V2a.min(), 2), round(size.V2a.max(), 2), round(size.V2a.mean(), 2)) == (0.63, 0.91, 0.81)
    assert (size.V2a < 1).all() and round(size.E1.mean(), 2) == 0.96
    assert round(1 - d.V2a.mean(), 2) == 0.17
    assert (d.V2a.between(0.8, 1.2).sum(), d.E1.between(0.8, 1.2).sum()) == (4, 7)
    over = (d > 1).apply(lambda s: sorted(s[s].index))
    assert over["E1"] == ["2017-12", "2021-12"] and over["N1"] == ["2011-12", "2017-12", "2021-12"]
    assert list(d.index[(d[["E1", "N1", "N2"]] > 1.25).any(axis=1)]) == ["2021-12"] and d.loc["2021-12", "E1"] < 1.25
    u = pd.read_csv(P4 / "volume_us_by_origin.csv").query("recon == 'MinT' and horizon == 12")
    s12 = (u[u.measure == "dollars"].pivot(index="origin", columns="method", values="ratio")
           / u[u.measure == "count"].pivot(index="origin", columns="method", values="ratio"))
    assert ((s12.V2a < 1).sum(), (s12.E1 < 1).sum(), len(s12)) == (57, 35, 57)
    assert (round(s12.V2a.median(), 2), round(s12.E1.median(), 2)) == (0.87, 0.98)


def test_history_alone_baselines():
    """Report §3 and §5: forecasts from history alone, computed from the published tables."""
    b, m1, _ = _book_and_runoff()
    t = b.pivot(index="origin", columns="volume", values="bal24_ratio")
    act = b[b.volume == "V2a"].set_index("origin").act_bal24
    bt = m1.book_balance
    trend = ((2 * bt - bt.shift(1)) / act).dropna()
    assert trend.between(0.90, 1.10).sum() == 7 and round(_mal(trend), 3) == 0.068
    seven = t.drop("2009-12")
    assert (seven.V2a.between(0.90, 1.10).sum(), round(_mal(seven.V2a), 3)) == (4, 0.092)
    assert (seven.E1.between(0.90, 1.10).sum(), round(_mal(seven.E1), 3)) == (5, 0.068)
    flat = bt / act
    assert flat.between(0.90, 1.10).sum() == 2 and round(_mal(flat), 3) == 0.161
    keep = (m1.act_remaining_balance / m1.book_balance).shift(1) * m1.book_balance / m1.act_remaining_balance
    keep = keep.dropna()
    assert keep.between(0.90, 1.10).sum() == 7 and round(_mal(keep), 3) == 0.042
    assert m1.remaining_balance_ratio.drop("2009-12").between(0.90, 1.10).sum() == 7 and round(_mal(m1.remaining_balance_ratio.drop("2009-12")), 3) == 0.047
    reg = b[b.volume == "V2a"].set_index("origin"); rv = b[b.volume == "recorded volume"].set_index("origin")
    carry = (reg.act_co24_new.shift(1) / reg.act_co24_new).dropna()
    model = (reg.pred_co24_new / reg.act_co24_new).drop("2009-12")
    assert round(_mal(carry), 2) == 0.63 and round(_mal(model), 2) == 2.61
    assert round(_mal((rv.pred_co24_new / rv.act_co24_new).drop("2009-12")), 2) == 2.72
    assert (round(carry.min(), 2), round(carry.max(), 2)) == (0.30, 5.05) and (np.abs(np.log(carry)) < np.abs(np.log(model))).all()


def test_offsets_and_wording():
    b, m1, q = _book_and_runoff()
    reg = b[b.volume == "V2a"].set_index("origin"); rv = b[b.volume == "recorded volume"].set_index("origin")
    over = reg.pred_co24_new - reg.act_co24_new
    assert round(over["2019-12"] / 1e6) == 250 and round(over["2019-12"] / reg.act_co24["2019-12"], 2) == 0.27
    g = lambda c: round((m1["pred_" + c] - m1["act_" + c])["2019-12"] / 1e9, 2)
    assert (g("exit_payoff"), g("exit_chargeoff"), g("exit")) == (-3.55, 6.55, 3.00)
    r = reg.loc["2009-12"]
    book_gap = ((r.pred_bal24 - r.pred_bal24_new) - (r.act_bal24 - r.act_bal24_new)) / r.act_bal24
    assert (round(book_gap, 3), round((r.pred_bal24_new - r.act_bal24_new) / r.act_bal24, 3)) == (-0.169, -0.060)
    under = (1 - reg.bal24_ratio).mean(); gain = (rv.bal24_ratio - reg.bal24_ratio).mean()
    assert (round(100 * under, 1), round(100 * gain, 1), round(gain / under, 2)) == (10.4, 7.3, 0.70)
    s = q.pivot_table(index=["origin", "model", "macro"], columns="rate_fill", values="exit_ratio")
    move = pd.concat([(s.plus2 - s["median"]).abs(), (s.minus2 - s["median"]).abs()], axis=1).max(axis=1)
    assert round(move.xs("M1", level="model").max(), 3) == 0.011 and round(move.max(), 3) == 0.012
    for f, n, med in (("r2_chargeoff_new_dev.csv", 15, 1.77), ("r2_chargeoff_new_check.csv", 14, 1.62)):
        c = pd.read_csv(P4X / f).query("chargeoff == 'M1vi'")
        per = (c.pred_dollars / c.pred_n) / (c.act_dollars / c.act_n)
        assert len(per) == n and (per > 1).all() and round(per.median(), 2) == med


# ---------------------------------------------------------------- round 3 (report section 7.6, README section 4)
TREND, FLAT = "trend: book balance plus its 24-month change", "no change: book balance at T"


def test_round3_balance_at_all_29_origins():
    s = pd.read_csv(P4X / "r3_book_summary.csv").set_index(["set", "method"])
    cell = lambda st, m: (int(s.loc[(st, m), "within"]), round(s.loc[(st, m), "mean_abs_log"], 3))
    want = {"hazards + V2a": [(4, 0.113), (5, 0.096), (10, 0.094), (19, 0.099)],
            "hazards + E1": [(5, 0.095), (6, 0.059), (11, 0.065), (22, 0.072)],
            "hazards + C1": [(7, 0.089), (6, 0.060), (12, 0.060), (25, 0.068)],
            "hazards + K2": [(6, 0.084), (6, 0.059), (12, 0.058), (24, 0.065)],
            "hazards + recorded volume": [(7, 0.050), (7, 0.028), (14, 0.027), (28, 0.034)],
            TREND: [(7, 0.084), (6, 0.054), (12, 0.055), (25, 0.063)],
            FLAT: [(2, 0.161), (2, 0.160), (3, 0.157), (7, 0.159)]}
    for m, w in want.items():
        assert [cell(st, m) for st in ("registered Decembers", "even-year Decembers", "June origins", "all 29")] == w, m
    assert s.xs("all 29").origins.eq(29).all()
    b = pd.read_csv(P4X / "r3_book.csv")
    t = b.pivot(index="origin", columns="method", values="bal24_ratio")
    assert len(t) == 29 and np.allclose(b.bal24_ratio, b.pred_bal24 / b.act_bal24)
    out = lambda m: sorted(t.index[~t[m].between(0.90, 1.10)])
    assert out("hazards + C1") == ["2009-12", "2010-06", "2020-06", "2020-12"]
    assert out(TREND) == ["2009-12", "2010-06", "2010-12", "2020-06"]
    assert out("hazards + recorded volume") == ["2009-12"] and round(t.loc["2009-12", TREND], 2) == 0.82
    d = np.abs(np.log(t["hazards + C1"])) - np.abs(np.log(t[TREND]))
    assert int((d < 0).sum()) == 17
    sys.path.insert(0, str(ROOT / "src"))
    from mval.p4 import dm_hln
    assert round(dm_hln(d.sort_index().to_numpy(), h=4)["p"], 2) == 0.50
    h = b[b.method == TREND]                                             # the trend uses only balances known at the origin
    assert np.allclose(h.pred_bal24, 2 * h.book_balance - h.book_balance_24m_before)


def test_round3_matches_the_registered_and_earlier_tables():
    b = pd.read_csv(P4X / "r3_book.csv").set_index(["method", "origin"]).bal24_ratio
    reg = pd.read_csv(P4 / "book.csv").query("model == 'M1' and macro == 'realised' and scope == 'US'")
    for v in ("V2a", "E1", "recorded volume"):
        p = reg[reg.volume == v].set_index("origin").bal24_ratio
        assert np.allclose(b.loc[f"hazards + {v}"].reindex(p.index), p, rtol=1e-9)
    r1 = pd.read_csv(P4X / "book.csv").query("payoff == 'B' and volume == 'C1'").set_index("origin").bal24_ratio
    assert len(r1) > 0 and np.allclose(b.loc["hazards + C1"].reindex(r1.index), r1, rtol=1e-9)


def test_round3_counts_times_loan_size():
    v = pd.read_csv(P4X / "r3_volume.csv").set_index("method")
    assert [round(x, 3) for x in v.mean_abs_log_12m[["V2a", "E1", "S1", "C1", "K0", "K1", "K2"]]] == [0.158, 0.115, 0.126, 0.113, 0.120, 0.123, 0.117]
    assert [round(x, 3) for x in v["mean_abs_log_24m | all 29"][["V2a", "E1", "C1", "K0", "K1", "K2"]]] == [0.207, 0.146, 0.134, 0.153, 0.157, 0.133]
    assert [int(x) for x in v["within_0.75_1.25_24m | all 29"][["V2a", "E1", "C1", "K0", "K1", "K2"]]] == [22, 27, 27, 27, 25, 26]
    assert (round(v.dm_p_vs_C1_12m["K2"], 2), round(v.dm_p_vs_E1_12m["K2"], 2)) == (0.77, 0.87)
    c = json.loads((P4X / "r3_choice.json").read_text())
    assert c["lowest_12m_error_among_K"] == "K2" and c["replaces_C1"] is False and c["volume_method"] == "C1"
    assert c["mean_abs_log_12m"]["K2"] > c["mean_abs_log_12m"]["C1"]          # the rule's first condition fails
    p = c["count_and_size_parts"]
    assert (round(p["12m"]["count_mean_ratio"], 2), round(p["12m"]["size_mean_ratio"], 2)) == (0.99, 1.00)
    assert (round(p["24m"]["count_mean_ratio"], 2), round(p["24m"]["size_mean_ratio"], 2)) == (0.97, 1.01)
    assert (round(p["12m"]["count_mean_abs_log"], 3), round(p["12m"]["size_mean_abs_log"], 3)) == (0.096, 0.084)
    assert (round(p["24m"]["count_mean_abs_log"], 3), round(p["24m"]["size_mean_abs_log"], 3)) == (0.125, 0.109)
    o = pd.read_csv(P4X / "r3_volume_by_origin.csv")
    k24 = o[o.horizon == 24]
    assert np.allclose(k24[k24.method == "K2"].ratio, (k24[k24.method == "K2"].count_ratio * k24[k24.method == "K2"].size_ratio))
    k0 = k24[(k24.method == "K0") & (k24.set == "registered Decembers")]
    assert len(k0) == 8 and round(k0.size_ratio.mean(), 2) == 0.96        # against 0.81 for the size implied by the registered model
    k1 = k24[k24.method == "K1"].set_index("origin").ratio
    assert (round(k1["2011-12"], 2), round(k1["2021-12"], 2), round(k1["2022-06"], 2)) == (1.18, 1.41, 1.33)
    u = pd.read_csv(P4 / "volume_us_by_origin.csv").query("recon == 'MinT' and horizon == 12 and measure == 'count'")
    e = u.pivot(index="origin", columns="method", values="abs_log")     # registered count forecasts: no gain from the macro terms
    assert len(e) == 57 and (round(e.V2a.mean(), 3), round(e.E1.mean(), 3)) == (0.095, 0.096)
    sys.path.insert(0, str(ROOT / "src"))
    from mval.p4 import dm_hln
    assert round(dm_hln((e.V2a - e.E1).sort_index().to_numpy(), h=4)["p"], 2) == 0.94
    r = u.pivot(index="origin", columns="method", values="ratio").mean()
    assert r.round(2).between(0.97, 1.03).all()


def test_round3_where_the_volume_error_matters():
    c = pd.read_csv(P4X / "r3_chargeoff_parts.csv").set_index("origin")
    assert len(c) == 8
    assert (round(100 * c.new_share_of_recorded.min(), 1), round(100 * c.new_share_of_recorded.max(), 1)) == (0.2, 1.0)
    assert round(100 * c.change_from_volume_error.abs().max(), 1) == 0.9
    assert (round(c.act_co24_new.min() / 1e6), round(c.act_co24_new.max() / 1e6)) == (3, 13)
    assert (round(c.pred_co24_new_forecast_volume.min() / 1e6), round(c.pred_co24_new_forecast_volume.max() / 1e6)) == (64, 253)
    assert (round(c.book_error.min() / 1e9, 1), round(c.book_error.max() / 1e9, 1)) == (-1.3, 5.8)
    b = pd.read_csv(P4 / "book.csv").query("model == 'M1' and macro == 'realised' and scope == 'US' and volume == 'V2a'").set_index("origin")
    assert np.allclose(c.new_share_of_recorded, (b.act_co24_new / b.act_co24).reindex(c.index))


def test_round3_range_for_new_lending():
    d = pd.read_csv(P4X / "r3_balance_sensitivity.csv").set_index("new_lending_scale")
    assert [round(d.balance_2028_12[k] / 1e9, 1) for k in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)] == [117.7, 123.0, 128.2, 133.5, 138.7, 144.0]
    assert [round(100 * d.change_in_balance[k], 1) for k in (0.7, 0.8, 0.9, 1.1)] == [-11.8, -7.9, -3.9, 3.9]
    s = pd.read_csv(P4 / "projection_summary.csv").query("scope == 'US' and scenario == 'baseline' and volume == 'E1' and model == 'M1'").iloc[0]
    assert round(s.new_share_balance_2028_12, 2) == 0.39 and np.isclose(d.balance_2028_12[1.0], s.balance_2028_12)
    y = pd.read_csv(P4X / "r3_volume_by_year.csv").set_index("year")
    ch = lambda col, a, b: round(100 * (y.loc[b, col] / y.loc[a, col] - 1))
    assert (ch("dollars", 2007, 2009), ch("dollars", 2009, 2011), ch("dollars", 2019, 2020), ch("dollars", 2020, 2021)) == (-28, 72, -6, 66)
    assert (ch("count", 2007, 2009), ch("count", 2019, 2020)) == (-45, -20)
    pc = lambda col, yr: round(100 * y.loc[yr, col + "_change"])
    assert [pc("count", k) for k in (2008, 2009, 2020)] == [-30, -21, -20]
    assert [pc("average_size", k) for k in (2010, 2011, 2020, 2021)] == [21, 36, 18, 20]
    assert all(y.loc[k, "average_size_change"] < 0 for k in (2022, 2023, 2024))


def test_round3_frozen_forecast():
    fz = json.loads((P4X / "forward_frozen.json").read_text())
    assert fz["frozen"] == "2026-12-02" and fz["volume_origin"] == "2026-08" and fz["book_at"] == "2026-09"
    for f, h in fz["sha256"].items():                                    # the frozen tables have not been edited
        assert hashlib.sha256((P4X / f).read_bytes()).hexdigest() == h, f
    assert round(fz["balance_2026_09"] / 1e9, 1) == 128.4 and max(fz["reproduction"].values()) < 1e-9
    b = pd.read_csv(P4X / "forward_balance.csv").pivot(index="month", columns="method", values="balance") / 1e9
    row = lambda m: [round(b.loc[k, m], 1) for k in ("2026-12", "2027-12", "2028-12")]
    assert row("hazards + C1") == [131.3, 135.0, 139.1] and row("hazards + E1") == [131.1, 132.5, 133.5]
    assert row("hazards + K2") == [130.9, 132.6, 134.7]
    assert row("trend: book balance plus its 24-month change, pro rata") == [130.0, 137.5, 145.0]
    assert row("no change: book balance at 2026-09") == [128.2, 128.2, 128.2]
    p = pd.read_csv(P4 / "projection_summary.csv").query("scope == 'US' and scenario == 'baseline' and volume == 'E1' and model == 'M1'").iloc[0]
    assert np.isclose(b.loc["2028-12", "hazards + E1"] * 1e9, p.balance_2028_12, rtol=1e-9)
    trend = (2 * fz["book_balance_2026_09"] - fz["book_balance_2024_09"]) / 1e9   # 24 months of the last 24 months' change
    assert np.isclose(b.loc["2028-09", "trend: book balance plus its 24-month change, pro rata"], trend, rtol=1e-9)
    v = pd.read_csv(P4X / "forward_volume.csv").query("scope == 'US'")
    v["year"] = v.month.str[:4]
    d = v.pivot_table(index="year", columns="method", values="dollars", aggfunc="sum") / 1e9
    assert [round(d.loc[k, "C1"], 1) for k in ("2027", "2028")] == [26.9, 28.1]
    assert [round(d.loc[k, "E1"], 1) for k in ("2027", "2028")] == [24.5, 24.7]
    assert [round(d.loc[k, "K2"], 1) for k in ("2027", "2028")] == [24.9, 25.9]
    k2 = v[v.method == "K2"]
    assert np.allclose(k2.dollars, k2["count"] * k2.average_size)
    n = k2.groupby("year")["count"].sum()
    assert (round(n["2027"]), round(n["2028"])) == (33010, 33202)
    assert (round(k2.average_size.iloc[0] / 1e3), round(k2.average_size.iloc[-1] / 1e3)) == (741, 799)
    sc = pd.read_csv(P4X / "forward_scores.csv")
    assert list(sc.columns) == ["release", "scored_through", "quantity", "scope", "method", "forecast", "recorded", "ratio", "band_low", "band_high", "inside"]
    if len(sc):                                                          # scores are appended as SBA publishes; a score never falls before the origin
        assert (sc.scored_through > "2026-08").all() and np.allclose(sc.ratio, sc.forecast / sc.recorded)


def test_round3_text_matches_the_findings_log():
    doc = (ROOT / "docs" / "loan_book_size_validation.md").read_text()
    log = doc[doc.index("## 8. Findings log"):doc.index("## 9. ")]
    import re
    recs = re.findall(r"^\| (LB\d+) \| ([^|]+) \| ([^|]+) \|", log, flags=re.M)
    assert [r[0] for r in recs] == [f"LB{i}" for i in range(1, 18)]
    status = [r[2].strip() for r in recs]
    assert (status.count("Open"), status.count("Info")) == (9, 8)
    readme = (ROOT / "README.md").read_text()
    assert "adds seventeen (nine open, eight for information)" in readme
    spec = (ROOT / "docs" / "loan_book_followup_round3.md").read_text()
    assert "before any of it was run" in spec and "Part E" in spec


# ---------------------------------------------------------------- round 4 (report section 7.7, README section 4)
C1, S1, REC = "hazards + C1", "hazards + S1", "hazards + recorded volume"


def test_round4_drift_model_alone_and_the_bias():
    s = pd.read_csv(P4X / "r4_book_summary.csv").set_index(["set", "method"])
    cell = lambda m: (int(s.loc[("all 29", m), "within"]), round(s.loc[("all 29", m), "mean_abs_log"], 3), round(s.loc[("all 29", m), "mean_ratio"], 3))
    assert cell(S1) == (27, 0.069, 0.948) and cell(C1) == (25, 0.068, 0.952) and cell(TREND) == (25, 0.063, 0.964)
    assert cell(REC) == (28, 0.034, 0.985) and cell("hazards + V2a") == (19, 0.099, 0.906) and cell(FLAT) == (7, 0.159, 0.854)
    assert [int(s.loc[(st, S1), "within"]) for st in ("registered Decembers", "even-year Decembers", "June origins")] == [7, 7, 13]
    q = pd.read_csv(P4X / "r4_book_quarterly.csv")
    q = q[(q.months_ahead == 24) & (q.set != "2024-06, not scored before")]
    t = q.pivot(index="origin", columns="method", values="ratio")
    assert len(t) == 29 and sorted(t.index[~t[S1].between(0.90, 1.10)]) == ["2009-12", "2010-06"]
    r3 = pd.read_csv(P4X / "r3_book.csv").pivot(index="origin", columns="method", values="bal24_ratio")   # round 3 is reproduced
    for m in (C1, "hazards + V2a", "hazards + E1", REC, TREND, FLAT):
        assert np.allclose(t[m], r3[m].reindex(t.index), rtol=1e-9), m
    c = t[C1].sort_index()
    assert int((c < 1).sum()) == 23 and round(c[c.index <= "2015-12"].mean(), 3) == 0.928 and round(c[c.index > "2015-12"].mean(), 3) == 0.972
    assert (len(c[c.index <= "2015-12"]), len(c[c.index > "2015-12"])) == (13, 16)
    j = json.loads((P4X / "r4_summary.json").read_text())
    assert j["S1_against_C1"]["S1_closer_at"] == 12 and round(j["S1_against_C1"]["dm_p"], 2) == 0.93 and round(j["S1_against_trend"]["dm_p"], 2) == 0.48
    d = np.abs(np.log(t[S1])) - np.abs(np.log(t[C1]))
    assert int((d < 0).sum()) == 12
    from mval.p4 import dm_hln
    assert round(dm_hln(d.sort_index().to_numpy(), h=4)["p"], 2) == 0.93


def test_round4_by_processing_group():
    g = pd.read_csv(P4X / "r4_group_summary.csv").set_index(["method", "group"])
    row = lambda m: [(int(g.loc[(m, k), "within"]), round(g.loc[(m, k), "mean_abs_log"], 3)) for k in ("express", "preferred", "standard_other")]
    assert row("hazards + V2a") == [(24, 0.050), (10, 0.117), (23, 0.074)]
    assert row(C1) == [(21, 0.071), (25, 0.077), (24, 0.063)]
    assert row(S1) == [(21, 0.074), (25, 0.078), (23, 0.076)] and row("hazards + E1") == [(22, 0.095), (22, 0.084), (22, 0.062)]
    assert row(REC) == [(19, 0.088), (28, 0.036), (28, 0.035)]
    assert row(TREND) == [(17, 0.087), (22, 0.071), (21, 0.081)] and row(FLAT) == [(27, 0.047), (1, 0.192), (18, 0.128)]
    sh = g.loc[C1].share_of_recorded_balance
    assert [round(100 * sh[k]) for k in ("express", "preferred", "standard_other")] == [3, 75, 21]
    b = pd.read_csv(P4X / "r4_book_by_group.csv")
    b = b[b.set != "2024-06, not scored before"]
    assert b.groupby(["method", "group"]).origin.nunique().eq(29).all() and np.allclose(b.ratio, b.pred_bal24 / b.act_bal24)
    us = pd.read_csv(P4X / "r4_book_quarterly.csv").query("months_ahead == 24").set_index(["method", "origin"])
    tot = b.groupby(["method", "origin"])[["pred_bal24", "act_bal24"]].sum()                               # the groups add up to the US
    for m in (C1, REC):
        assert np.allclose(tot.loc[m].act_bal24, us.loc[m].act.reindex(tot.loc[m].index), rtol=1e-9)
        assert np.allclose(tot.loc[m].pred_bal24, us.loc[m].pred.reindex(tot.loc[m].index), rtol=1e-6)


def test_round4_interval_and_its_check():
    i = pd.read_csv(P4X / "r4_interval.csv").set_index(["method", "months_ahead"])
    row = lambda m, h: [round(i.loc[(m, h), k], 3) for k in ("p10", "p50", "p90", "min", "max")]
    assert row(C1, 6) == [0.990, 1.009, 1.027, 0.965, 1.082] and row(C1, 12) == [0.975, 1.019, 1.105, 0.956, 1.142]
    assert row(C1, 18) == [0.965, 1.032, 1.130, 0.946, 1.261] and row(C1, 24) == [0.963, 1.047, 1.157, 0.925, 1.329]
    assert row(TREND, 6) == [1.000, 1.030, 1.052, 0.985, 1.097] and row(TREND, 12) == [0.979, 1.034, 1.093, 0.969, 1.129]
    assert row(TREND, 18) == [0.965, 1.036, 1.137, 0.944, 1.169] and row(TREND, 24) == [0.949, 1.044, 1.125, 0.922, 1.215]
    assert row(S1, 24)[:3] == [0.979, 1.056, 1.101]
    q = pd.read_csv(P4X / "r4_book_quarterly.csv")
    q = q[(q.set != "2024-06, not scored before") & (q.method == C1) & (q.months_ahead == 24)]
    assert np.allclose(np.quantile(1 / q.ratio, [0.1, 0.5, 0.9]), [i.loc[(C1, 24), k] for k in ("p10", "p50", "p90")])
    c = pd.read_csv(P4X / "r4_interval_check.csv")
    n = lambda m: (len(c[c.method == m]), int(c[c.method == m].inside.sum()), int((c[c.method == m].recorded_over_forecast > c[c.method == m].high).sum()),
                   int((c[c.method == m].recorded_over_forecast < c[c.method == m].low).sum()))
    assert n(C1) == (16, 8, 2, 6) and n(TREND) == (16, 11, 0, 5)
    lowc = c[(c.method == C1) & (c.recorded_over_forecast < c.low)]
    assert list(lowc.origin) == ["2016-06", "2016-12", "2017-06", "2017-12", "2018-06", "2018-12"]
    assert (round(lowc.recorded_over_forecast.min(), 2), round(lowc.recorded_over_forecast.max(), 2), round(lowc.low.iloc[0], 2)) == (0.92, 1.03, 1.04)
    assert (c.closed_windows.min(), c.closed_windows.max()) == (10, 25)
    f = pd.read_csv(P4X / "r4_forward_interval.csv").set_index(["method", "month"]) / 1e9
    bn = lambda m, mo: [round(f.loc[(m, mo), k], 1) for k in ("forecast", "p10", "p50", "p90", "min", "max")]
    assert bn(C1, "2027-09") == [133.9, 130.6, 136.5, 148.0, 128.0, 153.0] and bn(C1, "2028-09") == [137.9, 132.8, 144.4, 159.6, 127.5, 183.3]
    assert bn(C1, "2028-12") == [139.1, 133.9, 145.7, 161.0, 128.6, 184.9] and bn(TREND, "2028-12") == [145.0, 137.6, 151.4, 163.1, 133.7, 176.1]
    fb = pd.read_csv(P4X / "forward_balance.csv").query("method == 'hazards + C1'").set_index("month").balance / 1e9   # the interval sits on the frozen forecast
    assert np.allclose(f.loc[C1].forecast, fb.reindex(f.loc[C1].index))
    assert np.isclose(f.loc[(C1, "2028-12"), "p90"], fb["2028-12"] * i.loc[(C1, 24), "p90"])


def test_round4_scoring_rule_replayed():
    m = pd.read_csv(P4X / "r4_monitor.csv").set_index(["quantity", "method"])
    row = lambda q, k: [m.loc[(q, k), c] for c in ("outside_at_24", "outside_and_flagged_before_24", "outside_and_flagged_by_12", "flagged_but_inside_at_24", "median_first_flag_months")]
    assert row("balance", C1) == [4, 4, 1, 0, 15] and row("balance", TREND) == [4, 4, 1, 0, 16.5]
    assert row("balance", S1) == [2, 2, 0, 2, 16.5] and row("balance", "hazards + E1") == [7, 4, 1, 0, 18] and row("balance", "hazards + V2a") == [10, 3, 0, 1, 21]
    assert row("new-loan dollars", "C1") == [2, 2, 2, 0, 9] and row("new-loan dollars", "E1") == [2, 2, 2, 0, 6] and row("new-loan dollars", "S1") == [0, 0, 0, 3, 6]
    assert row("new-loan dollars", "K2") == [3, 2, 2, 0, 6] and row("new-loan dollars", "V2a") == [7, 4, 0, 0, 18]
    assert row("new-loan count", "E1") == [3, 2, 2, 0, 12] and row("new-loan average size", "K2") == [3, 2, 0, 1, 19.5]
    assert m.origins.eq(29).all()
    from mval.p4score import first_flag, inside
    q = pd.read_csv(P4X / "r4_book_quarterly.csv")                         # the balance rows of the replay, recomputed from the quarterly ratios
    q = q[(q.set != "2024-06, not scored before") & (q.method == C1)].pivot(index="origin", columns="months_ahead", values="ratio")
    flags = [first_flag(inside("balance", r.to_numpy())) for _, r in q.iterrows()]
    out = ~q[24].between(0.90, 1.10)
    assert sum(f is not None for f in flags) == 4 and all((f is not None) == o for f, o in zip(flags, out))
    assert np.median([3 * f for f in flags if f is not None]) == 15
    sc = pd.read_csv(P4X / "forward_scores.csv")
    assert len(sc) == 0 or (sc.scored_through >= "2026-12").all()


def test_round4_origin_2024_06():
    n = pd.read_csv(P4X / "r4_new_origin.csv")
    b = n[n.quantity == "balance"].pivot(index="method", columns="months_ahead", values="ratio")
    row = lambda m: [round(b.loc[m, h], 3) for h in (6, 12, 18, 24)]
    assert row("hazards + V2a") == [0.965, 0.927, 0.912, 0.892] and row("hazards + E1") == [0.974, 0.945, 0.936, 0.924]
    assert row(S1) == [0.980, 0.961, 0.967, 0.968] and row(C1) == [0.976, 0.952, 0.950, 0.944] and row(REC) == [0.990, 0.982, 0.977, 0.974]
    assert row(TREND) == [0.958, 0.936, 0.927, 0.918] and row(FLAT) == [0.945, 0.910, 0.889, 0.868]
    at24 = n[(n.quantity == "balance") & (n.months_ahead == 24)].set_index("method")
    assert round(at24.recorded.iloc[0] / 1e9, 1) == 128.3 and sorted(at24.index[~at24.inside]) == sorted(["hazards + V2a", FLAT])
    v = n[(n.months_ahead == 24) & (n.quantity != "balance")].set_index(["quantity", "method"]).ratio.round(2)
    assert [v[("new-loan dollars", k)] for k in ("V2a", "E1", "S1", "C1", "K2")] == [0.79, 0.87, 0.98, 0.92, 0.94]
    assert v[("new-loan count", "E1")] == 0.99 and v[("new-loan average size", "K2")] == 0.95
    j = json.loads((P4X / "r4_summary.json").read_text())["new_origin"]
    assert j["inside_back_test_p10_p90_C1"] and [k for k, f in j["first_flag"].items() if f is not None] == ["balance | hazards + V2a"]
    assert j["first_flag"]["balance | hazards + V2a"] == 8                 # the eighth quarterly release, 24 months
    i = pd.read_csv(P4X / "r4_interval.csv").set_index(["method", "months_ahead"])
    assert i.loc[(C1, 24), "p10"] <= 1 / b.loc[C1, 24] <= i.loc[(C1, 24), "p90"] and round(1 / b.loc[C1, 24], 3) == 1.059
    g = pd.read_csv(P4X / "r4_book_by_group.csv").query("origin == '2024-06'").set_index(["method", "group"]).ratio.round(2)
    assert [g[(C1, k)] for k in ("express", "preferred", "standard_other")] == [0.94, 0.93, 1.04]
    assert [g[(TREND, k)] for k in ("express", "preferred", "standard_other")] == [1.06, 0.91, 0.98]
    q = pd.read_csv(P4X / "r4_book_quarterly.csv")                         # 2024-06 is in none of the earlier tables
    assert "2024-06" not in set(pd.read_csv(P4X / "r3_book.csv").origin) and set(q[q.origin == "2024-06"].set) == {"2024-06, not scored before"}


def test_round4_new_lending_around_downturns():
    e = pd.read_csv(P4X / "r4_early_origins.csv")
    assert np.allclose(e.ratio, e.forecast / e.recorded) and e.origin.nunique() == 21
    r = e.pivot_table(index="origin", columns=["measure", "method", "horizon"], values="ratio").round(2)
    d, c = r[("dollars", "C1")], r[("count", "E1")]
    want = {"2006-12": (1.03, 1.15, 1.00, 1.23), "2007-06": (1.15, 1.42, 1.20, 1.59), "2007-12": (1.15, 1.27, 1.37, 1.54), "2008-06": (1.46, 1.26, 1.42, 1.27),
            "2008-12": (1.07, 0.92, 0.75, 0.63), "2009-03": (0.72, 0.62, 0.57, 0.49), "2009-09": (0.98, 0.81, 1.18, 1.20), "2019-06": (1.17, 1.00, 1.19, 1.13),
            "2019-12": (1.12, 0.86, 1.24, 1.04), "2020-06": (0.68, 0.65, 0.69, 0.66)}
    for o, w in want.items():
        assert (d.loc[o, 12], d.loc[o, 24], c.loc[o, 12], c.loc[o, 24]) == w, o
    early = [o for o in r.index if o < "2010"]
    assert len(early) == 12
    assert (d.loc[early, 12].idxmax(), d.loc[early, 12].max(), d.loc[early, 24].idxmax(), d.loc[early, 24].max()) == ("2008-06", 1.46, "2007-06", 1.42)
    assert (c.loc[early, 12].idxmax(), c.loc[early, 12].max(), c.loc[early, 24].idxmax(), c.loc[early, 24].max()) == ("2008-03", 1.57, "2007-09", 1.69)
    raw = e[(e.measure == "dollars") & (e.method == "C1") & (e.horizon == 24)].set_index("origin").ratio
    assert (round(1 / raw["2009-03"], 1), round(1 / raw["2020-06"], 1)) == (1.6, 1.5)       # recorded over forecast from the two troughs
    y19 = [o for o in r.index if o.startswith("2019")]
    assert (d.loc[y19, 12].min(), d.loc[y19, 12].max(), d.loc[y19, 24].min()) == (1.02, 1.17, 0.86)


def test_round4_state_panel_and_its_rule():
    p = pd.read_csv(P4X / "r4_panel.csv")
    same = p[p.term == "unemployment change, same quarter"].set_index(["quarter_effects", "clustered_by"])
    lag = p[p.term == "unemployment change, four quarters earlier"].set_index(["quarter_effects", "clustered_by"])
    r = lambda s, k: [round(s.loc[k, c], 3) for c in ("coef", "ci_low", "ci_high")]
    assert r(same, (False, "state")) == [-0.049, -0.058, -0.040] and r(same, (False, "state and quarter")) == [-0.049, -0.073, -0.025]
    assert r(same, (True, "state")) == [-0.052, -0.073, -0.031]
    assert [round(lag.loc[k, "coef"], 3) for k in ((False, "state"), (True, "state"))] == [0.026, -0.019]
    assert p.n.eq(3162).all() and p.states.eq(34).all() and p.quarters.eq(93).all()
    j = json.loads((P4X / "r4_stress.json").read_text())
    assert round(j["share_of_loans"], 3) == 0.800 and j["state_quarters_with_no_loan"] == 0 and j["panel_quarters"] == ["2002Q1", "2025Q1"] and len(j["states"]) == 34
    assert j["same_sign"] and j["both_intervals_exclude_zero"] and not j["adjusted_is_better"] and not j["elasticity_used_for_a_scenario_range"]
    assert j["total_mal"] == {"all": [0.1124, 0.1113], "downturn origins": [0.209, 0.2509]} and round(j["dm_p_total"], 2) == 0.97
    assert [round(x, 3) for x in j["state_mal"]["all"]] == [0.158, 0.157] and [round(x, 3) for x in j["state_mal"]["downturn origins"]] == [0.244, 0.277]
    o = pd.read_csv(P4X / "r4_panel_oos.csv").set_index("origin")
    assert len(o) == 18
    e = lambda c: np.abs(np.log(o[c]))
    assert (round(e("total_ratio_unadjusted").mean(), 4), round(e("total_ratio_adjusted").mean(), 4)) == (0.1124, 0.1113)
    dn = ["2007-12", "2008-12", "2019-12"]
    assert (round(e("total_ratio_unadjusted")[dn].mean(), 3), round(e("total_ratio_adjusted")[dn].mean(), 3)) == (0.209, 0.251)
    assert [(round(o.loc[k, "total_ratio_unadjusted"], 3), round(o.loc[k, "total_ratio_adjusted"], 3)) for k in dn] == [(1.386, 1.382), (0.927, 0.668), (1.252, 0.975)]
    assert (round(o.loc["2007-12", "coef"], 3), round(o.loc["2008-12", "coef"], 3)) == (-0.001, -0.117)
    u = pd.read_csv(P4X / "r4_state_unemployment.csv")
    assert list(u.columns[1:]) == j["states"] and u.quarter.iloc[-1] == "2025Q1" and u.shape[1] == 35


def test_round4_walk_of_the_frozen_forecast():
    w = pd.read_csv(P4X / "forward_walk.csv").set_index(["method", "item"]).amount / 1e9
    c = w[C1]
    items = ["balance 2026-09", "new lending, 2026-09 (part not yet recorded) to 2028-12", "payoffs", "charge-offs, at balance", "scheduled repayment", "balance 2028-12"]
    assert [round(c[k], 1) for k in items] == [128.4, 63.5, -29.3, -3.2, -20.3, 139.1]
    for m in (C1, "hazards + E1"):
        assert np.isclose(w[m][items[:5]].sum(), w[m]["balance 2028-12"], rtol=1e-12)
    fb = pd.read_csv(P4X / "forward_balance.csv").set_index(["method", "month"]).balance / 1e9      # the walk ends at the frozen balances
    assert np.isclose(c["balance 2028-12"], fb[(C1, "2028-12")], rtol=1e-9) and np.isclose(w["hazards + E1"]["balance 2028-12"], fb[("hazards + E1", "2028-12")], rtol=1e-9)
    fz = json.loads((P4X / "forward_frozen.json").read_text())
    assert np.isclose(c["balance 2026-09"] * 1e9, fz["balance_2026_09"]) and (round(fz["book_balance_2026_09"] / 1e9, 1), round((fz["balance_2026_09"] - fz["book_balance_2026_09"]) / 1e9, 1)) == (128.2, 0.2)
    assert (round(w["hazards + E1"][items[1]], 1), round(w["hazards + E1"]["balance 2028-12"], 1)) == (57.5, 133.5)
    assert round(w["hazards + E1"]["memo: charge-off dollars after severity"], 2) == 3.03


def test_round4_loss_dollars():
    d = pd.read_csv(P4X / "r4_loss_dollars.csv").set_index("origin")
    assert len(d) == 29 and int(d["carried forward"].notna().sum()) == 25
    def stat(col, sub):
        r = (sub[col] / sub.recorded)
        return (round(np.abs(np.log(r)).mean(), 3), round(r.mean(), 2), int(r.between(0.75, 1.25).sum()))
    assert stat("M1", d) == (0.722, 2.23, 6) and stat("M1v", d) == (0.413, 1.02, 14)
    s = d[d["carried forward"].notna()]
    assert stat("M1", s) == (0.808, 2.40, 3) and stat("M1v", s) == (0.458, 1.03, 10) and stat("carried forward", s) == (0.460, 1.20, 6)
    q = lambda col, sub: [round(x, 2) for x in np.quantile(sub.recorded / sub[col], [0.1, 0.5, 0.9])]
    assert q("M1v", d) == [0.58, 1.00, 2.38] and q("M1", d) == [0.17, 0.56, 1.55] and q("carried forward", s) == [0.45, 0.97, 1.95]
    worst = (d.recorded / d.M1v).loc[["2013-12", "2014-06", "2014-12"]].round(1)
    assert (worst.min(), worst.max()) == (2.8, 3.4) and d.recorded.idxmax() == "2014-06"
    assert np.allclose(d["carried forward"].dropna().to_numpy(), d.recorded.iloc[:25].to_numpy())           # the previous window: four half-years earlier
    p = pd.read_csv(P4 / "projection_summary.csv").query("scope == 'US' and volume == 'E1'").set_index(["scenario", "model"])
    co = lambda sc, m: round(p.loc[(sc, m), "co_9q"] / 1e9, 2)
    assert (co("baseline", "M1"), co("baseline", "M1v"), co("severe", "M1v")) == (3.03, 1.92, 2.71)
    lo, hi = np.quantile(d.recorded / d.M1v, [0.1, 0.9]) * p.loc[("baseline", "M1v"), "co_9q"] / 1e9
    assert (round(lo, 1), round(hi, 1)) == (1.1, 4.6)
    assert round((p.loc[("baseline", "M1v"), "balance_2028_12"] - p.loc[("baseline", "M1"), "balance_2028_12"]) / 1e9, 1) == 0.9


def test_round4_text_and_specification():
    spec = (ROOT / "docs" / "loan_book_followup_round4.md").read_text()
    assert "before any of it was run" in spec and "Part H" in spec and "No choice is changed by Part A" in spec
    doc = (ROOT / "docs" / "loan_book_size_validation.md").read_text()
    assert "### 7.6 Round 3: all origins in one table, counts and loan size, and a frozen forecast" in doc and "### 7.7 Round 4" in doc
    readme = (ROOT / "README.md").read_text()
    for s in ("$139.1bn", "25 of 29", "8 of 16", "$1.92bn"):
        assert s in readme, s
    fz = json.loads((P4X / "forward_frozen.json").read_text())
    for f, h in fz["sha256"].items():                                    # round 4 left the frozen tables as they were
        assert hashlib.sha256((P4X / f).read_bytes()).hexdigest() == h, f
    src = (ROOT / "scripts" / "78_p4x_forward.py").read_text()
    assert "--force" not in src




def test_trend_on_the_balance_definition_of_its_target():
    """§7.6 and §7.7: the trend and no-change benchmarks with every balance on the definition of the recorded target."""
    T2, F2 = "trend, target definition", "no change, target definition"
    d = pd.read_csv(P4X / "r4_trend_same_definition.csv").set_index("origin")
    new = d.loc["2024-06"]; d = d.drop("2024-06")
    assert len(d) == 29
    q = pd.read_csv(P4X / "r4_book_quarterly.csv").query("months_ahead == 24").pivot(index="origin", columns="method", values="ratio")
    for m in (TREND, FLAT, C1, S1):                                       # the published columns are the published ratios
        assert np.allclose(d[m], q[m].reindex(d.index), rtol=1e-9)
    assert np.allclose(d[FLAT], d.book_balance_T / d.recorded_bal24)
    assert np.allclose(d[F2], d.target_definition_balance_T / d.recorded_bal24) and (d[F2] > d[FLAT]).all()
    sh = d.loans_of_month_T_share
    assert (round(100 * sh.mean(), 1), round(100 * sh.min(), 1), round(100 * sh.max(), 1)) == (2.4, 1.5, 3.6)
    inside = lambda m: int(d[m].between(0.9, 1.1).sum())
    assert (inside(C1), inside(TREND), inside(T2), inside(FLAT), inside(F2)) == (25, 25, 25, 7, 8)
    assert (round(_mal(d[C1]), 3), round(_mal(d[TREND]), 3), round(_mal(d[T2]), 3), round(_mal(d[F2]), 3)) == (0.068, 0.063, 0.056, 0.135)
    assert (round(d[TREND].mean(), 3), round(d[T2].mean(), 3)) == (0.964, 0.987)
    assert d.index[~d[T2].between(0.9, 1.1)].tolist() == ["2009-12", "2010-06", "2018-06", "2021-12"]
    al = np.abs(np.log(d[[C1, S1, TREND, T2]]))
    assert (int((al[C1] < al[TREND]).sum()), int((al[C1] < al[T2]).sum()), int((al[T2] < al[C1]).sum())) == (17, 9, 20)
    sys.path.insert(0, str(ROOT / "src"))
    from mval.p4 import dm_hln
    assert round(dm_hln((al[C1] - al[T2]).to_numpy(), h=4)["p"], 2) == 0.17 and round(dm_hln((al[C1] - al[TREND]).to_numpy(), h=4)["p"], 2) == 0.50
    assert (round(new[TREND], 3), round(new[T2], 3), round(new[C1], 3)) == (0.918, 0.931, 0.944)
    j = json.loads((P4X / "r4_trend_same_definition.json").read_text())
    assert j["comparisons"][f"{C1} against {T2}"] == {"model_closer_at": 9, "benchmark_closer_at": 20, "dm_p_abs_log_h4": 0.174}
    g = pd.read_csv(P4X / "r4_trend_same_definition_by_group.csv"); g = g[g.origin != "2024-06"]
    row = lambda m: [(int(g[g.group == k][m].between(0.9, 1.1).sum()), round(_mal(g[g.group == k][m]), 3)) for k in ("express", "preferred", "standard_other")]
    assert row(T2) == [(17, 0.085), (25, 0.061), (19, 0.085)] and row(TREND) == [(17, 0.087), (22, 0.071), (21, 0.081)]
    assert row(C1) == [(21, 0.071), (25, 0.077), (24, 0.063)]
    tot = g.assign(v=g[T2] * g.recorded_bal24).groupby("origin")[["v", "recorded_bal24"]].sum()   # the groups add up to the US
    assert np.allclose(tot.v / tot.recorded_bal24, d[T2].reindex(tot.index), rtol=1e-9)
    fz = json.loads((P4X / "forward_frozen.json").read_text())           # the frozen tables are as they were
    for f, h in fz["sha256"].items():
        assert hashlib.sha256((P4X / f).read_bytes()).hexdigest() == h, f
    doc = (ROOT / "docs" / "loan_book_size_validation.md").read_text(); readme = (ROOT / "README.md").read_text()
    for x in ("closer of the two at 20 origins and C1 at 9", "| Trend in the group's balance, on the target's definition | 17, 0.085 | 25, 0.061 | 19, 0.085 |", "2.4% of the book balance"):
        assert x in doc, x
    for x in ("at 17, 25 and 19", "closer of the two at 20 of 29 origins (p = 0.17"):
        assert x in readme, x
