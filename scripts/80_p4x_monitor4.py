"""Loan-book study, round 4, Parts A to D and H (docs/loan_book_followup_round4.md), from the tables of script 79 and
tables already published. No model is run. Nothing in reports/p4 and no frozen number is changed.

A  summary of the balance at T+24 with S1 added, the mean ratio, and by processing group
B  an interval for the balance from the back-test, a check of it on later origins, and the frozen forecast with it
C  the scoring rule frozen in round 3 replayed at the 29 origins
D  the origin 2024-06
H  24-month charge-off dollars of the book: two hazards and the previous window's recorded figure

Writes reports/p4x/r4_book_summary.csv, r4_group_summary.csv, r4_interval.csv, r4_interval_check.csv,
r4_forward_interval.csv, r4_monitor.csv, r4_new_origin.csv, r4_loss_dollars.csv, r4_summary.json.
"""
import sys, json; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from _paths import REPORTS
from mval.p3 import mi, month_label
from mval.p4 import dm_hln
from mval.p4score import BANDS, inside, first_flag

R = REPORTS / "p4x"; H = 24
NEW = "2024-06"; TREND, FLAT = "trend: book balance plus its 24-month change", "no change: book balance at T"
pd.set_option("display.width", 250)
mal = lambda x: float(np.abs(np.log(x)).mean())
m_of = lambda s: mi(int(s[:4]), int(s[5:]))
bq = pd.read_csv(R / "r4_book_quarterly.csv"); bg = pd.read_csv(R / "r4_book_by_group.csv"); vq = pd.read_csv(R / "r4_volume_quarterly.csv")
old, oldg, oldv = bq[bq.origin != NEW], bg[bg.origin != NEW], vq[vq.origin != NEW]
assert old.origin.nunique() == 29
ORDER = [f"hazards + {k}" for k in ("V2a", "E1", "S1", "C1", "recorded volume")] + [TREND, FLAT]
S = {}

# ---------------------------------------------------------------- A
b24 = old[old.months_ahead == H]
rows = []
for st, d in list(b24.groupby("set")) + [("all 29", b24)]:
    for m in ORDER:
        x = d[d.method == m].ratio
        rows.append({"set": st, "method": m, "origins": len(x), "within": int(x.between(0.90, 1.10).sum()), "mean_abs_log": mal(x),
                     "mean_ratio": x.mean(), "min_ratio": x.min(), "max_ratio": x.max()})
summ = pd.DataFrame(rows); summ.to_csv(R / "r4_book_summary.csv", index=False)
print(summ[summ.set == "all 29"].round(3).to_string())
t = b24.pivot(index="origin", columns="method", values="ratio")
al = lambda m: np.abs(np.log(t[m]))
S["S1_against_C1"] = {"S1_closer_at": int((al("hazards + S1") < al("hazards + C1")).sum()), "dm_p": round(dm_hln((al("hazards + S1") - al("hazards + C1")).to_numpy(), h=4)["p"], 3)}
S["S1_against_trend"] = {"S1_closer_at": int((al("hazards + S1") < al(TREND)).sum()), "dm_p": round(dm_hln((al("hazards + S1") - al(TREND)).to_numpy(), h=4)["p"], 3)}
S["outside_band"] = {m: sorted(t.index[~t[m].between(0.90, 1.10)]) for m in ("hazards + S1", "hazards + C1", TREND)}
g = oldg.groupby(["method", "group"]).ratio.agg(within=lambda x: int(x.between(0.90, 1.10).sum()), mean_abs_log=mal, mean_ratio="mean").reset_index()
g["share_of_recorded_balance"] = g.group.map(oldg[oldg.method == FLAT].groupby("group").act_bal24.sum() / oldg[oldg.method == FLAT].act_bal24.sum())
g.to_csv(R / "r4_group_summary.csv", index=False)
print(g.pivot(index="method", columns="group", values="within").reindex(ORDER).to_string())
print(g.pivot(index="method", columns="group", values="mean_abs_log").reindex(ORDER).round(3).to_string())

# ---------------------------------------------------------------- B
rows = []
for m in ("hazards + C1", "hazards + S1", TREND):
    for q, d in old[old.method == m].groupby("months_ahead"):
        x = 1 / d.ratio                                                   # recorded / forecast
        rows.append({"method": m, "months_ahead": q, "p10": x.quantile(0.10), "p50": x.quantile(0.50), "p90": x.quantile(0.90), "min": x.min(), "max": x.max(),
                     "inside_p10_p90": int(x.between(x.quantile(0.10), x.quantile(0.90)).sum())})
iv = pd.DataFrame(rows); iv.to_csv(R / "r4_interval.csv", index=False)
print(iv[iv.months_ahead.isin([12, 24])].round(3).to_string())
rows = []
for m in ("hazards + C1", TREND):
    x = (1 / b24[b24.method == m].set_index("origin").ratio).sort_index()
    for o in x.index:
        T = m_of(o)
        past = x[[p for p in x.index if m_of(p) + H <= T]]               # windows closed by T
        if T < mi(2016, 6):
            continue
        lo, hi = past.quantile(0.10), past.quantile(0.90)
        rows.append({"method": m, "origin": o, "closed_windows": len(past), "low": lo, "high": hi, "recorded_over_forecast": x[o], "inside": bool(lo <= x[o] <= hi)})
ck = pd.DataFrame(rows); ck.to_csv(R / "r4_interval_check.csv", index=False)
S["interval_check"] = {m: {"origins": int(len(d)), "inside": int(d.inside.sum()), "above": int((d.recorded_over_forecast > d.high).sum()), "below": int((d.recorded_over_forecast < d.low).sum())}
                       for m, d in ck.groupby("method")}
print(S["interval_check"])
fb = pd.read_csv(R / "forward_balance.csv")
rows = []
for m, fm in (("hazards + C1", "hazards + C1"), (TREND, "trend: book balance plus its 24-month change, pro rata")):
    q = iv[iv.method == m].set_index("months_ahead")
    for _, r in fb[fb.method == fm].iterrows():
        k = q.loc[min(int(r.months_ahead), H)]
        rows.append({"month": r.month, "months_ahead": int(r.months_ahead), "method": m, "forecast": r.balance, "p10": r.balance * k.p10, "p50": r.balance * k.p50,
                     "p90": r.balance * k.p90, "min": r.balance * k["min"], "max": r.balance * k["max"]})
fi = pd.DataFrame(rows); fi.to_csv(R / "r4_forward_interval.csv", index=False)
print(fi[fi.month.isin(["2027-09", "2028-09", "2028-12"])].assign(**{c: lambda d, c=c: (d[c] / 1e9).round(1) for c in ("forecast", "p10", "p50", "p90", "min", "max")}).to_string())

# ---------------------------------------------------------------- C
def replay(d, quantity, label):
    rows = []
    for (o, m), x in d.groupby(["origin", "method"]):
        x = x.sort_values("months_ahead"); ins = inside(quantity, x.ratio)
        f = first_flag(ins)
        rows.append({"quantity": label, "method": m, "origin": o, "first_flag": f, "outside_at_24": bool(not ins[-1])})
    return pd.DataFrame(rows)

parts = [replay(old[old.method.isin([f"hazards + {k}" for k in ("V2a", "E1", "S1", "C1")] + [TREND])], "balance", "balance")]
for qn in ("dollars", "count", "average size"):
    parts.append(replay(oldv[oldv.quantity == qn], qn, f"new-loan {qn}"))
rp = pd.concat(parts, ignore_index=True)
mon = rp.groupby(["quantity", "method"]).apply(lambda d: pd.Series({
    "origins": len(d), "outside_at_24": int(d.outside_at_24.sum()), "flagged": int(d.first_flag.notna().sum()),
    "flagged_by_12_months": int((d.first_flag <= 4).sum()),
    "outside_and_flagged_before_24": int((d.outside_at_24 & (d.first_flag <= 7)).sum()),
    "outside_and_flagged_by_12": int((d.outside_at_24 & (d.first_flag <= 4)).sum()),
    "flagged_but_inside_at_24": int((~d.outside_at_24 & d.first_flag.notna()).sum()),
    "median_first_flag_months": float(3 * d.first_flag.median()) if d.first_flag.notna().any() else np.nan}), include_groups=False).reset_index()
mon.to_csv(R / "r4_monitor.csv", index=False)
print(mon.to_string())

# ---------------------------------------------------------------- D
n24 = bq[(bq.origin == NEW) & (bq.months_ahead == H)].set_index("method")
nv = vq[(vq.origin == NEW)]
rows = [{"quantity": "balance", "method": m, "months_ahead": int(r.months_ahead), "forecast": r.pred, "recorded": r.act, "ratio": r.ratio}
        for m, r in bq[bq.origin == NEW].set_index("method").iterrows()]
rows += [{"quantity": f"new-loan {r.quantity}", "method": r.method, "months_ahead": int(r.months_ahead), "forecast": r.forecast, "recorded": r.recorded, "ratio": r.ratio}
         for _, r in nv.iterrows()]
no = pd.DataFrame(rows)
no["inside"] = [bool(inside("balance" if r.quantity == "balance" else r.quantity.replace("new-loan ", ""), r.ratio)) for _, r in no.iterrows()]
no.to_csv(R / "r4_new_origin.csv", index=False)
print(no[no.months_ahead == H].round(3).to_string())
print(no[no.quantity == "balance"].pivot(index="months_ahead", columns="method", values="ratio").round(3).to_string())
ng = bg[bg.origin == NEW].pivot(index="method", columns="group", values="ratio").reindex(ORDER)
print(ng.round(3).to_string())
S["new_origin"] = {"balance_ratio_24": {m: round(float(n24.loc[m, "ratio"]), 4) for m in ORDER},
                   "recorded_balance_bn": round(float(n24.act.iloc[0]) / 1e9, 2),
                   "first_flag": {f"{r.quantity} | {r.method}": r.first_flag for _, r in pd.concat(
                       [replay(bq[(bq.origin == NEW) & bq.method.isin([f"hazards + {k}" for k in ("V2a", "E1", "S1", "C1")] + [TREND])], "balance", "balance")] +
                       [replay(nv[nv.quantity == qn], qn, f"new-loan {qn}") for qn in ("dollars", "count", "average size")]).replace({np.nan: None}).iterrows()}}
x = (1 / b24[b24.method == "hazards + C1"].ratio)
S["new_origin"]["inside_back_test_p10_p90_C1"] = bool(x.quantile(0.10) <= 1 / n24.loc["hazards + C1", "ratio"] <= x.quantile(0.90))

# ---------------------------------------------------------------- H
ro = pd.concat([pd.read_csv(R / "r2_runoff_dev.csv"), pd.read_csv(R / "r2_runoff_check.csv")])
ro = ro[(ro.payoff == "B") & ro.chargeoff.isin(["M1", "M1v"])]
act = ro.drop_duplicates("origin").set_index("origin").act_chargeoff_dollars
pred = ro.pivot(index="origin", columns="chargeoff", values="pred_chargeoff_dollars")
assert len(act) == 29
ld = pd.DataFrame({"recorded": act, "M1": pred.M1, "M1v": pred.M1v})
ld["carried forward"] = [act.get(month_label(m_of(o) - H), np.nan) for o in ld.index]
ld = ld.sort_index(); ld.to_csv(R / "r4_loss_dollars.csv")
common = ld.dropna()
S["loss_dollars_24m"] = {"origins_all": len(ld), "origins_with_a_previous_window": len(common)}
for name, d in (("all 29", ld), ("origins with a previous window", common)):
    S["loss_dollars_24m"][name] = {}
    for m in ("M1", "M1v", "carried forward"):
        x = (d[m] / d.recorded).dropna()
        if len(x) != len(d):
            continue
        y = 1 / x
        S["loss_dollars_24m"][name][m] = {"mean_abs_log": round(mal(x), 3), "mean_ratio": round(float(x.mean()), 3), "median_ratio": round(float(x.median()), 3),
                                          "within_0.75_1.25": int(x.between(0.75, 1.25).sum()),
                                          "recorded_over_forecast_p10_p50_p90": [round(float(y.quantile(k)), 3) for k in (0.1, 0.5, 0.9)]}
print(json.dumps(S["loss_dollars_24m"], indent=1))
print((ld / 1e9).round(2).to_string())
(R / "r4_summary.json").write_text(json.dumps(S, indent=1, default=str))
print(json.dumps({k: v for k, v in S.items() if k != "loss_dollars_24m"}, indent=1, default=str))
