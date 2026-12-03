"""Loan-book study (2026-12-03): the trend and no-change benchmarks on the balance definition of their target.

The benchmarks of rounds 3 and 4 (scripts/76, 78, 79) start from the balance of the book at T: loans whose first
disbursement month is before T. The recorded balance they are scored against, at T+24, also counts the loans first
disbursed in month T+24 itself (the book at T, the loans of month T, and the new loans of T+1..T+24). So the trend
(book balance at T plus its change since T-24) and the no-change benchmark leave one month of new lending out of their
starting point, and that understates them by about one month of disbursements. This script measures each benchmark
both ways at the 29 origins of round 4 and at 2024-06, for the United States and by processing group: on the book
definition as published, and with every balance on the target's definition (balance at month t of all loans first
disbursed up to and including t, net of exits). The model forecasts are not affected: their starting pool holds both
the book at T and the loans of month T (scripts/72, 76, 79).

The published trend ratios and recorded balances in reports/p4x/r4_book_quarterly.csv and r4_book_by_group.csv must be
reproduced. Reads those tables and the loan table; refits nothing. Writes reports/p4x/r4_trend_same_definition.csv,
r4_trend_same_definition_by_group.csv and r4_trend_same_definition.json. No published table or frozen forecast is
changed.
"""
import sys, json; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import mi, month_label
from mval.p4 import PROCS, proc3, dm_hln
from mval.p4book import bal_at

R = REPORTS / "p4x"; H = 24
TREND, FLAT = "trend: book balance plus its 24-month change", "no change: book balance at T"
TREND_S, FLAT_S = "trend, target definition", "no change, target definition"
NEW = mi(2024, 6)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet")
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["proc3"] = proc3(loans.proc)
nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)


def balance(T, at, target_definition):
    """By group, the balance at `at` of the book at T (loans first disbursed before T), plus, on the target's
    definition, the loans first disbursed from T to `at`; net of exits."""
    book = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)]
    med = float(book.rate.median())
    a = pd.concat([book, loans[nv & (loans.disb_m >= T) & (loans.disb_m <= at)]]) if target_definition else book
    a = a.assign(rate_f=a.rate.fillna(med))
    v = np.where(a.exit_m.to_numpy() > at, bal_at(a, at), 0.0)
    return np.array([v[(a.proc3 == p).to_numpy()].sum() for p in PROCS])


bq = pd.read_csv(R / "r4_book_quarterly.csv"); bq = bq[bq.months_ahead == H]
bg = pd.read_csv(R / "r4_book_by_group.csv")
sets = bq.drop_duplicates("origin").set_index("origin")["set"]
us, grp = [], []
for lab in sets.index:
    y, m = int(lab[:4]), int(lab[5:]); T = mi(y, m)
    B_T, B_P = balance(T, T, False), balance(T - H, T - H, False)                 # book definition, as published
    A_T, A_P, A_F = balance(T, T, True), balance(T - H, T - H, True), balance(T, T + H, True)
    q = bq[bq.origin == lab].set_index("method")
    assert abs(A_F.sum() / q.act.iloc[0] - 1) < 1e-9, (lab, "recorded balance")
    assert abs((2 * B_T - B_P).sum() / A_F.sum() / q.loc[TREND, "ratio"] - 1) < 1e-9, (lab, "published trend")
    assert abs(B_T.sum() / A_F.sum() / q.loc[FLAT, "ratio"] - 1) < 1e-9, (lab, "published no-change")
    us.append({"origin": lab, "set": sets[lab], "recorded_bal24": A_F.sum(), "book_balance_T": B_T.sum(),
               "target_definition_balance_T": A_T.sum(), "loans_of_month_T_share": A_T.sum() / B_T.sum() - 1,
               TREND: (2 * B_T - B_P).sum() / A_F.sum(), TREND_S: (2 * A_T - A_P).sum() / A_F.sum(),
               FLAT: B_T.sum() / A_F.sum(), FLAT_S: A_T.sum() / A_F.sum(),
               "hazards + C1": q.loc["hazards + C1", "ratio"], "hazards + S1": q.loc["hazards + S1", "ratio"]})
    for g, p in enumerate(PROCS):
        qg = bg[(bg.origin == lab) & (bg.group == p)].set_index("method")
        assert abs(A_F[g] / qg.act_bal24.iloc[0] - 1) < 1e-9 and abs((2 * B_T[g] - B_P[g]) / A_F[g] / qg.loc[TREND, "ratio"] - 1) < 1e-9, (lab, p)
        grp.append({"origin": lab, "set": sets[lab], "group": p, "recorded_bal24": A_F[g], TREND: (2 * B_T[g] - B_P[g]) / A_F[g],
                    TREND_S: (2 * A_T[g] - A_P[g]) / A_F[g], FLAT: B_T[g] / A_F[g], FLAT_S: A_T[g] / A_F[g],
                    "hazards + C1": qg.loc["hazards + C1", "ratio"], "hazards + S1": qg.loc["hazards + S1", "ratio"]})
    print(lab, "done", flush=True)
us, grp = pd.DataFrame(us), pd.DataFrame(grp)
us.to_csv(R / "r4_trend_same_definition.csv", index=False); grp.to_csv(R / "r4_trend_same_definition_by_group.csv", index=False)

METHODS = ["hazards + C1", "hazards + S1", TREND, TREND_S, FLAT, FLAT_S]
d = us[us.origin != month_label(NEW)].set_index("origin"); al = np.abs(np.log(d[METHODS]))
assert len(d) == 29
stat = lambda x: {"within_0.90_1.10": int(x.between(0.9, 1.1).sum()), "mean_abs_log": round(float(np.abs(np.log(x)).mean()), 4),
                  "mean_ratio": round(float(x.mean()), 4), "min_ratio": round(float(x.min()), 4), "max_ratio": round(float(x.max()), 4)}
S = {"origins": 29,
     "loans_of_month_T_as_share_of_book_balance": {"mean": round(float(d.loans_of_month_T_share.mean()), 4),
                                                   "min": round(float(d.loans_of_month_T_share.min()), 4),
                                                   "max": round(float(d.loans_of_month_T_share.max()), 4)},
     "united_states": {m: stat(d[m]) for m in METHODS},
     "outside_band": {m: d.index[~d[m].between(0.9, 1.1)].tolist() for m in (TREND, TREND_S)}, "comparisons": {}}
for model in ("hazards + C1", "hazards + S1"):
    for t_ in (TREND, TREND_S):
        S["comparisons"][f"{model} against {t_}"] = {
            "model_closer_at": int((al[model] < al[t_]).sum()), "benchmark_closer_at": int((al[t_] < al[model]).sum()),
            "dm_p_abs_log_h4": round(float(dm_hln((al[model] - al[t_]).to_numpy(), h=4)["p"]), 3)}
g = grp[grp.origin != month_label(NEW)]
S["by_group"] = {p: {m: {k: v for k, v in stat(g[g.group == p][m]).items() if k in ("within_0.90_1.10", "mean_abs_log", "mean_ratio")}
                     for m in ("hazards + C1", "hazards + S1", TREND, TREND_S)} for p in PROCS}
n = us[us.origin == month_label(NEW)].iloc[0]
S["origin_2024_06"] = {m: round(float(n[m]), 4) for m in METHODS}
(R / "r4_trend_same_definition.json").write_text(json.dumps(S, indent=1))
pd.set_option("display.width", 250)
print(us[["origin", "loans_of_month_T_share"] + METHODS].round(4).to_string(index=False)); print(json.dumps(S, indent=1))
