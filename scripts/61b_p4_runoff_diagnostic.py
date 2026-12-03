"""Loan-book study, Part 1 diagnostic (not in the plan; descriptive only): where do the exit-dollar misses come from?

For M1 with the realised macro path, forecast and recorded 24-month payoff exits by the loan's months to scheduled
maturity at T, in counts and in balance dollars. The payoff hazard has no term-based feature (the recorded term is
revised after default, credit-loss finding L1), so it cannot tell a loan about to mature from one with years left.
Writes reports/p4/runoff_by_maturity.csv.
"""
import sys, json, pickle; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import ORIGINS, W1, macro_quarterly, macro_monthly, month_label
from mval.p4 import check_plan
from mval.p4book import Projector, bal_at

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"
check_plan(ROOT, REPORTS)
L = json.loads((REPORTS / "p3" / "champion.json").read_text())["lag_months"]
PJ = Projector(macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400), L)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans = loans[loans.in_window].copy(); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
BANDS = [-10**6, 0, 12, 36, 84, 10**6]; LABELS = ["past maturity", "1-12", "13-36", "37-84", "over 84"]
rows = []
for T in ORIGINS:
    models = pickle.load(open(OUT / f"models_T{T}.pkl", "rb"))
    book = loans[(np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    book["rate_f"] = book.rate.fillna(book.rate.median())
    o = PJ.run(book, T + 1, T + 24, models, names=("M1",), snaps=(T + 24,))["M1"]["snap"][T + 24]
    book["band"] = pd.cut(book.term - (T - book.disb_m), BANDS, labels=LABELS, right=True)
    e = book.exit_m.to_numpy(); pif = (book.status == "pif").to_numpy() & (e <= T + 24)
    book["pred_n"] = (1 - o["surv"]) - o["co_n"]                           # expected payoffs = exits - charge-offs
    book["pred_d"] = o["exit_pif_d"]
    book["act_n"] = pif.astype(float); book["act_d"] = np.where(pif, bal_at(book, e - 1), 0.0)
    book["bal_T"] = bal_at(book, T)
    g = book.groupby("band", observed=False).agg(loans=("loan_id", "size"), balance_T=("bal_T", "sum"), pred_payoffs=("pred_n", "sum"),
                                                 act_payoffs=("act_n", "sum"), pred_payoff_dollars=("pred_d", "sum"),
                                                 act_payoff_dollars=("act_d", "sum")).reset_index()
    g.insert(0, "origin", month_label(T))
    rows.append(g)
    print(month_label(T), "done", flush=True)
d = pd.concat(rows)
d["count_ratio"] = d.pred_payoffs / d.act_payoffs; d["dollar_ratio"] = d.pred_payoff_dollars / d.act_payoff_dollars
d.to_csv(R / "runoff_by_maturity.csv", index=False)
print(d.round(3).to_string(index=False))
