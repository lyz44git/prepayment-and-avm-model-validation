"""Loan-book study, round 3, Parts C and D (docs/loan_book_followup_round3.md). No model is run; everything is read
from published tables in reports/p4.

Part C: 24-month charge-off dollars of the registered combination with the forecast and with the recorded new-loan
volume, and the share of recorded charge-off dollars that comes from loans made after the origin.
Part D: the 2028-12 balance of the registered projection with new lending scaled, beside the changes in new lending
recorded around 2008 and 2020; new-loan counts, dollars and average size by calendar year.

Writes reports/p4x/r3_chargeoff_parts.csv, r3_balance_sensitivity.csv, r3_volume_by_year.csv.
"""
import sys; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from _paths import REPORTS

P4 = REPORTS / "p4"; R = REPORTS / "p4x"
pd.set_option("display.width", 250)

# ---------------------------------------------------------------- Part C
b = pd.read_csv(P4 / "book.csv")
b = b[(b.scope == "US") & (b.model == "M1") & (b.macro == "realised")]
f = b[b.volume == "V2a"].set_index("origin"); r = b[b.volume == "recorded volume"].set_index("origin")
c = pd.DataFrame({
    "act_co24": f.act_co24, "act_co24_new": f.act_co24_new, "new_share_of_recorded": f.act_co24_new / f.act_co24,
    "pred_co24_forecast_volume": f.pred_co24, "pred_co24_recorded_volume": r.pred_co24,
    "pred_co24_book": f.pred_co24 - f.pred_co24_new, "pred_co24_new_forecast_volume": f.pred_co24_new,
    "ratio_forecast_volume": f.pred_co24 / f.act_co24, "ratio_recorded_volume": r.pred_co24 / r.act_co24,
    "volume_ratio": f.pred_new_volume / f.act_new_volume})
c["change_from_volume_error"] = c.pred_co24_forecast_volume / c.pred_co24_recorded_volume - 1
c["book_error"] = c.pred_co24_book - (c.act_co24 - c.act_co24_new)
c["new_loan_error"] = c.pred_co24_new_forecast_volume - c.act_co24_new
c["new_loan_share_of_abs_error"] = c.new_loan_error.abs() / (c.new_loan_error.abs() + c.book_error.abs())
c.to_csv(R / "r3_chargeoff_parts.csv")
MONEY = [k for k in c.columns if k.startswith(("act_co", "pred_co")) or k in ("book_error", "new_loan_error")]
print(c.assign(**{k: (c[k] / 1e6).round(0) for k in MONEY}).round(4).to_string())

# ---------------------------------------------------------------- Part D
s = pd.read_csv(P4 / "projection_summary.csv")
s = s[(s.scope == "US") & (s.scenario == "baseline") & (s.volume == "E1") & (s.model == "M1")].iloc[0]
new = s.balance_2028_12 * s.new_share_balance_2028_12; book = s.balance_2028_12 - new
rows = [{"new_lending_scale": k, "new_lending_27m": s.new_volume_9q * k, "balance_2028_12": book + k * new,
         "change_in_balance": (book + k * new) / s.balance_2028_12 - 1,
         "balance_2028_12_over_2026_09": (book + k * new) / s.balance_2026_09} for k in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)]
d = pd.DataFrame(rows)
d.to_csv(R / "r3_balance_sensitivity.csv", index=False)
print(d.round(4).to_string(index=False))

v = pd.read_csv(P4 / "volume_monthly.csv")
v["year"] = v.month.str[:4].astype(int)
last = v.month.max()
y = v.groupby("year").agg(months=("month", "count"), count=("count:US", "sum"), dollars=("dollars:US", "sum"))
y["average_size"] = y.dollars / y["count"]
for k in ("count", "dollars", "average_size"):
    y[f"{k}_change"] = y[k].pct_change()
y.loc[y.months < 12, [c_ for c_ in y.columns if c_.endswith("_change")]] = np.nan
y.to_csv(R / "r3_volume_by_year.csv")
print("last month in the table:", last)
print(y.round(3).to_string())
