"""Loan-book study, step 1: record the plan hash, build the monthly new-loan series and run the recording check.

Reads data_work/p3/loans.parquet (the loan table behind the published credit-loss tables) and, for the recording
check only, the public SBA 7(a) FOIA files in data_external/sba. Writes
  data_work/p4/volume_cells.parquet      27 cells x months, counts and gross approval (working table)
  reports/p4/plan_hash.json
  reports/p4/volume_monthly.csv          40 series x 2 measures, one row per month 2001-01..2026-09 (wide)
  reports/p4/recording_check.csv         completeness ratio by first-disbursement month from 2022-01
  reports/p4/recording_check.json        the last complete month under the plan's rule
Plan: docs/loan_book_plan.md.
"""
import sys, json; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
from _paths import WORK, REPORTS, duck
from mval.p3 import W1, mi, month_label, STATES51
from mval.p4 import check_plan, V0, CELLS, cell_of, node_names, summing_matrix

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"
R.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True)
sha = check_plan(ROOT, REPORTS, record=True)
print("plan sha256", sha)

# ---------------------------------------------------------------- monthly new-loan series by cell
loans = pd.read_parquet(WORK / "p3" / "loans.parquet")
v = loans[(loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
          & (loans.disb_m >= V0) & (loans.disb_m <= W1)].copy()
v["cell"] = cell_of(v.proc, v.state)
assert v.cell.notna().all()
months = np.arange(V0, W1 + 1)
cells = [f"{p}|{d}" for p, d in CELLS]
n = v.pivot_table(index="disb_m", columns="cell", values="loan_id", aggfunc="size").reindex(index=months, columns=cells).fillna(0)
d = v.pivot_table(index="disb_m", columns="cell", values="gross_approval", aggfunc="sum").reindex(index=months, columns=cells).fillna(0)
pd.concat({"count": n, "dollars": d}, axis=1).to_parquet(OUT / "volume_cells.parquet")
S = summing_matrix(); names = node_names()
wide = pd.DataFrame({"month": [month_label(m) for m in months]})
for meas, Y in (("count", n), ("dollars", d)):
    full = (S @ Y.to_numpy().T).T
    for j, nm in enumerate(names):
        wide[f"{meas}:{nm}"] = full[:, j]
wide.to_csv(R / "volume_monthly.csv", index=False)
print("new loans", len(v), "| months", len(months), "| loans dropped as disbursed >12 months before approval:",
      int(((loans.disb_m < loans.approval_m - 12) & (loans.disb_m >= V0)).sum()))

# ---------------------------------------------------------------- recording check (raw files, same filters as the loan table)
con = duck(threads=24, mem="120GB")
states = ",".join(f"'{s}'" for s in STATES51)
con.execute(f"""
CREATE TABLE a AS
SELECT trim(LoanStatus) AS st,
  (year(try_cast(ApprovalDate AS DATE)) - 2000) * 12 + month(try_cast(ApprovalDate AS DATE)) - 1 AS am,
  (year(try_cast(FirstDisbursementDate AS DATE)) - 2000) * 12 + month(try_cast(FirstDisbursementDate AS DATE)) - 1 AS dm
FROM (SELECT DISTINCT * FROM read_csv('data_external/sba/FOIA_7a_FY*_asof_260930.csv', all_varchar=true, header=true, union_by_name=true))
WHERE RevolverStatus = 'N' AND try_cast(TermInMonths AS DOUBLE) >= 6 AND try_cast(GrossApproval AS DOUBLE) > 0
  AND ProjectState IN ({states}) AND trim(LoanStatus) <> 'CANCLD' AND try_cast(ApprovalDate AS DATE) IS NOT NULL
""")
a = con.execute("SELECT st, am, dm FROM a").df()
print("approved, not cancelled:", len(a), "| status counts:", a.st.value_counts().to_dict())
ref = a[(a.am >= mi(2015, 1)) & (a.am <= mi(2019, 12))]
lag = (ref.dm - ref.am).dropna().astype(int)
P = lag.value_counts().sort_index() / len(ref)                  # share of approved loans first disbursed k months later
N = a.groupby("am").size()
rec = a.dropna(subset=["dm"]).groupby("dm").size()
rows = []
for m in range(mi(2022, 1), W1 + 1):
    exp = sum(N.get(m - k, 0) * p for k, p in P.items())
    rows.append({"month": month_label(m), "m": m, "recorded": int(rec.get(m, 0)), "expected": exp,
                 "ratio": rec.get(m, 0) / exp})
chk = pd.DataFrame(rows)
last = W1
s = chk[chk.m >= mi(2024, 1)].reset_index(drop=True)
for i in range(len(s) - 1):
    if s.ratio[i] < 0.97 and s.ratio[i + 1] < 0.97:
        last = int(s.m[i]) - 1
        break
# Deviation D1: the plan's rule fires on noise (2022-2023, complete by any reading, has 9 of 24 months below 0.97).
# Same rule on the ratio of 3-month totals ending in each month, threshold = mean - 2 sd of that ratio over
# 2022-03..2023-12 (set from the reference period only); a final month below the threshold counts as a run.
chk["ratio_3m"] = chk.recorded.rolling(3).sum() / chk.expected.rolling(3).sum()
refr = chk[(chk.m >= mi(2022, 3)) & (chk.m <= mi(2023, 12))].ratio_3m
thr = float(refr.mean() - 2 * refr.std())
last_d1 = W1
s3 = chk[chk.m >= mi(2024, 1)].reset_index(drop=True)
for i in range(len(s3)):
    if s3.ratio_3m[i] < thr and (i == len(s3) - 1 or s3.ratio_3m[i + 1] < thr):
        last_d1 = int(s3.m[i]) - 1
        break
chk.drop(columns="m").to_csv(R / "recording_check.csv", index=False)
out = {"rule_plan": "month before the first run of two consecutive months from 2024-01 with recorded / expected < 0.97",
       "last_complete_month_plan_rule": month_label(last),
       "plan_rule_noise_2022_2023": {"months_below_0.97": int((chk[chk.m < mi(2024, 1)].ratio < 0.97).sum()), "of": 24,
                                     "sd_monthly_ratio": float(chk[chk.m < mi(2024, 1)].ratio.std())},
       "rule_d1": "same, on the 3-month ratio, threshold mean - 2 sd over 2022-03..2023-12; a final month below counts",
       "threshold_d1": thr,
       "last_complete_month": month_label(last_d1), "last_complete_m": last_d1,
       "lag_reference": "loans approved 2015-01..2019-12", "share_disbursed_in_reference": float(P.sum()),
       "lag_quantiles_months": {str(q): float(lag.quantile(q)) for q in (0.5, 0.9, 0.95, 0.99)}}
(R / "recording_check.json").write_text(json.dumps(out, indent=1))
print(chk.assign(ratio=chk.ratio.round(3), expected=chk.expected.round(0)).drop(columns="m").tail(16).to_string(index=False))
print(json.dumps(out, indent=1))
