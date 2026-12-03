"""Loan-book study, round 4, Part E (docs/loan_book_followup_round4.md): scores the forecast frozen on 2026-12-02 against
the SBA file now in the working tables (rebuilt by scripts 40 and 60 from a later release).

For each quarter-end from 2026-12 that is a complete month under deviation D1 and has not been scored: cumulative
new-loan dollars since 2026-09 for E1, C1 and K2, cumulative counts and the average size for K2, and the balance for
each frozen method. Rows are appended to reports/p4x/forward_scores.csv; no frozen number is read for writing. Before
scoring, the same functions must reproduce the recorded side of the back-test at 2024-06 (script 79).
Usage: python scripts/81_p4x_score.py --release 2027-03-31
"""
import sys, json, hashlib, argparse; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import mi, month_label
from mval.p4score import BANDS, inside, first_flag, recorded_volume, recorded_balance

R = REPORTS / "p4x"
ap = argparse.ArgumentParser(); ap.add_argument("--release", default=None); a = ap.parse_args()
fz = json.loads((R / "forward_frozen.json").read_text())
for f, h in fz["sha256"].items():
    assert hashlib.sha256((R / f).read_bytes()).hexdigest() == h, f"{f} is not the frozen file"
m_of = lambda s: mi(int(s[:4]), int(s[5:7]))
ORIGIN, BOOK_AT = m_of(fz["volume_origin"]), m_of(fz["book_at"])
last = json.loads((REPORTS / "p4" / "recording_check.json").read_text())["last_complete_m"]
loans = pd.read_parquet(WORK / "p3" / "loans.parquet")
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
vc = pd.read_parquet(WORK / "p4" / "volume_cells.parquet")

# the scoring functions against the recorded side of the back-test at 2024-06
T = mi(2024, 6)
bq = pd.read_csv(R / "r4_book_quarterly.csv"); vq = pd.read_csv(R / "r4_volume_quarterly.csv")
for q in (3, 12, 24):
    ref = bq[(bq.origin == "2024-06") & (bq.months_ahead == q)].act.iloc[0]
    assert abs(recorded_balance(loans, T, T + q) / ref - 1) < 1e-9, ("balance", q)
    d, c = recorded_volume(vc, T, T + q)
    rv = vq[(vq.origin == "2024-06") & (vq.months_ahead == q)].set_index(["quantity", "method"]).recorded
    assert abs(d / rv[("dollars", "C1")] - 1) < 1e-9 and abs(c / rv[("count", "E1")] - 1) < 1e-9, ("volume", q)
print("scoring functions reproduce the recorded side of the back-test at 2024-06")

sc = pd.read_csv(R / "forward_scores.csv")
fv = pd.read_csv(R / "forward_volume.csv").query("scope == 'US'"); fb = pd.read_csv(R / "forward_balance.csv")
due = [m for m in fb.month.unique() if m_of(m) <= last and m not in set(sc.scored_through)]
if not due:
    print(f"last complete month {month_label(last)}: no quarter-end after {fz['book_at']} to score; nothing written")
    raise SystemExit(0)
assert a.release, "give the date of the SBA file with --release"
rows = []
for m in due:
    q = m_of(m)
    d, c = recorded_volume(vc, ORIGIN, q)
    f = fv[fv.month <= m].groupby("method")[["dollars", "count"]].sum()
    items = [("dollars", k, f.loc[k, "dollars"], d) for k in ("E1", "C1", "K2")]
    items += [("count", "K2", f.loc["K2", "count"], c), ("average size", "K2", f.loc["K2", "dollars"] / f.loc["K2", "count"], d / c)]
    rb = recorded_balance(loans, BOOK_AT, q)
    items += [("balance", r.method, r.balance, rb) for _, r in fb[fb.month == m].iterrows()]
    for quantity, method, fc, rec in items:
        lo, hi = BANDS[quantity]
        rows.append({"release": a.release, "scored_through": m, "quantity": quantity, "scope": "US", "method": method, "forecast": fc, "recorded": rec,
                     "ratio": fc / rec, "band_low": lo, "band_high": hi, "inside": bool(inside(quantity, fc / rec))})
new = pd.DataFrame(rows)
pd.concat([sc, new], ignore_index=True).to_csv(R / "forward_scores.csv", index=False)
print(new.round(4).to_string())
allsc = pd.concat([sc, new], ignore_index=True)
for (quantity, method), g in allsc.groupby(["quantity", "method"]):
    k = first_flag(g.sort_values("scored_through").inside.astype(bool).tolist())
    if k:
        print(f"REFIT DUE: {quantity}, {method}: outside its band at two releases in a row (from release {k})")
