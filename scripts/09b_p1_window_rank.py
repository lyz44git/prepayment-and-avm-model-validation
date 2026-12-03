"""Prepayment study check (2026-12-03): rank of the logit design in the two stability windows of scripts/09, and the later
window refitted with a full-rank design.

The stability row "2023-07..2024-06 only" covers twelve calendar months, one of each month of the year. The design has
a constant, eleven month-of-year indicators, the national mortgage rate (pmms) and its three-month change (pmms_chg3).
Both rate terms take one value per calendar month, so in this window they are exact linear combinations of the
constant and the month indicators and the design is short of full rank by two. LogitDesign.fit drops only
zero-variance and duplicated columns, and the fit then falls back on a generalised inverse. In a twelve-month window
the month indicators are month fixed effects and absorb any national series, so the full-rank version of the same
design leaves the two rate terms out. This script reports the rank of each window's design, reproduces the published
row, and refits the later window without the two rate terms. Same case-control draw (seed 0, all events plus 10% of
non-events) and county-clustered standard errors as 09.
Writes reports/p1/r7_stability_window_rank.csv. No published table is changed.
"""
import sys, time, functools; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from _paths import WORK, REPORTS
from mval import p1
import numpy as np, pandas as pd, statsmodels.api as sm
print = functools.partial(print, flush=True)
t0 = time.time(); OUT = REPORTS / "p1"; Q = 0.10
cols = ["t", "split", "state", "fips5", "y_sale", "y_new_lien", "tenure_m", "gap", "pmms", "pmms_chg3", "log_appr", "est_ltv",
        "moy"] + p1.STATIC
P = pd.read_parquet(WORK / "p1" / "panel.parquet", columns=cols)
tr = P[P.split == "train"]; del P
WINDOWS = {"all training months 2022-05..2024-06": tr,
           "stability: 2022-05..2023-06 only": tr[tr.t <= p1.T0 + 13],
           "stability: 2023-07..2024-06 only": tr[tr.t > p1.T0 + 13]}
pub = pd.read_csv(OUT / "sensitivity_lockin.csv").set_index(["spec", "cause"])


def cc_fit(d, ycol, columns, seed=0):
    """As cc_fit in 09, with the design columns given."""
    y = d[ycol].to_numpy(); keep = (y == 1) | (np.random.default_rng(seed).random(len(y)) < Q)
    des = p1.LogitDesign().fit(d); des.columns = [c for c in des.columns if c in columns]
    X = sm.add_constant(des.transform(d.loc[d.index[keep]]).astype(np.float64), has_constant="add")
    r = sm.GLM(y[keep], X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(d.fips5.to_numpy()[keep])[0]}, maxiter=100)
    return r, X


rows = []
for label, d in WINDOWS.items():
    full = p1.LogitDesign().fit(d).columns
    if label.startswith("all"):                         # rank only; the published baseline is the fit of scripts/08
        X = sm.add_constant(p1.LogitDesign().fit(d).transform(d.sample(400_000, random_state=0)).astype(np.float64), has_constant="add")
        rows.append({"window": label, "design": "as published", "cause": "both", "months": int(d.t.nunique()),
                     "columns": X.shape[1], "rank": int(np.linalg.matrix_rank(X.to_numpy()))})
        continue
    variants = [("as published", full)]
    if label.startswith("stability: 2023-07"):
        variants.append(("without pmms and pmms_chg3 (full rank)", [c for c in full if c not in ("pmms", "pmms_chg3")]))
    for c in ["sale", "new_lien"]:
        for vname, columns in variants:
            r, X = cc_fit(d, f"y_{c}", columns)
            row = {"window": label, "design": vname, "cause": c, "months": int(d.t.nunique()), "columns": X.shape[1],
                   "rank": int(np.linalg.matrix_rank(X.to_numpy())), "gap_pos": float(r.params["gap_pos"]),
                   "se": float(r.bse["gap_pos"]), "odds_ratio": float(np.exp(r.params["gap_pos"])),
                   "log_appr": float(r.params["log_appr"]), "se_log_appr": float(r.bse["log_appr"]), "n_cc_rows": int(r.nobs)}
            if vname == "as published":
                p_ = pub.loc[(label, c)]
                row["published_gap_pos"] = float(p_.gap_pos); row["published_se"] = float(p_.se)
            rows.append(row)
            print(label, "|", vname, "|", c, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                                               if k not in ("window", "design", "cause")}, f"({time.time() - t0:.0f}s)")
out = pd.DataFrame(rows)
out.to_csv(OUT / "r7_stability_window_rank.csv", index=False)
pd.set_option("display.width", 250); print(out.round(5).to_string(index=False)); print(f"total {time.time() - t0:.0f}s")
