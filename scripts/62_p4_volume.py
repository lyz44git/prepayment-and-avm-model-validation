"""Loan-book study, Part 2: new-loan volume forecasts by processing group and census division (plan, Part 2).

40 series (US, 3 processing groups, 9 divisions, 27 cells) x 2 measures (count, gross approval), modelled on
log(1 + monthly value) over 2001-01..T. Methods: N1 seasonal naive, N2 mean of the last 12 months, E1 AutoETS,
V2 regression with SARIMA(1,0,0)(0,1,1)12 errors on the four macro terms, (a) realised macro, (b) held at T.
Origins: 57 quarter-ends 2009-12..2023-12, horizons 1..24. Forecasts are returned to levels as exp(f) - 1 and
reconciled bottom-up and with MinT-shrink (in-sample one-step errors in levels over the 60 months to T).

Writes reports/p4/volume_scores.csv, volume_us_by_origin.csv, volume_dec_origins.csv, volume_rmsse.csv,
volume_rules.json, volume_fit_log.csv; data_work/p4/volume_forecasts.pkl (all forecasts, for Part 3).
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, pickle, time, warnings; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import W1, macro_quarterly, macro_monthly, month_label
from mval.p4 import (check_plan, V0, ORIGINS_Q, ORIGINS_DEC, node_names, summing_matrix, g_bottom_up, g_mint,
                     shrink_cov, reconcile, dm_hln, PROCS)

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"
check_plan(ROOT, REPORTS)
LAST = json.loads((R / "recording_check.json").read_text())["last_complete_m"]
H = 24; NRES = 60
METHODS = ["N1", "N2", "E1", "V2a", "V2b"]
MACRO = ["dur4", "bbb_spread", "prime", "dprime4"]
S = summing_matrix(); NAMES = node_names(); NN = len(NAMES)
vc = pd.read_parquet(OUT / "volume_cells.parquet")
Y = {meas: (S @ vc[meas].to_numpy().T) for meas in ("count", "dollars")}      # 40 x months, months V0..W1
MONTHS = np.arange(V0, W1 + 1)
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
EX = mm[MACRO].reindex(np.arange(V0, W1 + 400)).to_numpy()                       # row k = month V0 + k


def fit_one(task):
    from statsforecast.models import AutoETS
    import statsmodels.api as sm
    T, meas, j = task
    n = T - V0 + 1
    y = Y[meas][j, :n]
    z = np.log1p(y)
    fc = {}; res = {}; logrow = {"origin": T, "measure": meas, "node": NAMES[j]}
    # N1, N2
    fc["N1"] = np.array([y[n - 12 + (k % 12)] for k in range(H)])
    fc["N2"] = np.full(H, np.expm1(z[-12:].mean()))
    res["N1"] = y[-NRES:] - y[-NRES - 12:-12]
    res["N2"] = y[-NRES:] - np.array([np.expm1(z[t - 12:t].mean()) for t in range(n - NRES, n)])
    # E1
    m = AutoETS(season_length=12).fit(z)
    fc["E1"] = np.expm1(m.predict(H)["mean"])
    res["E1"] = y[-NRES:] - np.expm1(m.predict_in_sample()["fitted"][-NRES:])
    # V2: refit without the AR term if the first fit fails to converge (plan); keep the refit even if it also fails,
    # and fall back to E1 only if both fits raise an error. Everything is logged.
    X = EX[:n]; Xf_real = EX[n:n + H]; Xf_held = np.repeat(EX[n - 1:n], H, axis=0)
    r = None
    for order in ((1, 0, 0), (0, 0, 0)):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = sm.tsa.SARIMAX(z, exog=X, order=order, seasonal_order=(0, 1, 1, 12), trend="n").fit(disp=0, maxiter=200)
        except Exception as e:                                                       # noqa: BLE001
            logrow[f"V2_error_{order[0]}"] = repr(e)[:120]; r = None
        if r is not None and r.mle_retvals.get("converged", True):
            break
        if order == (1, 0, 0):
            logrow["V2_refit_without_ar"] = True
    if r is None:
        logrow["V2_failed"] = True
        fc["V2a"] = fc["V2b"] = fc["E1"].copy(); res["V2a"] = res["V2b"] = res["E1"].copy()
    else:
        logrow["V2_order"] = str(order); logrow["V2_converged"] = bool(r.mle_retvals.get("converged", True))
        logrow.update({f"V2_b_{c}": float(b) for c, b in zip(MACRO, r.params[:4])})
        fc["V2a"] = np.expm1(r.forecast(H, exog=Xf_real)); fc["V2b"] = np.expm1(r.forecast(H, exog=Xf_held))
        res["V2a"] = res["V2b"] = y[-NRES:] - np.expm1(np.asarray(r.fittedvalues)[-NRES:])
    fc = {k: np.clip(v, 0, None) for k, v in fc.items()}
    scale = np.mean((y[12:] - y[:-12]) ** 2)
    return T, meas, j, fc, res, scale, logrow


if __name__ == "__main__":
    T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
    assert max(ORIGINS_Q) + H <= LAST, "a 24-month window runs past the last complete month"
    tasks = [(T, meas, j) for T in ORIGINS_Q for meas in ("count", "dollars") for j in range(NN)]
    out = {}
    logs = []
    with Pool(28) as pool:
        for k, (T, meas, j, fc, res, scale, lr) in enumerate(pool.imap_unordered(fit_one, tasks, chunksize=4)):
            out[(T, meas, j)] = (fc, res, scale); logs.append(lr)
            if (k + 1) % 1000 == 0:
                log(k + 1, "of", len(tasks))
    pd.DataFrame(logs).assign(origin=lambda d: d.origin.map(month_label)).to_csv(R / "volume_fit_log.csv", index=False)
    log("fits done")

    # ------------------------------------------------------------ reconcile and collect
    GBU = g_bottom_up(S)
    F = {}                                                       # (T, meas, method, recon) -> 40 x H
    lam = []
    for T in ORIGINS_Q:
        for meas in ("count", "dollars"):
            for meth in METHODS:
                base = np.vstack([out[(T, meas, j)][0][meth] for j in range(NN)])
                E = np.column_stack([out[(T, meas, j)][1][meth] for j in range(NN)])
                W, l = shrink_cov(E); lam.append(l)
                F[(T, meas, meth, "base")] = base
                F[(T, meas, meth, "BU")] = reconcile(S, GBU, base)
                F[(T, meas, meth, "MinT")] = reconcile(S, g_mint(S, W), base)
    SCALE = {(T, meas): np.array([out[(T, meas, j)][2] for j in range(NN)]) for T in ORIGINS_Q for meas in ("count", "dollars")}
    pickle.dump({"F": F, "names": NAMES, "origins": ORIGINS_Q, "H": H}, open(OUT / "volume_forecasts.pkl", "wb"))

    def actual(T, meas, h):
        k = T - V0 + 1
        return Y[meas][:, k:k + h]

    rows = []
    for (T, meas, meth, rec), f in F.items():
        for h in ((12, 24) if T in ORIGINS_DEC else (12,)):
            a = actual(T, meas, h).sum(1); p = f[:, :h].sum(1)
            for j in range(NN):
                rows.append({"origin": month_label(T), "dec_origin": T in ORIGINS_DEC, "measure": meas, "method": meth,
                             "recon": rec, "node": NAMES[j], "horizon": h, "forecast": p[j], "actual": a[j]})
    tot = pd.DataFrame(rows)
    tot["ratio"] = tot.forecast / tot.actual
    tot["abs_log"] = np.abs(np.log(np.maximum(tot.forecast, 1) / np.maximum(tot.actual, 1)))
    tot.to_parquet(OUT / "volume_totals.parquet")
    level = lambda n: "US" if n == "US" else ("processing group" if n.startswith("P:") else ("division" if n.startswith("D:") else "cell"))
    tot["level"] = tot.node.map(level)

    # ------------------------------------------------------------ RMSSE by level, horizons 1..12, 57 origins
    rm = []
    for (T, meas, meth, rec), f in F.items():
        a = actual(T, meas, 12); e2 = ((a - f[:, :12]) ** 2).mean(1)
        r_ = np.sqrt(e2 / SCALE[(T, meas)])
        for j in range(NN):
            rm.append({"origin": T, "measure": meas, "method": meth, "recon": rec, "level": level(NAMES[j]), "rmsse": r_[j]})
    rm = pd.DataFrame(rm).groupby(["measure", "method", "recon", "level"], as_index=False).rmsse.mean()
    rm.to_csv(R / "volume_rmsse.csv", index=False)

    # ------------------------------------------------------------ reconciliation choice (plan): V2a dollars, 12-month totals
    q12 = tot[(tot.horizon == 12)]
    def mal(meth, rec, lev, meas="dollars"):
        d = q12[(q12.method == meth) & (q12.recon == rec) & (q12.level == lev) & (q12.measure == meas)]
        return float(d.abs_log.mean())
    choice = {"US": {"BU": mal("V2a", "BU", "US"), "MinT": mal("V2a", "MinT", "US")},
              "processing groups": {"BU": mal("V2a", "BU", "processing group"), "MinT": mal("V2a", "MinT", "processing group")}}
    ADOPT = "MinT" if all(v["MinT"] < v["BU"] for v in choice.values()) else "BU"
    log("reconciliation:", ADOPT, choice)

    # ------------------------------------------------------------ rules P2 and P4
    us = tot[(tot.node == "US") & (tot.recon.isin(["base", ADOPT]))]
    dec = us[(us.horizon == 24) & (us.measure == "dollars") & (us.method == "V2a") & (us.recon == ADOPT)].sort_values("origin")
    p2 = {"rule": "US new-loan dollars, V2 (a) reconciled, 24 months: forecast / actual within 0.75-1.25 at >= 6 of 8 origins",
          "reconciliation": ADOPT, "ratios": dict(zip(dec.origin, dec.ratio.round(4))),
          "within": int(dec.ratio.between(0.75, 1.25).sum()), "origins": int(len(dec))}
    p2["passed"] = p2["within"] >= 6
    u12 = us[(us.horizon == 12) & (us.measure == "dollars") & (us.recon == ADOPT)].pivot(index="origin", columns="method", values="abs_log")
    mean_err = u12.mean().to_dict()
    better = "N1" if mean_err["N1"] <= mean_err["E1"] else "E1"
    dm = dm_hln((u12["V2a"] - u12[better]).to_numpy(), h=4)
    p4 = {"rule": "12-month US dollars, 57 origins: V2 (a) mean absolute log error below N1 and E1, and two-sided DM vs the better p < 0.05",
          "reconciliation": ADOPT, "mean_abs_log_error": mean_err, "better_benchmark": better, "dm": dm}
    p4["passed"] = bool(mean_err["V2a"] < mean_err["N1"] and mean_err["V2a"] < mean_err["E1"] and dm["p"] < 0.05)
    dm_all = {m: dm_hln((u12[m] - u12[better]).to_numpy(), h=4) for m in METHODS if m != better}
    rules = {"last_complete_month": month_label(LAST), "reconciliation_choice": choice, "reconciliation_adopted": ADOPT,
             "mint_shrinkage_lambda": {"min": float(min(lam)), "median": float(np.median(lam)), "max": float(max(lam))},
             "P2": p2, "P4": p4, "dm_vs_better_benchmark_all_methods": dm_all}
    (R / "volume_rules.json").write_text(json.dumps(rules, indent=1, default=float))

    # ------------------------------------------------------------ published tables
    sc = tot.groupby(["measure", "method", "recon", "level", "horizon"], as_index=False).agg(
        origins=("origin", "nunique"), mean_abs_log=("abs_log", "mean"), median_ratio=("ratio", "median"))
    sc.to_csv(R / "volume_scores.csv", index=False)
    tot[(tot.node == "US") & (tot.horizon == 12) & tot.recon.isin(["base", ADOPT])].drop(columns=["level"]).to_csv(
        R / "volume_us_by_origin.csv", index=False)
    tot[tot.dec_origin & (tot.recon == ADOPT) & tot.level.isin(["US", "processing group"])].drop(columns=["level"]).to_csv(
        R / "volume_dec_origins.csv", index=False)
    log("P2", p2["within"], "of", p2["origins"], "passed" if p2["passed"] else "not passed", "| P4", "passed" if p4["passed"] else "not passed", mean_err, dm)
    log("done")
