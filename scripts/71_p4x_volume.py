"""Loan-book study, exploration after the registered results (docs/loan_book_followup_round1.md): volume candidates.
Not part of the plan; nothing in reports/p4 is touched.

Dollars only, the same 40 series, log1p, origins and MinT reconciliation as scripts/62_p4_volume.py, whose data and
registered methods (N1, N2, E1, V2a, V2b) are reused by loading that script as a module. Candidates: S0, S1, V3a, V3b,
A1, C1, C2. Scores: 12-month US totals at the 57 quarter-end origins; 24-month US totals at December origins, odd
years (development) and even years (check) kept apart.
Usage: python scripts/71_p4x_volume.py fit     (fits everything, writes data_work/p4x/volume_x.pkl and the dev scores)
       python scripts/71_p4x_volume.py check   (prints and writes the 24-month scores at even-year Decembers)
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, pickle, time, warnings, importlib.util; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import month_label, mi
from mval.p4 import V0, ORIGINS_Q, ORIGINS_DEC, g_mint, shrink_cov, reconcile, dm_hln

spec = importlib.util.spec_from_file_location("p4_volume", Path("scripts") / "62_p4_volume.py")
V = importlib.util.module_from_spec(spec); spec.loader.exec_module(V)
R = REPORTS / "p4x"; R.mkdir(exist_ok=True); OUT = WORK / "p4x"; OUT.mkdir(exist_ok=True)
H, NRES, NN, S = V.H, V.NRES, V.NN, V.S
OLD = ["N1", "N2", "E1", "V2a", "V2b"]; NEW = ["S0", "S1", "V3a", "V3b", "A1"]; COMBO = {"C1": ("E1", "S1"), "C2": ("E1", "V3b")}
METHODS = OLD + NEW + list(COMBO)
ELIGIBLE = [m for m in METHODS if m not in ("V2a", "V3a")]                 # use no macro value after T
CHECK_DEC = [mi(y, 12) for y in (2010, 2012, 2014, 2016, 2018, 2020, 2022)]
SPECS = {"S0": ((1, 0, 0), "n", False), "S1": ((1, 0, 0), "c", False), "V3": ((1, 0, 0), "c", True), "A1": ((0, 1, 1), "n", False)}


def fit_x(task):
    import statsmodels.api as sm
    T, meas, j = task
    _, _, _, fc, res, scale, logrow = V.fit_one(task)
    n = T - V0 + 1
    y = V.Y[meas][j, :n]; z = np.log1p(y)
    X = V.EX[:n]; Xr = V.EX[n:n + H]; Xh = np.repeat(V.EX[n - 1:n], H, axis=0)
    for name, (order, trend, exog) in SPECS.items():
        r = None
        for o in (order, (0, 0, 0)) if order != (0, 1, 1) else (order,):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    r = sm.tsa.SARIMAX(z, exog=X if exog else None, order=o, seasonal_order=(0, 1, 1, 12), trend=trend).fit(disp=0, maxiter=200)
            except Exception as e:                                               # noqa: BLE001
                logrow[f"{name}_error"] = repr(e)[:100]; r = None
            if r is not None and r.mle_retvals.get("converged", True):
                break
        outs = ("V3a", "V3b") if name == "V3" else (name,)
        if r is None:
            logrow[f"{name}_failed"] = True
            for k in outs:
                fc[k] = fc["E1"].copy(); res[k] = res["E1"].copy()
            continue
        logrow[f"{name}_converged"] = bool(r.mle_retvals.get("converged", True))
        if trend == "c":
            logrow[f"{name}_drift"] = float(r.params[0])
        e = y[-NRES:] - np.expm1(np.asarray(r.fittedvalues)[-NRES:])
        if name == "V3":
            fc["V3a"] = np.clip(np.expm1(r.forecast(H, exog=Xr)), 0, None); fc["V3b"] = np.clip(np.expm1(r.forecast(H, exog=Xh)), 0, None)
            res["V3a"] = res["V3b"] = e
        else:
            fc[name] = np.clip(np.expm1(r.forecast(H)), 0, None); res[name] = e
    for c, (a, b) in COMBO.items():
        fc[c] = (fc[a] + fc[b]) / 2; res[c] = (res[a] + res[b]) / 2
    return T, j, fc, res, logrow


def scores(F):
    rows = []
    for (T, meth), f in F.items():
        k = T - V0 + 1
        for h in (12, 24):
            a = V.Y["dollars"][0, k:k + h].sum(); p = f[0, :h].sum()
            rows.append({"origin": month_label(T), "T": T, "method": meth, "horizon": h, "forecast": p, "actual": a,
                         "ratio": p / a, "abs_log": abs(np.log(p / a))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    mode = sys.argv[1]
    pd.set_option("display.width", 250)
    if mode == "fit":
        t0 = time.time()
        tasks = [(T, "dollars", j) for T in ORIGINS_Q for j in range(NN)]
        out, logs = {}, []
        with Pool(28) as pool:
            for T, j, fc, res, lr in pool.imap_unordered(fit_x, tasks, chunksize=2):
                out[(T, j)] = (fc, res); logs.append(lr)
        pd.DataFrame(logs).assign(origin=lambda d: d.origin.map(month_label)).to_csv(R / "volume_fit_log.csv", index=False)
        F = {}
        for T in ORIGINS_Q:
            for meth in METHODS:
                base = np.vstack([out[(T, j)][0][meth] for j in range(NN)])
                E = np.column_stack([out[(T, j)][1][meth] for j in range(NN)])
                W, _ = shrink_cov(E)
                F[(T, meth)] = reconcile(S, g_mint(S, W), base)
        pickle.dump({"F": F, "names": V.NAMES}, open(OUT / "volume_x.pkl", "wb"))
        print("fits and reconciliation done in", round(time.time() - t0), "s", flush=True)
        sc = scores(F)
        # reproduction of the registered scores
        reg = json.loads((REPORTS / "p4" / "volume_rules.json").read_text())["P4"]["mean_abs_log_error"]
        u12 = sc[sc.horizon == 12].pivot(index="origin", columns="method", values="abs_log")
        for m_ in OLD:
            assert abs(u12[m_].mean() - reg[m_]) < 1e-9, (m_, u12[m_].mean(), reg[m_])
        r12 = sc[sc.horizon == 12].pivot(index="origin", columns="method", values="ratio")
        tab = pd.DataFrame({"mean_abs_log_12m": u12.mean(), "mean_ratio_12m": r12.mean(), "share_below_recorded": (r12 < 1).mean()})
        tab["dm_p_vs_E1"] = [np.nan if m_ == "E1" else dm_hln((u12[m_] - u12["E1"]).to_numpy(), h=4)["p"] for m_ in tab.index]
        tab["dm_p_vs_S1"] = [np.nan if m_ == "S1" else dm_hln((u12[m_] - u12["S1"]).to_numpy(), h=4)["p"] for m_ in tab.index]
        dev = sc[(sc.horizon == 24) & sc["T"].isin(ORIGINS_DEC)]
        tab["mean_abs_log_24m_dev"] = dev.groupby("method").abs_log.mean()
        tab["within_0.75_1.25_24m_dev"] = dev.assign(w=dev.ratio.between(0.75, 1.25)).groupby("method").w.sum()
        tab["eligible"] = [m_ in ELIGIBLE for m_ in tab.index]
        tab.reindex(METHODS).to_csv(R / "volume_dev.csv")
        sc[(sc.horizon == 12) | sc["T"].isin(ORIGINS_DEC)].drop(columns="T").to_csv(R / "volume_dev_by_origin.csv", index=False)
        print(tab.reindex(METHODS).round(4).to_string())
        print(dev.pivot(index="origin", columns="method", values="ratio")[METHODS].round(3).to_string())
    else:
        F = pickle.load(open(OUT / "volume_x.pkl", "rb"))["F"]
        sc = scores(F); ck = sc[(sc.horizon == 24) & sc["T"].isin(CHECK_DEC)]
        ck.drop(columns="T").to_csv(R / "volume_check_by_origin.csv", index=False)
        tab = pd.DataFrame({"mean_abs_log_24m_check": ck.groupby("method").abs_log.mean(),
                            "within_0.75_1.25_24m_check": ck.assign(w=ck.ratio.between(0.75, 1.25)).groupby("method").w.sum(),
                            "mean_ratio_24m_check": ck.groupby("method").ratio.mean()}).reindex(METHODS)
        tab.to_csv(R / "volume_check.csv")
        print(tab.round(4).to_string()); print(ck.pivot(index="origin", columns="method", values="ratio")[METHODS].round(3).to_string())
