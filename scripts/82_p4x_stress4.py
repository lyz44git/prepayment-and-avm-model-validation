"""Loan-book study, round 4, Part F (docs/loan_book_followup_round4.md): new lending going into a downturn.
Not part of the plan; nothing in reports/p4 is touched.

1. Volume forecasts at the twelve quarter-ends 2006-12 to 2009-09, fitted as registered (scripts/_p4x_vol.py), and the
   registered origins 2018-06 to 2020-06 beside them: 12- and 24-month US forecast / recorded.
2. A state panel, quarterly: four-quarter change in log loan counts on the four-quarter change in the state
   unemployment rate (same quarter and four quarters earlier), state effects, with and without quarter effects.
3. Out of sample at December origins 2006 to 2023: the coefficient estimated on quarters to T applied to the realised
   change in unemployment over the next four quarters, as an adjustment to an exponential-smoothing forecast.

State unemployment rates: BLS series <ST>UR from ALFRED, vintage 2025-05-31 (data to 2025-04), for the 34 states on
file; their quarterly means are written to reports/p4x/r4_state_unemployment.csv, which is read when the raw files
are absent.
Writes reports/p4x/r4_early_origins.csv, r4_panel.csv, r4_panel_oos.csv, r4_stress.json, r4_state_unemployment.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import sys, json, pickle, warnings; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import month_label, mi
from mval.p4 import V0, CELLS, node_names, dm_hln

R = REPORTS / "p4x"; OUT = WORK / "p4"; OUTX = WORK / "p4x"
LAST = json.loads((REPORTS / "p4" / "recording_check.json").read_text())["last_complete_m"]
EARLY = list(range(mi(2006, 12), mi(2009, 9) + 1, 3))
LATE = list(range(mi(2018, 6), mi(2020, 6) + 1, 3))
DEC = [mi(y, 12) for y in range(2006, 2024)]
DOWN = [mi(2007, 12), mi(2008, 12), mi(2019, 12)]
ALF = Path("data_external/alfred")


def state_ur():
    """Quarterly mean unemployment rate by state (index: quarter number y*4+q-1)."""
    f = R / "r4_state_unemployment.csv"
    if ALF.exists():
        cols = {}
        for p in sorted(ALF.glob("??UR_v13-24.csv")):
            a = pd.read_csv(p, na_values=".")
            d = pd.to_datetime(a.observation_date)
            cols[p.name[:2]] = pd.Series(a.iloc[:, -1].to_numpy(float), index=d.dt.year * 4 + (d.dt.month - 1) // 3)
        u = pd.DataFrame(cols); n = u.groupby(level=0).count().min(axis=1)
        u = u.groupby(level=0).mean()[n == 3]                            # complete quarters only
        u = u.loc[2000 * 4:]
        out = u.round(3); out.index = [f"{k // 4}Q{k % 4 + 1}" for k in out.index]; out.index.name = "quarter"
        out.to_csv(f)
    u = pd.read_csv(f, index_col=0)
    u.index = [int(s[:4]) * 4 + int(s[5]) - 1 for s in u.index]
    return u


def ets_state(task):
    from statsforecast.models import AutoETS
    T, s, y = task
    z = np.log1p(y)
    return T, s, float(np.clip(np.expm1(AutoETS(season_length=12).fit(z).predict(12)["mean"]), 0, None).sum())


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    vc = pd.read_parquet(OUT / "volume_cells.parquet")
    US = {"dollars": vc["dollars"].sum(axis=1), "count": vc["count"].sum(axis=1)}

    # ---------------------------------------------------------------- 1. earlier origins
    from _p4x_vol import fit_volume
    if (OUTX / "volume_early.pkl").exists():
        F = pickle.load(open(OUTX / "volume_early.pkl", "rb"))
    else:
        with Pool(14) as pool:
            F = fit_volume(EARLY, pool)
        pickle.dump(F, open(OUTX / "volume_early.pkl", "wb"))
    VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]; VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
    rows = []
    for T in EARLY + LATE:
        if T in EARLY:
            f = {("dollars", m): F[(T, m)][0] for m in ("E1", "S1", "C1")}; f[("count", "E1")] = F[(T, "E1_count")][0]
        else:
            f = {("dollars", "E1"): VF[(T, "dollars", "E1", "MinT")][0], ("dollars", "S1"): VX[(T, "S1")][0], ("dollars", "C1"): VX[(T, "C1")][0],
                 ("count", "E1"): VF[(T, "count", "E1", "MinT")][0]}
        for (meas, m), v in f.items():
            for h in (12, 24):
                a = US[meas].loc[T + 1:T + h].sum()
                rows.append({"origin": month_label(T), "block": "2006-12 to 2009-09" if T in EARLY else "2018-06 to 2020-06", "measure": meas,
                             "method": m, "horizon": h, "forecast": v[:h].sum(), "recorded": a, "ratio": v[:h].sum() / a})
    eo = pd.DataFrame(rows); eo.to_csv(R / "r4_early_origins.csv", index=False)
    print(eo[eo.horizon == 24].pivot(index="origin", columns=["measure", "method"], values="ratio").round(2).to_string())
    print(eo[eo.horizon == 12].pivot(index="origin", columns=["measure", "method"], values="ratio").round(2).to_string())

    # ---------------------------------------------------------------- 2. state panel
    import statsmodels.api as sm
    loans = pd.read_parquet(WORK / "p3" / "loans.parquet", columns=["loan_id", "state", "disb_m", "end_m", "approval_m"])
    v = loans[(loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12) & (loans.disb_m >= V0) & (loans.disb_m <= LAST)]   # as scripts/60_p4_build.py
    U = state_ur(); ST = list(U.columns)
    share = float(v.state.isin(ST).mean())
    mon = v[v.state.isin(ST)].pivot_table(index="disb_m", columns="state", values="loan_id", aggfunc="size").reindex(index=range(V0, LAST + 1), columns=ST).fillna(0)
    qn = np.array([(2000 + m // 12) * 4 + (m % 12) // 3 for m in mon.index])
    full = pd.Series(qn).value_counts().sort_index(); full = full[full == 3].index            # complete quarters
    Q = mon.groupby(qn).sum().loc[full]
    zero = int((Q == 0).sum().sum())
    y = np.log(Q.where(Q > 0)); dy = y - y.shift(4); du = U - U.shift(4)
    p = pd.DataFrame({"dy": dy.stack(), "du": du.reindex(dy.index).stack(), "du_lag": du.shift(4).reindex(dy.index).stack()}).dropna().reset_index()
    p.columns = ["q", "state", "dy", "du", "du_lag"]

    def fit(d, quarter_effects, cluster):
        X = pd.concat([d[["du", "du_lag"]], pd.get_dummies(d.state, prefix="s", dtype=float)] +
                      ([pd.get_dummies(d.q, prefix="q", dtype=float).iloc[:, 1:]] if quarter_effects else []), axis=1)
        g = pd.factorize(d.state)[0] if cluster == "state" else np.column_stack([pd.factorize(d.state)[0], pd.factorize(d.q)[0]])
        return sm.OLS(d.dy.to_numpy(), X.to_numpy()).fit(cov_type="cluster", cov_kwds={"groups": g})

    est = []
    for qe, cl in ((False, "state"), (False, "state and quarter"), (True, "state")):
        r = fit(p, qe, cl); ci = r.conf_int()
        for k, name in enumerate(("unemployment change, same quarter", "unemployment change, four quarters earlier")):
            est.append({"quarter_effects": qe, "clustered_by": cl, "term": name, "coef": r.params[k], "se": r.bse[k], "ci_low": ci[k, 0], "ci_high": ci[k, 1],
                        "n": int(r.nobs), "states": len(ST), "quarters": p.q.nunique()})
    est = pd.DataFrame(est); est.to_csv(R / "r4_panel.csv", index=False)
    print(est.round(4).to_string())

    # ---------------------------------------------------------------- 3. out of sample
    um = {}                                                               # monthly unemployment, for the 12-month change after T
    for s in ST:
        um[s] = U[s]
    tasks = [(T, s, mon[s].loc[:T].to_numpy(float)) for T in DEC for s in ST]
    with Pool(14) as pool:
        ets = {(T, s): f for T, s, f in pool.imap_unordered(ets_state, tasks, chunksize=8)}
    oos = []
    for T in DEC:
        qT = (2000 + T // 12) * 4 + (T % 12) // 3                        # the December quarter
        if qT + 4 not in U.index:
            continue
        b = fit(p[p.q <= qT], False, "state").params[0]
        act = mon.loc[T + 1:T + 12].sum(); d_u = U.loc[qT + 4] - U.loc[qT]
        base = pd.Series({s: ets[(T, s)] for s in ST}); adj = base * np.exp(b * d_u)
        oos.append({"origin": month_label(T), "coef": b, "mean_unemployment_change": float(d_u.mean()),
                    "total_ratio_unadjusted": base.sum() / act.sum(), "total_ratio_adjusted": adj.sum() / act.sum(),
                    "state_mal_unadjusted": float(np.abs(np.log(base / act)).mean()), "state_mal_adjusted": float(np.abs(np.log(adj / act)).mean())})
    oos = pd.DataFrame(oos); oos.to_csv(R / "r4_panel_oos.csv", index=False)
    print(oos.round(3).to_string())
    e0, e1 = np.abs(np.log(oos.total_ratio_unadjusted)), np.abs(np.log(oos.total_ratio_adjusted))
    down = oos.origin.isin([month_label(T) for T in DOWN])
    a, b_ = est[(~est.quarter_effects) & (est.clustered_by == "state")].iloc[0], est[est.quarter_effects].iloc[0]
    same_sign = bool(np.sign(a.coef) == np.sign(b_.coef))
    excl = bool((a.ci_low * a.ci_high > 0) and (b_.ci_low * b_.ci_high > 0))
    better = bool(e1[down].mean() < e0[down].mean() and e1.mean() < e0.mean())
    out = {"rule": "docs/loan_book_followup_round4.md, Part F", "states": ST, "share_of_loans": round(share, 4), "state_quarters_with_no_loan": zero,
           "panel_quarters": [f"{int(p.q.min()) // 4}Q{int(p.q.min()) % 4 + 1}", f"{int(p.q.max()) // 4}Q{int(p.q.max()) % 4 + 1}"],
           "same_sign": same_sign, "both_intervals_exclude_zero": excl,
           "total_mal": {"all": [round(float(e0.mean()), 4), round(float(e1.mean()), 4)], "downturn origins": [round(float(e0[down].mean()), 4), round(float(e1[down].mean()), 4)]},
           "state_mal": {"all": [round(float(oos.state_mal_unadjusted.mean()), 4), round(float(oos.state_mal_adjusted.mean()), 4)],
                         "downturn origins": [round(float(oos.state_mal_unadjusted[down].mean()), 4), round(float(oos.state_mal_adjusted[down].mean()), 4)]},
           "dm_p_total": round(float(dm_hln((e1 - e0).to_numpy(), h=1)["p"]), 4), "adjusted_is_better": better,
           "elasticity_used_for_a_scenario_range": bool(same_sign and excl and better)}
    (R / "r4_stress.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "states"}, indent=1))
