"""Loan-book study, Part 4: balance and charge-off dollars for 2026-10..2028-12 under the Fed 2026 scenarios (plan, Part 4).

Book: the 232,292 loans of the credit-loss lifetime estimate (in the risk window, active at 2026-09), with the final
fits on 2006-01..2026-09 (M1 and M1v; same code and data as scripts/44_p3_cecl.py, checked against its first 12
months). The 354 loans first disbursed in 2026-09 are not in that book; they are run off as known loans from 2026-10.
New volume: V2 under each scenario if rules P2 and P4 are met, otherwise the benchmark (N1, N2 or E1) with the lowest
12-month US dollar error in Part 2 for both scenarios, with V2's scenario difference shown as a labelled sensitivity.
Volume models are fitted on 2001-01..last complete month (2026-08) with macro history and, for 2026Q1-Q3, the
baseline values used in the credit-loss estimation; forecasts use each scenario's path. For 2026-09 only the forecast
in excess of recorded disbursements is added. New loans are represented by the loans first disbursed in the same
cell in the last 12 complete months.
Writes reports/p4/projection_monthly.csv, projection_summary.csv, projection_checks.csv, projection_volume.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import sys, json, time, warnings; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsforecast.models import AutoETS
from _paths import WORK, REPORTS
from mval.p3 import (W1, mi, LOG_RATE, SAMPLE_RATE, HOLDOUT_STATES, CreditDesign, macro_quarterly, macro_monthly, month_label)
from mval.p4 import (check_plan, V0, CELLS, PROCS, cell_of, proc3, node_names, summing_matrix, g_bottom_up, g_mint,
                     shrink_cov, reconcile)
from mval.p4book import Projector, bal_at

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"; R3 = REPORTS / "p3"
check_plan(ROOT, REPORTS)
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
L = json.loads((R3 / "champion.json").read_text())["lag_months"]
LAST = json.loads((R / "recording_check.json").read_text())["last_complete_m"]
VR = json.loads((R / "volume_rules.json").read_text()); ADOPT = VR["reconciliation_adopted"]
END = mi(2028, 12)
fed = Path("data_external/fed2026")
MMS = {s: macro_monthly(macro_quarterly(fed, s), W1 + 480) for s in ("baseline", "severe")}
mm_hist = MMS["baseline"]

# ---------------------------------------------------------------- final fits (as scripts/44_p3_cecl.py)
cc = pd.read_parquet(WORK / "p3" / "cc.parquet"); cc["franchise"] = cc.franchise.astype(bool)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
PJ0 = Projector(mm_hist, L)

def train(cause):
    y = f"y_{cause}"
    p = cc[~cc.holdout & ((cc[y] == 1) | cc.keep)].copy()
    p["y"] = p[y].astype(int); p["w"] = np.where(p.y == 1, 1.0, 1 / SAMPLE_RATE)
    return PJ0.add_macro(p)

def fit_logit(p, cause, eras=False):
    d = CreditDesign(cause, L if cause == "co" else 0, eras=eras).fit(p)
    X = d.transform(p if cause == "co" else p.assign(dur4=p.dur4_pif)); X.insert(0, "const", 1.0)
    res = sm.Logit(p.y.to_numpy(), X.to_numpy(np.float64)).fit(method="newton", maxiter=60, disp=0)
    b = pd.Series(res.params, index=X.columns); b["const"] += LOG_RATE
    return {"beta": b, "design": d, "shares": p.state.value_counts(normalize=True)}

pco, ppf = train("co"), train("pif")
models = {"co": fit_logit(pco, "co"), "pif": fit_logit(ppf, "pif"), "co_v": fit_logit(pco, "co", eras=True)}
co = loans[loans.in_window & (loans.status == "co") & ~loans.state.isin(HOLDOUT_STATES)].copy()
co["age"] = co.co_m - co.disb_m; co["m"] = co.co_m; co = PJ0.add_macro(co)
models["sev"] = sm.GLM((co.co_amount / co.gross_approval).clip(0, 1), PJ0.sev_X(co), family=sm.families.Binomial()).fit().params
log("final fits done")

book = loans[loans.in_window & (loans.status == "active")].copy()
MED = float(book.rate.median()); book["rate_f"] = book.rate.fillna(MED)
assert len(book) == 232292, len(book)
book["proc3"] = proc3(book.proc)
known = loans[(loans.disb_m == W1) & (loans.status == "active")].copy(); known["rate_f"] = known.rate.fillna(MED)
known["proc3"] = proc3(known.proc)

# check: first 12 months of charge-off dollars, M1 baseline, against reports/p3/cecl_paths.csv
cp = pd.read_csv(R3 / "cecl_paths.csv")
ref = cp[(cp.scenario == "baseline") & (cp.model == "M1") & (cp.extra == 0)].loss.to_numpy()[:12]
chk = Projector(MMS["baseline"], L).run(book, W1 + 1, W1 + 12, models, names=("M1",))
checks = [{"check": "book charge-off dollars 2026-10..2027-09, M1 baseline, vs reports/p3/cecl_paths.csv",
           "max_rel_diff": float(np.max(np.abs(chk["M1"]["mon"]["co_d"] / ref - 1)))}]
log(checks[-1])
if checks[-1]["max_rel_diff"] > 1e-6:
    raise SystemExit("final fit does not reproduce the lifetime estimate's first 12 months")

# ---------------------------------------------------------------- volume forecasts at the last complete month
S = summing_matrix(); NAMES = node_names(); NN = len(NAMES); LEAF0 = NN - len(CELLS)
vc = pd.read_parquet(OUT / "volume_cells.parquet")
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
Yd = S @ vc["dollars"].reindex(columns=CELLNAMES).to_numpy().T
MACRO = ["dur4", "bbb_spread", "prime", "dprime4"]
n = LAST - V0 + 1; HF = END - LAST
EXB = mm_hist[MACRO].reindex(np.arange(V0, LAST + 1)).to_numpy()
EXF = {s: MMS[s][MACRO].reindex(np.arange(LAST + 1, END + 1)).to_numpy() for s in MMS}
base = {m: np.zeros((NN, HF)) for m in ("N1", "N2", "E1", "V2_baseline", "V2_severe")}
resid = {m: np.zeros((60, NN)) for m in ("N1", "N2", "E1", "V2")}
vlog = []
for j in range(NN):
    y = Yd[j, :n]; z = np.log1p(y)
    base["N1"][j] = [y[n - 12 + (k % 12)] for k in range(HF)]
    base["N2"][j] = np.expm1(z[-12:].mean())
    resid["N1"][:, j] = y[-60:] - y[-72:-12]
    resid["N2"][:, j] = y[-60:] - np.array([np.expm1(z[t - 12:t].mean()) for t in range(n - 60, n)])
    e = AutoETS(season_length=12).fit(z)
    base["E1"][j] = np.expm1(e.predict(HF)["mean"]); resid["E1"][:, j] = y[-60:] - np.expm1(e.predict_in_sample()["fitted"][-60:])
    r = None
    for order in ((1, 0, 0), (0, 0, 0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.tsa.SARIMAX(z, exog=EXB, order=order, seasonal_order=(0, 1, 1, 12), trend="n").fit(disp=0, maxiter=200)
        if r.mle_retvals.get("converged", True):
            break
    vlog.append({"node": NAMES[j], "order": str(order), "converged": bool(r.mle_retvals.get("converged", True)),
                 **{f"b_{c}": float(b) for c, b in zip(MACRO, r.params[:4])}})
    for s in ("baseline", "severe"):
        base[f"V2_{s}"][j] = np.expm1(r.forecast(HF, exog=EXF[s]))
    resid["V2"][:, j] = y[-60:] - np.expm1(np.asarray(r.fittedvalues)[-60:])
G = {}
for m in base:
    rk = "V2" if m.startswith("V2") else m
    G[m] = g_bottom_up(S) if ADOPT == "BU" else g_mint(S, shrink_cov(resid[rk])[0])
FC = {m: reconcile(S, G[m], np.clip(base[m], 0, None)) for m in base}
use_v2 = VR["P2"]["passed"] and VR["P4"]["passed"]
mean_err = VR["P4"]["mean_abs_log_error"]
bench = min(("N1", "N2", "E1"), key=lambda m: mean_err[m])
VOL = {"baseline": "V2_baseline" if use_v2 else bench, "severe": "V2_severe" if use_v2 else bench}
log("volume source:", VOL, "| V2 used:", use_v2)
months = np.arange(LAST + 1, END + 1)
pv = []
for m in FC:
    for k, mo in enumerate(months):
        pv.append({"method": m, "month": month_label(mo), "US": FC[m][0, k], **{p: FC[m][1 + i, k] for i, p in enumerate(PROCS)}})
pd.DataFrame(pv).to_csv(R / "projection_volume.csv", index=False)
pd.DataFrame(vlog).to_csv(R / "projection_volume_fit_log.csv", index=False)

# ---------------------------------------------------------------- new-loan templates: last 12 complete months
nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
tmpl = loans[nv & (loans.disb_m > LAST - 12) & (loans.disb_m <= LAST)].copy()
tmpl["rate_f"] = tmpl.rate.fillna(MED); tmpl["cell"] = cell_of(tmpl.proc, tmpl.state); tmpl["proc3"] = proc3(tmpl.proc)
# recorded 2026-09 dollars by cell: the known loans run off separately (the volume table cannot apply the
# "open at least one month" filter to the last data month, so it is not used here)
rec_sep = known.assign(cell=cell_of(known.proc, known.state)).groupby("cell").gross_approval.sum().reindex(CELLNAMES).fillna(0).to_numpy()

assert LAST == W1 - 1, "recorded loans of months between LAST and 2026-09 would be counted twice; net them first"
EXCESS = {}

def clones_for(volname):
    F = FC[volname][LEAF0:]                                       # 27 x HF, months LAST+1..END
    EXCESS[volname] = float(np.clip(F[:, 0] - rec_sep, 0, None).sum())   # 2026-09: forecast in excess of recorded
    out = []
    for ci, c in enumerate(CELLNAMES):
        t_c = tmpl[tmpl.cell == c]
        if len(t_c) < 30:
            t_c = tmpl[tmpl.proc3 == c.split("|")[0]]
        Gc = t_c.gross_approval.sum()
        for k, mo in enumerate(months):
            f = F[ci, k] - (rec_sep[ci] if mo == W1 else 0.0)
            if f <= 0:
                continue
            d = t_c.copy(); d["disb_m"] = mo; d["w"] = f / Gc; d["cell_"] = c
            out.append(d)
    return pd.concat(out, ignore_index=True)

# ---------------------------------------------------------------- projection
rows, summ = [], []
for scen in ("baseline", "severe"):
    PJ = Projector(MMS[scen], L)
    known_runs = {scope: (PJ.run(book[book.proc3 == scope], W1 + 1, END, models, names=("M1", "M1v")),
                          PJ.run(known[known.proc3 == scope], W1 + 1, END, models, names=("M1", "M1v"))) for scope in PROCS}
    log(scen, "book projected")
    for volname in sorted({VOL[scen], f"V2_{scen}"}):
        cl = clones_for(volname)
        new_runs = {scope: PJ.run(cl[cl.proc3 == scope], W1 + 1, END, models, names=("M1", "M1v")) for scope in PROCS}
        for nm in ("M1", "M1v"):
            res = {}
            for scope in PROCS:
                ob = known_runs[scope][0][nm]["mon"]; ok = known_runs[scope][1][nm]["mon"]; on = new_runs[scope][nm]["mon"]
                # balance at the end of month: loans at risk (bal_end) + loans disbursed that month (not yet at risk)
                ndis = cl[cl.proc3 == scope].assign(v=lambda d: d.w * d.gross_approval).groupby("disb_m").v.sum()
                res[scope] = (ob, ok, on, ndis)
            for scope in ["US"] + PROCS:
                parts = PROCS if scope == "US" else [scope]
                for k, mo in enumerate(range(W1 + 1, END + 1)):
                    g = lambda which, fld: sum(res[p][which][fld][k] for p in parts)
                    nd = sum(res[p][3].get(mo, 0.0) for p in parts)
                    rows.append({"scenario": scen, "volume": volname, "volume_used": volname == VOL[scen], "model": nm,
                                 "scope": scope, "month": month_label(mo),
                                 "balance_book": g(0, "bal_end") + g(1, "bal_end"), "balance_new": g(2, "bal_end") + nd,
                                 "new_volume": nd, "exits": g(0, "exit_d") + g(1, "exit_d") + g(2, "exit_d"),
                                 "co_book": g(0, "co_d") + g(1, "co_d"), "co_new": g(2, "co_d"),
                                 "co_lender": g(0, "co_d_lender") + g(1, "co_d_lender") + g(2, "co_d_lender")})
            log(scen, volname, nm, "done")
pm = pd.DataFrame(rows)
pm["balance"] = pm.balance_book + pm.balance_new; pm["co"] = pm.co_book + pm.co_new
pm.to_csv(R / "projection_monthly.csv", index=False)
start = pd.concat([book, known])
for (scen, volname, nm, scope), d in pm.groupby(["scenario", "volume", "model", "scope"]):
    last = d[d.month == month_label(END)].iloc[0]
    st_ = start if scope == "US" else start[start.proc3 == scope]
    summ.append({"scenario": scen, "volume": volname, "volume_used": bool(d.volume_used.iloc[0]), "model": nm, "scope": scope,
                 "balance_2026_09": float(bal_at(st_, W1).sum()),
                 "balance_2028_12": last.balance, "new_share_balance_2028_12": last.balance_new / last.balance,
                 "new_volume_2026_09_excess_US": EXCESS[volname], "recorded_2026_09_US": float(rec_sep.sum()),
                 "new_volume_9q": d.new_volume.sum(), "co_9q": d.co.sum(), "co_9q_new": d.co_new.sum(),
                 "new_share_co_9q": d.co_new.sum() / d.co.sum(), "co_9q_lender": d.co_lender.sum()})
sm_ = pd.DataFrame(summ)
sm_.to_csv(R / "projection_summary.csv", index=False)
pd.DataFrame(checks).to_csv(R / "projection_checks.csv", index=False)
print(sm_[sm_.scope == "US"].round(4).to_string(index=False))
log("done")
