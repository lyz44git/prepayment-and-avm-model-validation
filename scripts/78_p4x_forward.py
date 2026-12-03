"""Loan-book study, round 3, Part E (docs/loan_book_followup_round3.md): forecasts frozen for later scoring.
Not part of the plan; nothing in reports/p4 is touched.

Origin: the last complete disbursement month (2026-08) for volume and the book at 2026-09 for the balance, as in
scripts/64_p4_projection.py, whose final fits, templates and assembly are repeated here unchanged (Fed baseline,
hazard M1). Volume methods: E1 (as registered; its dollars and the balance it gives must reproduce reports/p4),
C1 (mean of E1 and the drift model S1, round 1) and K2 (registered-style exponential smoothing of counts times the
average size by processing group, growing at its rate since 2001). History alone: the book balance at 2026-09 plus
its change over the previous 24 months, pro rata, and the book balance at 2026-09.

Writes reports/p4x/forward_volume.csv, forward_balance.csv, forward_frozen.json and, if absent, the empty
forward_scores.csv. A frozen forecast is never rewritten.

Usage: python scripts/78_p4x_forward.py        (freezes; stops if a frozen forecast exists)
       python scripts/78_p4x_forward.py walk   (round 4, Part G: recomputes the forecast, checks it against the frozen
                                                tables and writes reports/p4x/forward_walk.csv; writes nothing else)
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import sys, json, time, hashlib, warnings; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsforecast.models import AutoETS
from _paths import WORK, REPORTS
from mval.p3 import (W1, mi, LOG_RATE, SAMPLE_RATE, HOLDOUT_STATES, CreditDesign, macro_quarterly, macro_monthly, month_label)
from mval.p4 import V0, CELLS, PROCS, cell_of, proc3, node_names, summing_matrix, g_mint, shrink_cov, reconcile
from mval.p4book import Projector, bal_at

R = REPORTS / "p4x"; P4 = REPORTS / "p4"; OUT = WORK / "p4"; R3 = REPORTS / "p3"
WALK = "walk" in sys.argv[1:]
if (R / "forward_frozen.json").exists() and not WALK:
    raise SystemExit("forecasts are frozen (reports/p4x/forward_frozen.json); they are not rewritten")
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
L = json.loads((R3 / "champion.json").read_text())["lag_months"]
LAST = json.loads((P4 / "recording_check.json").read_text())["last_complete_m"]
END = mi(2028, 12); H = 24
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 480)

# ---------------------------------------------------------------- final fits (as scripts/64_p4_projection.py)
cc = pd.read_parquet(WORK / "p3" / "cc.parquet"); cc["franchise"] = cc.franchise.astype(bool)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
PJ = Projector(mm, L)

def train(cause):
    y = f"y_{cause}"
    p = cc[~cc.holdout & ((cc[y] == 1) | cc.keep)].copy()
    p["y"] = p[y].astype(int); p["w"] = np.where(p.y == 1, 1.0, 1 / SAMPLE_RATE)
    return PJ.add_macro(p)

def fit_logit(p, cause, eras=False):
    d = CreditDesign(cause, L if cause == "co" else 0, eras=eras).fit(p)
    X = d.transform(p if cause == "co" else p.assign(dur4=p.dur4_pif)); X.insert(0, "const", 1.0)
    res = sm.Logit(p.y.to_numpy(), X.to_numpy(np.float64)).fit(method="newton", maxiter=60, disp=0)
    b = pd.Series(res.params, index=X.columns); b["const"] += LOG_RATE
    return {"beta": b, "design": d, "shares": p.state.value_counts(normalize=True)}

pco, ppf = train("co"), train("pif")
models = {"co": fit_logit(pco, "co"), "pif": fit_logit(ppf, "pif"), "co_v": fit_logit(pco, "co", eras=True)}
co = loans[loans.in_window & (loans.status == "co") & ~loans.state.isin(HOLDOUT_STATES)].copy()
co["age"] = co.co_m - co.disb_m; co["m"] = co.co_m; co = PJ.add_macro(co)
models["sev"] = sm.GLM((co.co_amount / co.gross_approval).clip(0, 1), PJ.sev_X(co), family=sm.families.Binomial()).fit().params
log("final fits done")

book = loans[loans.in_window & (loans.status == "active")].copy()
MED = float(book.rate.median()); book["rate_f"] = book.rate.fillna(MED)
assert len(book) == 232292, len(book)
known = loans[(loans.disb_m == W1) & (loans.status == "active")].copy(); known["rate_f"] = known.rate.fillna(MED)

# ---------------------------------------------------------------- volume at the last complete month
S = summing_matrix(); NAMES = node_names(); NN = len(NAMES); LEAF0 = NN - len(CELLS)
vc = pd.read_parquet(OUT / "volume_cells.parquet")
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
GROUP = np.array([PROCS.index(p) for p, _ in CELLS])
D = vc["dollars"].reindex(columns=CELLNAMES); C = vc["count"].reindex(columns=CELLNAMES)
Yd = S @ D.to_numpy().T; Yc = S @ C.to_numpy().T
n = LAST - V0 + 1; HF = END - LAST
months = np.arange(LAST + 1, END + 1)
base = {m: np.zeros((NN, HF)) for m in ("E1", "S1", "E1_count")}
resid = {m: np.zeros((60, NN)) for m in base}
for j in range(NN):
    for key, Y in (("E1", Yd), ("E1_count", Yc)):
        y = Y[j, :n]; z = np.log1p(y)
        e = AutoETS(season_length=12).fit(z)
        base[key][j] = np.expm1(e.predict(HF)["mean"]); resid[key][:, j] = y[-60:] - np.expm1(e.predict_in_sample()["fitted"][-60:])
    y = Yd[j, :n]; z = np.log1p(y); r = None
    for order in ((1, 0, 0), (0, 0, 0)):                                  # S1 as scripts/71_p4x_volume.py
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = sm.tsa.SARIMAX(z, order=order, seasonal_order=(0, 1, 1, 12), trend="c").fit(disp=0, maxiter=200)
        if r.mle_retvals.get("converged", True):
            break
    base["S1"][j] = np.expm1(r.forecast(HF)); resid["S1"][:, j] = y[-60:] - np.expm1(np.asarray(r.fittedvalues)[-60:])
base = {k: np.clip(v, 0, None) for k, v in base.items()}
base["C1"] = (base["E1"] + base["S1"]) / 2; resid["C1"] = (resid["E1"] + resid["S1"]) / 2
FC = {m: reconcile(S, g_mint(S, shrink_cov(resid[m])[0]), base[m]) for m in base}
log("volume fits done")

def size(T):
    d = D.loc[T - 11:T].to_numpy().sum(0); c = C.loc[T - 11:T].to_numpy().sum(0)
    return np.array([d[GROUP == g].sum() / c[GROUP == g].sum() for g in range(len(PROCS))])

FIRST = V0 + 11
s0 = size(LAST); g2 = np.log(s0 / size(FIRST)) / ((LAST - FIRST) / 12)
spath = s0[:, None] * np.exp(g2[:, None] * (np.arange(1, HF + 1) / 12)[None, :])        # group x month
K2 = FC["E1_count"][LEAF0:] * spath[GROUP]
VOLS = {"E1": FC["E1"][LEAF0:], "C1": FC["C1"][LEAF0:], "K2": K2}

# reproduction: E1 dollars against the registered projection
pv = pd.read_csv(P4 / "projection_volume.csv"); pv = pv[pv.method == "E1"].set_index("month")
mine = pd.Series(VOLS["E1"].sum(0), index=[month_label(m) for m in months])
d_e1 = float((mine / pv.US.reindex(mine.index) - 1).abs().max())
log("E1 dollars against reports/p4/projection_volume.csv, max relative difference:", d_e1)
assert d_e1 < 1e-6, d_e1

# ---------------------------------------------------------------- new-loan templates and balance (as script 64)
nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
tmpl = loans[nv & (loans.disb_m > LAST - 12) & (loans.disb_m <= LAST)].copy()
tmpl["rate_f"] = tmpl.rate.fillna(MED); tmpl["cell"] = cell_of(tmpl.proc, tmpl.state); tmpl["proc3"] = proc3(tmpl.proc)
rec_sep = known.assign(cell=cell_of(known.proc, known.state)).groupby("cell").gross_approval.sum().reindex(CELLNAMES).fillna(0).to_numpy()
assert LAST == W1 - 1

def clones_for(F):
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
            d = t_c.copy(); d["disb_m"] = mo; d["w"] = f / Gc
            out.append(d)
    return pd.concat(out, ignore_index=True)

rk = [PJ.run(d_, W1 + 1, END, models, names=("M1",), snaps=(END,))["M1"] for d_ in (book, known)]
kb = rk[0]["mon"]["bal_end"] + rk[1]["mon"]["bal_end"]
bal, walk = {}, {}
for name, F in VOLS.items():
    cl = clones_for(F)
    rc = PJ.run(cl, W1 + 1, END, models, names=("M1",), snaps=(END,))["M1"]; on = rc["mon"]["bal_end"]
    w = cl.w.to_numpy()
    walk[name] = {"new lending": float((w * cl.gross_approval.to_numpy()).sum()),
                  "payoffs": float(sum(r["snap"][END]["exit_pif_d"].sum() for r in rk) + (rc["snap"][END]["exit_pif_d"] * w).sum()),
                  "charge-offs, at balance": float(sum(r["snap"][END]["exit_co_d"].sum() for r in rk) + (rc["snap"][END]["exit_co_d"] * w).sum()),
                  "exits, monthly totals": float(sum(r["mon"]["exit_d"].sum() for r in rk) + rc["mon"]["exit_d"].sum()),
                  "charge-off dollars after severity": float(sum(r["mon"]["co_d"].sum() for r in rk) + rc["mon"]["co_d"].sum())}
    ndis = cl.assign(v=lambda d: d.w * d.gross_approval).groupby("disb_m").v.sum()
    bal[name] = kb + on + np.array([ndis.get(mo, 0.0) for mo in range(W1 + 1, END + 1)])
    log("balance with", name, "done")
ps = pd.read_csv(P4 / "projection_summary.csv")
ref = float(ps[(ps.scope == "US") & (ps.scenario == "baseline") & (ps.volume == "E1") & (ps.model == "M1")].balance_2028_12.iloc[0])
d_bal = abs(bal["E1"][-1] / ref - 1)
log("balance 2028-12 with E1 against reports/p4/projection_summary.csv, relative difference:", d_bal)
assert d_bal < 1e-6, d_bal

# history alone, on the book balance as in scripts/76_p4x_book3.py
def book_balance(T):
    b = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    b["rate_f"] = b.rate.fillna(float(b.rate.median()))
    return float(bal_at(b, T).sum())

# at the data date every open loan has end_m = W1, so the book there is the active book of the projection
bT, bP = float(bal_at(book, W1).sum()), book_balance(W1 - H)
start_bal = float(bal_at(pd.concat([book, known]), W1).sum())
assert 0.99 * start_bal < bT <= start_bal and 0.5 * bT < bP < 1.5 * bT, (bT, bP, start_bal)

# ---------------------------------------------------------------- frozen tables
rows = []
cnt = FC["E1_count"][LEAF0:]
for name, F in VOLS.items():
    for k, mo in enumerate(months):
        for scope in ["US"] + PROCS:
            w = np.ones(len(CELLS), bool) if scope == "US" else (GROUP == PROCS.index(scope))
            r = {"method": name, "month": month_label(mo), "scope": scope, "dollars": F[w, k].sum()}
            if name == "K2":
                r["count"] = cnt[w, k].sum(); r["average_size"] = r["dollars"] / r["count"]
            rows.append(r)
fv = pd.DataFrame(rows)
qe = [mo for mo in range(W1 + 1, END + 1) if (mo % 12) + 1 in (3, 6, 9, 12)]
rows = []
for mo in qe:
    h = mo - W1; k = mo - (W1 + 1)
    for name in VOLS:
        rows.append({"month": month_label(mo), "months_ahead": h, "method": f"hazards + {name}", "balance": bal[name][k]})
    rows.append({"month": month_label(mo), "months_ahead": h, "method": "trend: book balance plus its 24-month change, pro rata",
                 "balance": bT + (bT - bP) * h / H})
    rows.append({"month": month_label(mo), "months_ahead": h, "method": "no change: book balance at 2026-09", "balance": bT})
fb = pd.DataFrame(rows)
if WALK:
    v0, b0 = pd.read_csv(R / "forward_volume.csv"), pd.read_csv(R / "forward_balance.csv")
    assert (fv[["method", "month", "scope"]].to_numpy() == v0[["method", "month", "scope"]].to_numpy()).all() and (fb[["month", "method"]].to_numpy() == b0[["month", "method"]].to_numpy()).all()
    dv = float(np.nanmax(np.abs(fv[["dollars", "count", "average_size"]].to_numpy(float) / v0[["dollars", "count", "average_size"]].to_numpy(float) - 1)))
    db = float(np.abs(fb.balance.to_numpy() / b0.balance.to_numpy() - 1).max())
    log("recomputed against the frozen tables, max relative difference: volume", dv, "balance", db)
    assert dv < 1e-9 and db < 1e-9, (dv, db)
    rows = []
    for name in ("C1", "E1"):
        k = walk[name]; end = float(bal[name][-1])
        assert abs(k["payoffs"] + k["charge-offs, at balance"] - k["exits, monthly totals"]) < 1e-6 * k["exits, monthly totals"]
        sched = start_bal + k["new lending"] - k["payoffs"] - k["charge-offs, at balance"] - end
        assert sched > 0
        for item, v in (("balance 2026-09", start_bal), ("new lending, 2026-09 (part not yet recorded) to 2028-12", k["new lending"]), ("payoffs", -k["payoffs"]),
                        ("charge-offs, at balance", -k["charge-offs, at balance"]), ("scheduled repayment", -sched), ("balance 2028-12", end),
                        ("memo: charge-off dollars after severity", k["charge-off dollars after severity"])):
            rows.append({"method": f"hazards + {name}", "item": item, "amount": v})
    wk = pd.DataFrame(rows); wk.to_csv(R / "forward_walk.csv", index=False)
    print(wk.assign(bn=lambda d: (d.amount / 1e9).round(2)).drop(columns="amount").to_string())
    log("done"); raise SystemExit(0)
fv.to_csv(R / "forward_volume.csv", index=False); fb.to_csv(R / "forward_balance.csv", index=False)
if not (R / "forward_scores.csv").exists():
    (R / "forward_scores.csv").write_text("release,scored_through,quantity,scope,method,forecast,recorded,ratio,band_low,band_high,inside\n")
sha = lambda f: hashlib.sha256((R / f).read_bytes()).hexdigest()
(R / "forward_frozen.json").write_text(json.dumps({
    "frozen": "2026-12-02", "specification": "docs/loan_book_followup_round3.md, Part E",
    "volume_origin": month_label(LAST), "book_at": month_label(W1), "scenario": "Fed 2026 baseline", "hazard": "M1",
    "balance_2026_09": start_bal, "book_balance_2026_09": bT, "book_balance_2024_09": bP,
    "size_at_origin": dict(zip(PROCS, s0.round(2))), "size_growth_per_year_since_2001": dict(zip(PROCS, g2.round(5))),
    "reproduction": {"E1_dollars_max_rel_diff": d_e1, "balance_2028_12_E1_rel_diff": float(d_bal)},
    "sha256": {"forward_volume.csv": sha("forward_volume.csv"), "forward_balance.csv": sha("forward_balance.csv")}}, indent=1))
pd.set_option("display.width", 250)
print(fb.pivot(index="month", columns="method", values="balance").div(1e9).round(2).to_string())
t = fv[fv.scope == "US"].assign(year=lambda d: d.month.str[:4]).groupby(["method", "year"]).dollars.sum().unstack().div(1e9).round(2)
print(t.to_string())
log("done")
