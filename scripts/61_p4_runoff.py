"""Loan-book study, Part 1: runoff of the book at eight origins (plan: docs/loan_book_plan.md).

At each December origin T the credit-loss backtest (scripts/48_p3_backtest_v2.py) is rerun unchanged: the same
refits on months up to T, the same book and the same 24-month projection. Its charge-off forecasts must reproduce
reports/p3/r4_backtest_rolling_v2.csv before anything new is used. The projection then also carries the estimated
balance, so that forecast exits (payoff and charge-off, in balance dollars) and the remaining balance at T+12 and T+24
can be compared with the recorded ones. Benchmark R0: the share of the balance at T-h that exited over the next h
months, applied to the balance at T.

Writes reports/p4/runoff.csv, runoff_monthly.csv, runoff_checks.csv; data_work/p4/models_T{T}.pkl and
data_work/p4/runoff_loans_T{T}.parquet (per-loan projections, working files for Part 3).
"""
import sys, json, pickle, time; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from _paths import WORK, REPORTS
from mval.p3 import (ORIGINS, W1, LOG_RATE, SAMPLE_RATE, HOLDOUT_STATES, CreditDesign, macro_quarterly, macro_monthly,
                     month_label, ns_basis, AGE_KNOTS, SECTORS, balance_share)
from mval.p4 import check_plan, proc3

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"; R3 = REPORTS / "p3"
check_plan(ROOT, REPORTS)
L = json.loads((R3 / "champion.json").read_text())["lag_months"]
H = 24
T0 = time.time(); log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
cc = pd.read_parquet(WORK / "p3" / "cc.parquet"); cc["franchise"] = cc.franchise.astype(bool)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans = loans[loans.in_window].copy(); loans["franchise"] = loans.franchise.astype(bool)
loans["censor_m"] = W1
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
ref = pd.read_csv(R3 / "r4_backtest_rolling_v2.csv")

# ---------------------------------------------------------------- unchanged from scripts/48_p3_backtest_v2.py
def add_macro(p, frozen_at=None):
    mcol = lambda c, lag: mm[c].reindex((p.m - lag) if frozen_at is None else np.minimum(p.m - lag, frozen_at)).to_numpy()
    p["dur4"], p["bbb_spread"] = mcol("dur4", L), mcol("bbb_spread", L)
    p["prime"], p["dprime4"] = mcol("prime", 0), mcol("dprime4", 0)
    p["dur4_pif"] = mcol("dur4", 0)
    return p

def fit_logit(p, cause, eras=False):
    d = CreditDesign(cause, L if cause == "co" else 0, eras=eras).fit(p)
    X = d.transform(p if cause == "co" else p.assign(dur4=p.dur4_pif)); X.insert(0, "const", 1.0)
    res = sm.Logit(p.y.to_numpy(), X.to_numpy(np.float64)).fit(method="newton", maxiter=60, disp=0)
    b = pd.Series(res.params, index=X.columns); b["const"] += LOG_RATE
    return {"beta": b, "design": d, "shares": p.state.value_counts(normalize=True)}

def pred_logit(m, p, cause):
    q = p if cause == "co" else p.assign(dur4=p.dur4_pif)
    X = m["design"].transform(q)
    st_cols = [c for c in m["design"].columns if c.startswith("st_")]
    ho = ~q.state.isin(m["design"].states).to_numpy()
    if ho.any():
        X.loc[ho, st_cols] = np.array([m["shares"].get(c[3:], 0.0) for c in st_cols], np.float32)
    X.insert(0, "const", 1.0)
    return 1 / (1 + np.exp(-(X.to_numpy(np.float64) @ m["beta"].reindex(X.columns).to_numpy())))

def lookup(p):
    k = pd.DataFrame({"a": np.minimum(p.age // 12, 20), "g": p.proc, "y": p.y, "w": p.w})
    return k.groupby(["a", "g"]).apply(lambda d: (d.y * d.w).sum() / d.w.sum(), include_groups=False), \
           k.groupby(["a"]).apply(lambda d: (d.y * d.w).sum() / d.w.sum(), include_groups=False)

def pred_lookup(m, p):
    a = np.minimum(p.age // 12, 20)
    v = m[0].reindex(pd.MultiIndex.from_arrays([a, p.proc])).to_numpy()
    v2 = m[1].reindex(range(21)).ffill().bfill().reindex(a).to_numpy()
    return np.where(np.isnan(v), v2, v)

def sev_X(p):
    X = pd.DataFrame(index=p.index)
    B = ns_basis(np.clip(p.age.to_numpy(float), 1, 400), AGE_KNOTS)
    for j in range(B.shape[1]): X[f"age_ns{j}"] = B[:, j]
    X["log_amount"] = np.log(p.gross_approval.clip(1000, 1e8)); X["gty_share"] = p.gty_share
    for g in ["express", "preferred", "lowdoc", "other"]: X[f"proc_{g}"] = (p.proc == g).astype(float)
    for g in ["startup", "new", "unknown"]: X[f"bage_{g}"] = (p.bage == g).astype(float)
    for s in SECTORS + ["na"]: X[f"naics_{s}"] = (p.naics2 == s).astype(float)
    X["dur4"], X["bbb_spread"] = p.dur4, p.bbb_spread
    X.insert(0, "const", 1.0); return X

def train_rows(cause, T):
    y = f"y_{cause}"
    p = cc[(cc.m <= T) & ~cc.holdout & ((cc[y] == 1) | cc.keep)].copy()
    p["y"] = p[y].astype(int); p["w"] = np.where(p.y == 1, 1.0, 1 / SAMPLE_RATE)
    return add_macro(p)

def book_at(T):
    return loans[(np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T) & (loans.censor_m > T)].copy()

# ---------------------------------------------------------------- balances
FILLS = {"median": 0.0, "plus2": 2.0, "minus2": -2.0}

def rates(b, T):
    med = float(b.rate.median())
    return med, {f: b.rate.fillna(med + d).to_numpy() for f, d in FILLS.items()}

def bal(b, r, m):
    """Estimated balance at the end of month m (array or scalar m), zero from scheduled maturity."""
    return b.gross_approval.to_numpy() * balance_share(r, b.term.to_numpy(), np.asarray(m) - b.disb_m.to_numpy())

def recorded(b, T, r, h):
    """Recorded exits within T+1..T+h in balance dollars (at the start of the exit month) and the balance at T+h."""
    e = b.exit_m.to_numpy(); inside = e <= T + h
    xd = np.where(inside, bal(b, r, e - 1), 0.0)
    rem = np.where(inside, 0.0, bal(b, r, T + h))
    amort = bal(b, r, T) - np.where(inside, bal(b, r, e - 1), bal(b, r, T + h))
    return xd, inside, rem, amort

# ---------------------------------------------------------------- projection with balances
def project(book, T, models, frozen, R_):
    n = np.clip(np.minimum(T + H, book.censor_m.to_numpy()) - T, 0, H)
    assert (n == H).all()
    idx = np.repeat(np.arange(len(book)), n)
    step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    p = book.iloc[idx].reset_index(drop=True)
    p["m"] = T + 1 + step; p["age"] = p.m - p.disb_m; p["moy"] = (p.m % 12) + 1
    p = add_macro(p, T if frozen else None)
    gross = book.gross_approval.to_numpy(); term = book.term.to_numpy()
    bstart = {f: gross[idx] * balance_share(r[idx], term[idx], p.age.to_numpy() - 1) for f, r in R_.items()}
    bend = {h: {f: bal(book, r, T + h) for f, r in R_.items()} for h in (12, 24)}
    out = {}
    hpf1 = pred_logit(models["pif"], p, "pif")
    sev = np.clip(1 / (1 + np.exp(-(sev_X(p).to_numpy(np.float64) @ models["sev"].to_numpy()))), 0, 1)
    for name in ("M1", "M0", "M1v"):
        if name == "M1":
            hco, hpf = pred_logit(models["co"], p, "co"), hpf1
        elif name == "M1v":
            hco, hpf = pred_logit(models["co_v"], p, "co"), hpf1
        else:
            hco, hpf = pred_lookup(models["co0"], p), pred_lookup(models["pif0"], p)
        N = len(book)
        surv = np.ones(N); e_n = np.zeros(N); e_d = np.zeros(N); mon_n = np.zeros(H); mon_d = np.zeros(H)
        x_co = {f: np.zeros(N) for f in FILLS}; x_pf = {f: np.zeros(N) for f in FILLS}
        mon_xco = np.zeros(H); mon_xpf = np.zeros(H); snap = {}
        for k in range(H):
            sel = step == k
            li = idx[sel]; h1, h2 = hco[sel], hpf[sel]
            dn = surv[li] * h1; dd = dn * sev[sel] * gross[li]
            e_n[li] += dn; e_d[li] += dd; mon_n[k] = dn.sum(); mon_d[k] = dd.sum()
            dp = surv[li] * h2
            for f in FILLS:
                x_co[f][li] += dn * bstart[f][sel]; x_pf[f][li] += dp * bstart[f][sel]
            mon_xco[k] = (dn * bstart["median"][sel]).sum(); mon_xpf[k] = (dp * bstart["median"][sel]).sum()
            surv[li] *= (1 - h1 - h2).clip(0, 1)
            if k + 1 in (12, 24):
                snap[k + 1] = {"surv": surv.copy(), "x_co": {f: x_co[f].copy() for f in FILLS},
                               "x_pf": {f: x_pf[f].copy() for f in FILLS},
                               "rem": {f: surv * bend[k + 1][f] for f in FILLS}, "e_d": e_d.copy()}
        out[name] = {"e_n": e_n, "e_d": e_d, "mon_n": mon_n, "mon_d": mon_d, "mon_xco": mon_xco, "mon_xpf": mon_xpf, "snap": snap}
    return out

rows, monthly, checks = [], [], []
for T in ORIGINS:
    mco, mpf = train_rows("co", T), train_rows("pif", T)
    models = {"co": fit_logit(mco, "co"), "pif": fit_logit(mpf, "pif"), "co0": lookup(mco), "pif0": lookup(mpf),
              "co_v": fit_logit(mco, "co", eras=True)}
    co_fit = loans[(loans.status == "co") & (loans.co_m <= T) & (loans.co_m <= loans.censor_m) & ~loans.state.isin(HOLDOUT_STATES)].copy()
    co_fit["age"] = co_fit.co_m - co_fit.disb_m; co_fit["m"] = co_fit.co_m
    co_fit = add_macro(co_fit); s_y = (co_fit.co_amount / co_fit.gross_approval).clip(0, 1)
    sev_fit = sm.GLM(s_y, sev_X(co_fit), family=sm.families.Binomial()).fit()
    models["sev"] = sev_fit.params
    pickle.dump(models, open(OUT / f"models_T{T}.pkl", "wb"))
    book = book_at(T)
    med, R_ = rates(book, T)
    ho = book.state.isin(HOLDOUT_STATES).to_numpy()
    p3g = proc3(book.proc).to_numpy()
    act_co = (book.status == "co") & (book.co_m <= T + H) & (book.co_m <= book.censor_m)
    actual_d = (book.co_amount.where(act_co, 0)).sum()
    per_loan = pd.DataFrame({"loan_id": book.loan_id.to_numpy(), "proc3": p3g, "holdout": ho,
                             "bal_T": bal(book, R_["median"], T)})
    for frozen in (False, True):
        o = project(book, T, models, frozen, R_)
        mac = "held at origin" if frozen else "realised"
        # reproduction of the published charge-off backtest
        for name in ("M1", "M0", "M1v"):
            if name == "M0" and frozen:
                continue
            r0 = ref[(ref.origin == month_label(T)) & (ref.model == name) & (ref.macro == mac)].iloc[0]
            got = {"book_loans": len(book), "book_amount": book.gross_approval.sum(), "pred_dollars": o[name]["e_d"].sum(),
                   "pred_n": o[name]["e_n"].sum(), "actual_dollars": actual_d}
            rel = {k: abs(v / r0[k] - 1) for k, v in got.items()}
            checks.append({"origin": month_label(T), "model": name, "macro": mac, **{f"rel_diff_{k}": v for k, v in rel.items()}})
            if max(rel.values()) > 1e-6:
                raise SystemExit(f"does not reproduce r4_backtest_rolling_v2 at {month_label(T)} {name} {mac}: {rel}")
        for name in ("M1", "M1v", "M0"):
            if name == "M0" and frozen:
                continue
            for h in (12, 24):
                s = o[name]["snap"][h]
                for f in FILLS:
                    xd, inside, rem, amort = recorded(book, T, R_[f], h)
                    pred_x = s["x_co"][f] + s["x_pf"][f]
                    for scope, msk in (("all", np.ones(len(book), bool)), ("hold-out states", ho)):
                        rows.append({"origin": month_label(T), "model": name, "macro": mac, "horizon": h, "rate_fill": f,
                                     "scope": scope, "rate_fill_value": med + FILLS[f], "book_loans": int(msk.sum()),
                                     "book_balance": bal(book, R_[f], T)[msk].sum(),
                                     "pred_exit": pred_x[msk].sum(), "pred_exit_payoff": s["x_pf"][f][msk].sum(),
                                     "pred_exit_chargeoff": s["x_co"][f][msk].sum(), "act_exit": xd[msk].sum(),
                                     "act_exit_payoff": xd[msk & (book.status == "pif").to_numpy()].sum(),
                                     "act_exit_chargeoff": xd[msk & (book.status == "co").to_numpy()].sum(),
                                     "pred_remaining_loans": s["surv"][msk].sum(), "act_remaining_loans": int((~inside)[msk].sum()),
                                     "pred_remaining_balance": s["rem"][f][msk].sum(), "act_remaining_balance": rem[msk].sum(),
                                     "act_amortisation": amort[msk].sum()})
                    if f == "median":
                        per_loan[f"rem{h}_{name}_{'held' if frozen else 'real'}"] = s["rem"]["median"]
                        if h == 24:
                            per_loan[f"co24_{name}_{'held' if frozen else 'real'}"] = s["e_d"]
            if not frozen and name in ("M1", "M1v"):
                xd, inside, rem, amort = recorded(book, T, R_["median"], H)
                e = book.exit_m.to_numpy()
                for k in range(H):
                    mk = e == T + 1 + k
                    monthly.append({"origin": month_label(T), "model": name, "month": month_label(T + 1 + k),
                                    "pred_exit_payoff": o[name]["mon_xpf"][k], "pred_exit_chargeoff": o[name]["mon_xco"][k],
                                    "act_exit_payoff": xd[mk & (book.status == "pif").to_numpy()].sum(),
                                    "act_exit_chargeoff": xd[mk & (book.status == "co").to_numpy()].sum()})
    for h in (12, 24):
        xd, inside, rem, amort = recorded(book, T, R_["median"], h)
        per_loan[f"act_rem{h}"] = rem
    per_loan["act_co24"] = book.co_amount.where(act_co, 0).to_numpy()
    per_loan.to_parquet(OUT / f"runoff_loans_T{T}.parquet")
    # benchmark R0: run rate from T-h
    for h in (12, 24):
        b0 = book_at(T - h); _, R0 = rates(b0, T - h)
        xd0, _, _, _ = recorded(b0, T - h, R0["median"], h)
        share = xd0.sum() / bal(b0, R0["median"], T - h).sum()
        xd, inside, rem, amort = recorded(book, T, R_["median"], h)
        bT = bal(book, R_["median"], T)
        for scope, msk in (("all", np.ones(len(book), bool)), ("hold-out states", ho)):
            rows.append({"origin": month_label(T), "model": "R0 run rate", "macro": "none", "horizon": h, "rate_fill": "median",
                         "scope": scope, "rate_fill_value": med, "book_loans": int(msk.sum()), "book_balance": bT[msk].sum(),
                         "pred_exit": share * bT[msk].sum(), "act_exit": xd[msk].sum(), "run_rate_share": share,
                         "act_remaining_balance": rem[msk].sum(), "act_amortisation": amort[msk].sum()})
    last = pd.DataFrame(rows)
    q = last[(last.origin == month_label(T)) & (last.horizon == 24) & (last.rate_fill == "median") & (last.scope == "all")]
    log(month_label(T), "book", len(book), "| exit ratio 24m:",
        {f"{r.model}/{r.macro[:4]}": round(r.pred_exit / r.act_exit, 3) for r in q.itertuples()})

res = pd.DataFrame(rows)
res["exit_ratio"] = res.pred_exit / res.act_exit
res["remaining_balance_ratio"] = res.pred_remaining_balance / res.act_remaining_balance
res["stock_flow_gap"] = res.book_balance - res.act_amortisation - res.act_exit - res.act_remaining_balance
res.to_csv(R / "runoff.csv", index=False)
pd.DataFrame(monthly).to_csv(R / "runoff_monthly.csv", index=False)
pd.DataFrame(checks).to_csv(R / "runoff_checks.csv", index=False)
log("stock-flow gap, max |gap| / balance:", float((res.stock_flow_gap.abs() / res.book_balance).max()))
log("done")
