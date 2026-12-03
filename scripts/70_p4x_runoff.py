"""Loan-book study, exploration after the registered results (docs/loan_book_followup_round1.md): payoff-hazard and
charge-off-hazard candidates at December origins. Not part of the plan; nothing in reports/p4 is touched.

Usage: python scripts/70_p4x_runoff.py dev      (the eight registered origins, development set)
       python scripts/70_p4x_runoff.py check    (December origins of even years 2010..2022, check set)
Writes reports/p4x/runoff_{set}.csv (exit dollars and remaining balance by payoff candidate),
runoff_bands_{set}.csv (payoff dollars by months to maturity), chargeoff_age_{set}.csv (charge-offs by age band,
book and loans disbursed in T+1..T+24), recal_{set}.csv (trailing factors).
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import sys, json, time, pickle; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
import statsmodels.api as sm
from _paths import WORK, REPORTS
from mval.p3 import (ORIGINS, W1, LOG_RATE, SAMPLE_RATE, HOLDOUT_STATES, CreditDesign, macro_quarterly, macro_monthly,
                     month_label, ns_basis, AGE_KNOTS, SECTORS, balance_share, start_survival, mi)
from mval.p4 import proc3

R = REPORTS / "p4x"; R.mkdir(exist_ok=True); R3 = REPORTS / "p3"; OUT = WORK / "p4x"; OUT.mkdir(exist_ok=True)
L = json.loads((R3 / "champion.json").read_text())["lag_months"]
H = 24
SETS = {"dev": ORIGINS, "check": [mi(y, 12) for y in (2010, 2012, 2014, 2016, 2018, 2020, 2022)]}
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
cc = pd.read_parquet(WORK / "p3" / "cc.parquet"); cc["franchise"] = cc.franchise.astype(bool)
ALL = pd.read_parquet(WORK / "p3" / "loans.parquet"); ALL["franchise"] = ALL.franchise.astype(bool)
ALL["exit_m"] = np.where(ALL.status == "pif", ALL.pif_m, np.where(ALL.status == "co", ALL.co_m, 10**6))
loans = ALL[ALL.in_window].copy()
PIF = ["B", "NM", "IA", "AW", "RC", "RCg", "AWRC"]
BANDS = [-10**6, 0, 12, 36, 84, 10**6]; BLAB = ["past maturity", "1-12", "13-36", "37-84", "over 84"]
ABANDS = [0, 12, 24, 60, 10**6]; ALAB = ["1-12", "13-24", "25-60", "over 60"]
KBANDS = [0, 24, 60, 10**6]                                   # recalibration bands of the charge-off hazard
CAP = (0.25, 4.0)


class NoMacro(CreditDesign):
    def macro_cols(self):
        return []


class AmountAge(CreditDesign):
    def _raw(self, p):
        X = super()._raw(p)
        la = X["log_amount"] - 11.5
        for c in [c for c in X.columns if c.startswith("age_ns")]:
            X[f"la_{c}"] = la * X[c]
        return X


def add_macro(p, frozen_at=None):                               # as scripts/48 and 61
    mcol = lambda c, lag: mm[c].reindex((p.m - lag) if frozen_at is None else np.minimum(p.m - lag, frozen_at)).to_numpy()
    p["dur4"], p["bbb_spread"] = mcol("dur4", L), mcol("bbb_spread", L)
    p["prime"], p["dprime4"] = mcol("prime", 0), mcol("dprime4", 0)
    p["dur4_pif"] = mcol("dur4", 0)
    return p


def fit_logit(p, cause, eras=False, cls=CreditDesign, weights=None):
    d = cls(cause, L if cause == "co" else 0, eras=eras).fit(p)
    X = d.transform(p if cause == "co" else p.assign(dur4=p.dur4_pif)); X.insert(0, "const", 1.0)
    if weights is None:
        res = sm.Logit(p.y.to_numpy(), X.to_numpy(np.float64)).fit(method="newton", maxiter=60, disp=0)
    else:
        res = sm.GLM(p.y.to_numpy(), X.to_numpy(np.float64), family=sm.families.Binomial(), freq_weights=weights).fit(maxiter=100)
    b = pd.Series(np.asarray(res.params), index=X.columns); b["const"] += LOG_RATE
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
    return loans[(np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()


def bal(df, r, m):
    age = np.asarray(m) - df.disb_m.to_numpy()
    return np.where(age >= 0, df.gross_approval.to_numpy() * balance_share(r, df.term.to_numpy(), np.maximum(age, 0)), 0.0)


def expand(df, T):
    """Loan-months from max(T+1, first disbursement + 1) to T+H, grouped by loan and ordered by month."""
    df = df.reset_index(drop=True)
    s0 = np.maximum(T + 1, df.disb_m.to_numpy() + 1)
    n = np.clip(T + H - s0 + 1, 0, None)
    loc = np.repeat(np.arange(len(df)), n)
    step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
    p = df.iloc[loc].reset_index(drop=True)
    p["m"] = s0[loc] + step; p["age"] = p.m - p.disb_m; p["moy"] = (p.m % 12) + 1
    return df, add_macro(p), loc


def one_origin(T):
    t0 = time.time(); lab = month_label(T)
    mco, mpf = train_rows("co", T), train_rows("pif", T)
    M = {"co": fit_logit(mco, "co"), "co_v": fit_logit(mco, "co", eras=True), "B": fit_logit(mpf, "pif"),
         "NM": fit_logit(mpf, "pif", cls=NoMacro), "IA": fit_logit(mpf, "pif", cls=AmountAge),
         "AW": fit_logit(mpf, "pif", weights=(mpf.gross_approval / mpf.gross_approval.mean()).to_numpy())}
    co_fit = loans[(loans.status == "co") & (loans.co_m <= T) & ~loans.state.isin(HOLDOUT_STATES)].copy()
    co_fit["age"] = co_fit.co_m - co_fit.disb_m; co_fit["m"] = co_fit.co_m
    co_fit = add_macro(co_fit)
    sev_b = sm.GLM((co_fit.co_amount / co_fit.gross_approval).clip(0, 1), sev_X(co_fit), family=sm.families.Binomial()).fit().params
    book = book_at(T); med = float(book.rate.median())

    # ---------------- trailing factors, from months up to T only
    recal = []
    tr = mpf[mpf.m > T - 12]
    tb = tr.gross_approval.to_numpy() * balance_share(tr.rate.fillna(med).to_numpy(), tr.term.to_numpy(), tr.age.to_numpy() - 1)
    g3 = proc3(tr.proc).to_numpy()
    K = {}
    for v in ("B", "AW"):
        h = pred_logit(M[v], tr, "pif"); exp_d = tr.w.to_numpy() * h * tb; act_d = tr.y.to_numpy() * tb
        K[v] = float(np.clip(act_d.sum() / exp_d.sum(), *CAP))
        recal.append({"origin": lab, "hazard": "payoff", "base": v, "group": "all", "k": act_d.sum() / exp_d.sum(), "recorded": act_d.sum()})
        if v == "B":
            Kg = {}
            for g in np.unique(g3):
                s = g3 == g
                Kg[g] = float(np.clip(act_d[s].sum() / exp_d[s].sum(), *CAP))
                recal.append({"origin": lab, "hazard": "payoff", "base": v, "group": g, "k": act_d[s].sum() / exp_d[s].sum(), "recorded": act_d[s].sum()})
    tc = mco[mco.m > T - 24]
    kb = np.digitize(tc.age.to_numpy(), KBANDS[1:-1], right=True)                  # 0: 1-24, 1: 25-60, 2: over 60
    KA = {}
    for v in ("co", "co_v"):
        h = pred_logit(M[v], tc, "co"); e = tc.w.to_numpy() * h; a = tc.y.to_numpy()
        k_all = a.sum() / e.sum(); ks = []
        for b in range(3):
            s = kb == b
            k = a[s].sum() / e[s].sum() if a[s].sum() >= 20 else k_all             # fewer than 20 events: the overall factor
            ks.append(float(np.clip(k, *CAP)))
            recal.append({"origin": lab, "hazard": "charge-off", "base": v, "group": ["1-24", "25-60", "over 60"][b], "k": k, "recorded": a[s].sum()})
        KA[v] = np.array(ks)

    pickle.dump({"co": M["co"], "co_v": M["co_v"], "pif": M["B"], "sev": sev_b, "k_payoff": K["B"]}, open(OUT / f"models_T{T}.pkl", "wb"))

    # ---------------- the book at T
    book, p, loc = expand(book, T)
    N = len(book); r = book.rate.fillna(med).to_numpy(); g = book.gross_approval.to_numpy()
    bstart = g[loc] * balance_share(r[loc], book.term.to_numpy()[loc], p.age.to_numpy() - 1)
    sev = np.clip(1 / (1 + np.exp(-(sev_X(p).to_numpy(np.float64) @ sev_b.to_numpy()))), 0, 1)
    hco = {"M1": pred_logit(M["co"], p, "co"), "M1v": pred_logit(M["co_v"], p, "co")}
    pk = np.digitize(p.age.to_numpy(), KBANDS[1:-1], right=True)
    hco["M1a"] = np.clip(hco["M1"] * KA["co"][pk], 0, 1); hco["M1va"] = np.clip(hco["M1v"] * KA["co_v"][pk], 0, 1)
    hb = {v: pred_logit(M[v], p, "pif") for v in ("B", "NM", "IA", "AW")}
    gp = proc3(p.proc).to_numpy()
    hb["RC"] = np.clip(hb["B"] * K["B"], 0, 1)
    hb["RCg"] = np.clip(hb["B"] * np.array([Kg.get(x, K["B"]) for x in np.unique(gp)])[np.unique(gp, return_inverse=True)[1]], 0, 1)
    hb["AWRC"] = np.clip(hb["AW"] * K["AW"], 0, 1)
    e = book.exit_m.to_numpy(); inside = e <= T + H
    is_pif = (book.status == "pif").to_numpy(); is_co = (book.status == "co").to_numpy()
    xb = np.where(inside, bal(book, r, e - 1), 0.0)
    act = {"act_exit_payoff": xb[is_pif].sum(), "act_exit_chargeoff_balance": xb[is_co].sum(),
           "act_chargeoff_dollars": book.co_amount.where(inside & is_co, 0).sum(),
           "act_remaining_balance": np.where(inside, 0.0, bal(book, r, T + H)).sum(), "book_balance": bal(book, r, T).sum()}
    band = pd.cut(book.term - (T - book.disb_m), BANDS, labels=False, right=True).to_numpy()
    rows, bands = [], []
    last = p.m.to_numpy() == T + H
    for cm in ("M1", "M1v"):
        for v in PIF:
            sprev, _, _ = start_survival(loc, hco[cm], hb[v])
            send = sprev * np.clip(1 - hco[cm] - hb[v], 0, 1)
            xpf = np.bincount(loc, sprev * hb[v] * bstart, N); xco = np.bincount(loc, sprev * hco[cm] * bstart, N)
            cod = (sprev * hco[cm] * sev * g[loc]).sum()
            surv = np.zeros(N); surv[loc[last]] = send[last]
            rows.append({"origin": lab, "chargeoff": cm, "payoff": v, **act, "pred_exit_payoff": xpf.sum(),
                         "pred_exit_chargeoff_balance": xco.sum(), "pred_chargeoff_dollars": cod,
                         "pred_remaining_balance": (surv * bal(book, r, T + H)).sum()})
            if cm == "M1":
                for b in range(5):
                    s = band == b
                    bands.append({"origin": lab, "payoff": v, "band": BLAB[b], "pred_payoff_dollars": xpf[s].sum(),
                                  "act_payoff_dollars": xb[s & is_pif].sum()})
    # benchmark R0 (run rate from T-24), as registered
    b0 = book_at(T - H); r0 = b0.rate.fillna(float(b0.rate.median())).to_numpy(); e0 = b0.exit_m.to_numpy()
    share = np.where(e0 <= T, bal(b0, r0, e0 - 1), 0.0).sum() / bal(b0, r0, T - H).sum()
    rows.append({"origin": lab, "chargeoff": "none", "payoff": "R0 run rate", **act, "pred_exit_total": share * act["book_balance"]})

    # ---------------- charge-offs by age band: the book, and the loans actually disbursed in T+1..T+24
    ages = []
    nv = (ALL.end_m > ALL.disb_m) & ~(ALL.disb_m < ALL.approval_m - 12)
    new = ALL[nv & (ALL.disb_m > T) & (ALL.disb_m <= T + H)].copy()
    new, pn, locn = expand(new, T)
    sevn = np.clip(1 / (1 + np.exp(-(sev_X(pn).to_numpy(np.float64) @ sev_b.to_numpy()))), 0, 1)
    hn = {"M1": pred_logit(M["co"], pn, "co"), "M1v": pred_logit(M["co_v"], pn, "co")}
    pkn = np.digitize(pn.age.to_numpy(), KBANDS[1:-1], right=True)
    hn["M1a"] = np.clip(hn["M1"] * KA["co"][pkn], 0, 1); hn["M1va"] = np.clip(hn["M1v"] * KA["co_v"][pkn], 0, 1)
    hpn = pred_logit(M["B"], pn, "pif")
    for part, df_, pp, lc, hh, hp, sv in (("book", book, p, loc, hco, hb["B"], sev), ("new", new, pn, locn, hn, hpn, sevn)):
        ab = np.digitize(pp.age.to_numpy(), ABANDS[1:-1], right=True)
        e_ = df_.exit_m.to_numpy(); co_in = (df_.status == "co").to_numpy() & (e_ <= T + H) & (e_ > T)
        aco = np.digitize(np.where(co_in, e_ - df_.disb_m.to_numpy(), 1), ABANDS[1:-1], right=True)
        gg = df_.gross_approval.to_numpy()[lc]
        for cm, h_ in hh.items():
            sprev, _, _ = start_survival(lc, h_, hp)
            cn = sprev * h_; cd = cn * sv * gg
            for b in range(4):
                s = ab == b; sa = co_in & (aco == b)
                ages.append({"origin": lab, "part": part, "chargeoff": cm, "age_band": ALAB[b], "pred_n": cn[s].sum(),
                             "pred_dollars": cd[s].sum(), "act_n": int(sa.sum()), "act_dollars": df_.co_amount.where(sa, 0).sum()})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return rows, bands, ages, recal


if __name__ == "__main__":
    which = sys.argv[1]
    with Pool(len(SETS[which])) as pool:
        res = pool.map(one_origin, SETS[which])
    d = pd.DataFrame([r for x in res for r in x[0]])
    d["pred_exit_registered"] = d.pred_exit_payoff + d.pred_exit_chargeoff_balance
    d.loc[d.payoff == "R0 run rate", "pred_exit_registered"] = d.pred_exit_total
    d["exit_ratio"] = d.pred_exit_registered / (d.act_exit_payoff + d.act_exit_chargeoff_balance)
    d["exit_ratio_chargeoff_dollars"] = (d.pred_exit_payoff + d.pred_chargeoff_dollars) / (d.act_exit_payoff + d.act_chargeoff_dollars)
    d["payoff_ratio"] = d.pred_exit_payoff / d.act_exit_payoff
    d["remaining_balance_ratio"] = d.pred_remaining_balance / d.act_remaining_balance
    d.drop(columns=["pred_exit_total"]).to_csv(R / f"runoff_{which}.csv", index=False)
    b = pd.DataFrame([r for x in res for r in x[1]]); b["ratio"] = b.pred_payoff_dollars / b.act_payoff_dollars
    b.to_csv(R / f"runoff_bands_{which}.csv", index=False)
    a = pd.DataFrame([r for x in res for r in x[2]]); a.to_csv(R / f"chargeoff_age_{which}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[3]]).to_csv(R / f"recal_{which}.csv", index=False)
    pd.set_option("display.width", 250)
    q = d[d.chargeoff.isin(["M1", "none"])]
    print(q.pivot(index="origin", columns="payoff", values="exit_ratio").round(3).to_string())
    m = lambda c: q.assign(e=np.abs(np.log(q[c]))).groupby("payoff").e.mean().round(3)
    print(pd.DataFrame({"mean_abs_log_exit": m("exit_ratio"), "within_0.85_1.15": q.assign(w=q.exit_ratio.between(0.85, 1.15)).groupby("payoff").w.sum()}).to_string())
