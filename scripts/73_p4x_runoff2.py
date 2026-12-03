"""Loan-book study, exploration round 2 (docs/loan_book_followup_round2.md): payoff candidates ER, CR, CRA, RCh, CRAh and
the charge-off candidate M1vi. Not part of the plan; nothing in reports/p4 is touched. Helpers come from
scripts/70_p4x_runoff.py, loaded as a module.

Usage: python scripts/73_p4x_runoff2.py dev     (fifteen December origins 2009..2023)
       python scripts/73_p4x_runoff2.py check   (June origins 2010..2023)
Writes reports/p4x/r2_runoff_{set}.csv, r2_chargeoff_new_{set}.csv, r2_coef_{set}.csv; data_work/p4x/r2_models_T{T}.pkl.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import sys, time, pickle, warnings, importlib.util; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
import statsmodels.api as sm
from mval.p4x import AmountAge, Cre, CreAmount
from mval.p3 import month_label, mi, balance_share, start_survival, HOLDOUT_STATES

spec = importlib.util.spec_from_file_location("p4x_runoff", Path("scripts") / "70_p4x_runoff.py")
X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
R, OUT, H, CAP = X.R, X.OUT, X.H, X.CAP
warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
SETS = {"dev": [mi(y, 12) for y in range(2009, 2024)], "check": [mi(y, 6) for y in range(2010, 2024)]}
PIF = ["B", "RC", "ER", "CR", "CRA", "RCh", "CRAh"]

# 4-quarter log change of the commercial real estate price index, monthly (each month takes its quarter's value)
_f = pd.read_csv("data_external/fed2026/2026_Final_Historic_Domestic.csv")
_q = _f["Date"].str.extract(r"(\d{4}) Q(\d)").astype(int)
_c = np.log(_f["Commercial Real Estate Price Index (Level)"]).diff(4)
CRE = pd.Series({mi(int(y), int((q - 1) * 3 + 1 + k)): v for y, q, v in zip(_q[0], _q[1], _c) for k in range(3)})


def add_cre(p):
    p["cre4"] = CRE.reindex(p.m).to_numpy()
    assert not np.isnan(p.cre4.to_numpy()).any()
    return p


def one_origin(T):
    t0 = time.time(); lab = month_label(T)
    mco, mpf = add_cre(X.train_rows("co", T)), add_cre(X.train_rows("pif", T))
    M = {"co": X.fit_logit(mco, "co"), "co_v": X.fit_logit(mco, "co", eras=True),
         "co_vi": X.fit_logit(mco, "co", eras=True, cls=AmountAge), "B": X.fit_logit(mpf, "pif"),
         "ER": X.fit_logit(mpf, "pif", eras=True), "CR": X.fit_logit(mpf, "pif", cls=Cre), "CRA": X.fit_logit(mpf, "pif", cls=CreAmount)}
    coef = [{"origin": lab, "model": v, "term": c, "beta": float(M[v]["beta"][c])} for v in ("CR", "CRA") for c in M[v]["beta"].index
            if c in ("cre4", "cre4_la", "prime", "dprime4", "dur4")]
    loans = X.loans
    co_fit = loans[(loans.status == "co") & (loans.co_m <= T) & ~loans.state.isin(HOLDOUT_STATES)].copy()
    co_fit["age"] = co_fit.co_m - co_fit.disb_m; co_fit["m"] = co_fit.co_m
    co_fit = X.add_macro(co_fit)
    sev_b = sm.GLM((co_fit.co_amount / co_fit.gross_approval).clip(0, 1), X.sev_X(co_fit), family=sm.families.Binomial()).fit().params
    book = X.book_at(T); med = float(book.rate.median())
    tr = mpf[mpf.m > T - 12]
    tb = tr.gross_approval.to_numpy() * balance_share(tr.rate.fillna(med).to_numpy(), tr.term.to_numpy(), tr.age.to_numpy() - 1)
    K = {}
    for v in ("B", "CRA"):
        h = X.pred_logit(M[v], tr, "pif")
        K[v] = float(np.clip((tr.y.to_numpy() * tb).sum() / (tr.w.to_numpy() * h * tb).sum(), *CAP))
    pickle.dump({"models": M, "sev": sev_b, "K": K}, open(OUT / f"r2_models_T{T}.pkl", "wb"))

    book, p, loc = X.expand(book, T); p = add_cre(p)
    N = len(book); r = book.rate.fillna(med).to_numpy(); g = book.gross_approval.to_numpy()
    bstart = g[loc] * balance_share(r[loc], book.term.to_numpy()[loc], p.age.to_numpy() - 1)
    sev = np.clip(1 / (1 + np.exp(-(X.sev_X(p).to_numpy(np.float64) @ sev_b.to_numpy()))), 0, 1)
    hco = {"M1": X.pred_logit(M["co"], p, "co"), "M1v": X.pred_logit(M["co_v"], p, "co")}
    hb = {v: X.pred_logit(M[v], p, "pif") for v in ("B", "ER", "CR", "CRA")}
    hb["RC"] = np.clip(hb["B"] * K["B"], 0, 1); hb["RCh"] = np.clip(hb["B"] * np.sqrt(K["B"]), 0, 1)
    hb["CRAh"] = np.clip(hb["CRA"] * np.sqrt(K["CRA"]), 0, 1)
    e = book.exit_m.to_numpy(); inside = e <= T + H
    is_pif = (book.status == "pif").to_numpy(); is_co = (book.status == "co").to_numpy()
    xb = np.where(inside, X.bal(book, r, e - 1), 0.0)
    act = {"act_exit_payoff": xb[is_pif].sum(), "act_exit_chargeoff_balance": xb[is_co].sum(),
           "act_chargeoff_dollars": book.co_amount.where(inside & is_co, 0).sum(),
           "act_remaining_balance": np.where(inside, 0.0, X.bal(book, r, T + H)).sum(), "book_balance": X.bal(book, r, T).sum()}
    rows = []; last = p.m.to_numpy() == T + H
    for cm in ("M1", "M1v"):
        for v in PIF:
            sprev, _, _ = start_survival(loc, hco[cm], hb[v])
            send = sprev * np.clip(1 - hco[cm] - hb[v], 0, 1)
            surv = np.zeros(N); surv[loc[last]] = send[last]
            rows.append({"origin": lab, "chargeoff": cm, "payoff": v, **act, "k_B": K["B"], "k_CRA": K["CRA"],
                         "pred_exit_payoff": (sprev * hb[v] * bstart).sum(), "pred_exit_chargeoff_balance": (sprev * hco[cm] * bstart).sum(),
                         "pred_chargeoff_dollars": (sprev * hco[cm] * sev * g[loc]).sum(),
                         "pred_remaining_balance": (surv * X.bal(book, r, T + H)).sum()})
    b0 = X.book_at(T - H); r0 = b0.rate.fillna(float(b0.rate.median())).to_numpy(); e0 = b0.exit_m.to_numpy()
    share = np.where(e0 <= T, X.bal(b0, r0, e0 - 1), 0.0).sum() / X.bal(b0, r0, T - H).sum()
    rows.append({"origin": lab, "chargeoff": "none", "payoff": "R0 run rate", **act, "pred_exit_total": share * act["book_balance"]})

    # charge-offs of the loans actually disbursed in T+1..T+24
    A = X.ALL
    nv = (A.end_m > A.disb_m) & ~(A.disb_m < A.approval_m - 12)
    new, pn, locn = X.expand(A[nv & (A.disb_m > T) & (A.disb_m <= T + H)].copy(), T); pn = add_cre(pn)
    sevn = np.clip(1 / (1 + np.exp(-(X.sev_X(pn).to_numpy(np.float64) @ sev_b.to_numpy()))), 0, 1)
    hpn = X.pred_logit(M["B"], pn, "pif"); gg = new.gross_approval.to_numpy()[locn]
    e_ = new.exit_m.to_numpy(); co_in = (new.status == "co").to_numpy() & (e_ <= T + H) & (e_ > T)
    young = []
    for cm, key in (("M1", "co"), ("M1v", "co_v"), ("M1vi", "co_vi")):
        h_ = X.pred_logit(M[key], pn, "co"); sprev, _, _ = start_survival(locn, h_, hpn)
        young.append({"origin": lab, "chargeoff": cm, "pred_n": (sprev * h_).sum(), "pred_dollars": (sprev * h_ * sevn * gg).sum(),
                      "act_n": int(co_in.sum()), "act_dollars": new.co_amount.where(co_in, 0).sum(), "new_loans": len(new),
                      "new_gross": new.gross_approval.sum()})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return rows, young, coef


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
    d.drop(columns=["pred_exit_total"]).to_csv(R / f"r2_runoff_{which}.csv", index=False)
    y = pd.DataFrame([r for x in res for r in x[1]]); y["count_ratio"] = y.pred_n / y.act_n; y["dollar_ratio"] = y.pred_dollars / y.act_dollars
    y.to_csv(R / f"r2_chargeoff_new_{which}.csv", index=False)
    pd.DataFrame([r for x in res for r in x[2]]).to_csv(R / f"r2_coef_{which}.csv", index=False)
    pd.set_option("display.width", 250)
    q = d[d.chargeoff.isin(["M1", "none"])]
    for c, (lo, hi) in (("exit_ratio", (0.85, 1.15)), ("remaining_balance_ratio", (0.90, 1.10))):
        t = q.pivot(index="origin", columns="payoff", values=c)
        print(c); print(t.round(3).to_string())
        print(pd.DataFrame({"mean_abs_log": np.abs(np.log(t)).mean().round(5), "within": t.apply(lambda s: s.between(lo, hi).sum())}).T.to_string())
    print(y.pivot(index="origin", columns="chargeoff", values="count_ratio").round(2).to_string())
    print(y.pivot(index="origin", columns="chargeoff", values="dollar_ratio").round(2).to_string())
    print("mean abs log, counts:", np.abs(np.log(y.pivot(index="origin", columns="chargeoff", values="count_ratio"))).mean().round(3).to_dict(),
          "dollars:", np.abs(np.log(y.pivot(index="origin", columns="chargeoff", values="dollar_ratio"))).mean().round(3).to_dict())
