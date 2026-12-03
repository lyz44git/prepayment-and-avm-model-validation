"""Loan-book study, round 4, Parts A and D (docs/loan_book_followup_round4.md): the balance at each quarter-end T+3 ... T+24
and by processing group at the 29 origins of round 3, and at 2024-06, an origin no earlier round scored.
Not part of the plan; nothing in reports/p4 is touched.

Assembly as scripts/76_p4x_book3.py (registered payoff hazard B and charge-off hazard M1, realised macro path, models
of scripts/73_p4x_runoff2.py). For 2024-06 the hazards are fitted with the functions of scripts/70_p4x_runoff.py, as script 73 fits them, and
the volume forecasts with the functions of scripts 62 and 71 (scripts/_p4x_vol.py). The US ratios at T+24 of round 3 are reproduced before
anything is written.

Writes reports/p4x/r4_book_quarterly.csv, r4_book_by_group.csv, r4_volume_quarterly.csv; data_work/p4x/volume_new.pkl, r4_models_T*.pkl.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import sys, json, pickle, time, importlib.util; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import W1, macro_quarterly, macro_monthly, month_label, mi
from mval.p4 import V0, ORIGINS_DEC, CELLS, PROCS, cell_of, proc3, node_names
from mval.p4book import Projector, bal_at

R = REPORTS / "p4x"; OUT = WORK / "p4"; OUTX = WORK / "p4x"
L = json.loads((REPORTS / "p3" / "champion.json").read_text())["lag_months"]
LAST = json.loads((REPORTS / "p4" / "recording_check.json").read_text())["last_complete_m"]
H = 24; QS = list(range(3, H + 1, 3))
NEW = mi(2024, 6); NEW_SET = "2024-06, not scored before"
SETS = {"registered Decembers": ORIGINS_DEC, "even-year Decembers": [mi(y, 12) for y in range(2010, 2023, 2)],
        "June origins": [mi(y, 6) for y in range(2010, 2024)], NEW_SET: [NEW]}
SET_OF = {T: s for s, v in SETS.items() for T in v}
ALL = sorted(SET_OF)
assert NEW + H <= LAST
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["cell"] = cell_of(loans.proc, loans.state); loans["proc3"] = proc3(loans.proc)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
GROUP = np.array([PROCS.index(p) for p, _ in CELLS])
LEAF0 = len(node_names()) - len(CELLS)
vc = pd.read_parquet(OUT / "volume_cells.parquet")
D = vc["dollars"].reindex(columns=CELLNAMES); C = vc["count"].reindex(columns=CELLNAMES)
FIRST = V0 + 11
TREND, FLAT = "trend: book balance plus its 24-month change", "no change: book balance at T"


def size(T):
    d = D.loc[T - 11:T].to_numpy().sum(0); c = C.loc[T - 11:T].to_numpy().sum(0)
    return np.array([d[GROUP == g].sum() / c[GROUP == g].sum() for g in range(len(PROCS))])


def volumes(T):
    """27 x 24 forecasts of dollars by method, and of counts (E1), at origin T."""
    if T == NEW:
        F = pickle.load(open(OUTX / "volume_new.pkl", "rb"))
        v = {m: F[(T, m)][LEAF0:, :H] for m in ("V2a", "E1", "S1", "C1")}; cnt = F[(T, "E1_count")][LEAF0:, :H]
    else:
        VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]; VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
        v = {"V2a": VF[(T, "dollars", "V2a", "MinT")][LEAF0:, :H], "E1": VF[(T, "dollars", "E1", "MinT")][LEAF0:, :H],
             "S1": VX[(T, "S1")][LEAF0:, :H], "C1": VX[(T, "C1")][LEAF0:, :H]}
        cnt = VF[(T, "count", "E1", "MinT")][LEAF0:, :H]
    s = size(T); g2 = np.log(s / size(FIRST)) / ((T - FIRST) / 12)
    v["K2"] = cnt * (s[:, None] * np.exp(g2[:, None] * (np.arange(1, H + 1) / 12)[None, :]))[GROUP]     # as scripts/75_p4x_volume3.py
    return v, cnt


def book_at(T):
    b = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    b["rate_f"] = b.rate.fillna(float(b.rate.median()))
    return b


def by_group(values, groups):
    return np.array([values[(groups == p).to_numpy()].sum() for p in PROCS])


def one_origin(T):
    t0 = time.time(); lab = month_label(T); st = SET_OF[T]
    S_ = pickle.load(open(OUTX / (f"r4_models_T{T}.pkl" if T == NEW else f"r2_models_T{T}.pkl"), "rb")); M = S_["models"]
    book = book_at(T); med = float(book.rate.median())
    nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
    m0 = loans[nv & (loans.disb_m == T)].copy()
    new = loans[nv & (loans.disb_m > T) & (loans.disb_m <= T + H)].copy()
    tmpl = loans[nv & (loans.disb_m >= T - 11) & (loans.disb_m <= T)].copy()
    for d_ in (m0, new, tmpl):
        d_["rate_f"] = d_.rate.fillna(med)
    clones = []
    for ci, c in enumerate(CELLNAMES):
        t_c = tmpl[tmpl.cell == c]
        if len(t_c) < 30:
            t_c = tmpl[tmpl.proc3 == c.split("|")[0]]
        for j in range(H):
            d = t_c.copy(); d["disb_m"] = T + 1 + j; d["ci"] = ci; d["ki"] = j; d["G"] = t_c.gross_approval.sum()
            clones.append(d)
    cl = pd.concat(clones, ignore_index=True)
    allr = pd.concat([book, m0, new], ignore_index=True); e = allr.exit_m.to_numpy()
    models = {"co": M["co"], "co_v": M["co_v"], "pif": M["B"], "sev": S_["sev"]}
    PJ = Projector(mm, L); snaps = tuple(T + q for q in QS)
    rb = PJ.run(book, T + 1, T + H, models, names=("M1",), snaps=snaps)["M1"]["snap"]
    rm = PJ.run(m0, T + 1, T + H, models, names=("M1",), snaps=snaps)["M1"]["snap"]
    rc = PJ.run(cl, T + 1, T + H, models, names=("M1",), snaps=snaps)["M1"]["snap"]
    vols, cnt = volumes(T)
    act_vol = D.loc[T + 1:T + H].to_numpy().T; act_cnt = C.loc[T + 1:T + H].to_numpy().T
    bT = by_group(bal_at(book, T), book.proc3); b0 = book_at(T - H); bP = by_group(bal_at(b0, T - H), b0.proc3)
    quarterly, groups, volq = [], [], []
    for q, s in zip(QS, snaps):
        base = by_group(rb[s]["rem_bal"], book.proc3) + by_group(rm[s]["rem_bal"], m0.proc3)       # by group
        per = np.bincount(cl.ci * H + cl.ki, rc[s]["rem_bal"] / cl.G.to_numpy(), 27 * H).reshape(27, H)
        act = by_group(np.where((allr.disb_m.to_numpy() <= s) & (e > s), bal_at(allr, s), 0.0), allr.proc3)
        pred = {f"hazards + {k}": base + np.array([(per * V)[GROUP == g].sum() for g in range(3)])
                for k, V in {**{k: vols[k] for k in ("V2a", "E1", "S1", "C1")}, "recorded volume": act_vol}.items()}
        pred[TREND] = bT + (bT - bP) * q / H; pred[FLAT] = bT
        for m, p in pred.items():
            quarterly.append({"origin": lab, "set": st, "months_ahead": q, "method": m, "pred": p.sum(), "act": act.sum()})
            if q == H:
                groups += [{"origin": lab, "set": st, "group": PROCS[g], "method": m, "pred_bal24": p[g], "act_bal24": act[g]} for g in range(3)]
        ad, ac = act_vol[:, :q].sum(), act_cnt[:, :q].sum()
        for m in ("V2a", "E1", "S1", "C1", "K2"):
            volq.append({"origin": lab, "set": st, "months_ahead": q, "quantity": "dollars", "method": m, "forecast": vols[m][:, :q].sum(), "recorded": ad})
        volq.append({"origin": lab, "set": st, "months_ahead": q, "quantity": "count", "method": "E1", "forecast": cnt[:, :q].sum(), "recorded": ac})
        volq.append({"origin": lab, "set": st, "months_ahead": q, "quantity": "average size", "method": "K2",
                     "forecast": vols["K2"][:, :q].sum() / cnt[:, :q].sum(), "recorded": ad / ac})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return quarterly, groups, volq


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    if not (OUTX / "volume_new.pkl").exists():
        from _p4x_vol import fit_volume
        with Pool(12) as pool:
            F = fit_volume([NEW], pool)
        pickle.dump(F, open(OUTX / "volume_new.pkl", "wb"))
    if not (OUTX / f"r4_models_T{NEW}.pkl").exists():
        # the three hazards and the severity model of scripts/73_p4x_runoff2.py at the new origin; its payoff candidates
        # with commercial real estate prices are not fitted (that series ends before the window does)
        import statsmodels.api as sm
        from mval.p3 import HOLDOUT_STATES
        spec = importlib.util.spec_from_file_location("p4x_runoff", Path("scripts") / "70_p4x_runoff.py")
        X = importlib.util.module_from_spec(spec); spec.loader.exec_module(X)
        mco, mpf = X.train_rows("co", NEW), X.train_rows("pif", NEW)
        M = {"co": X.fit_logit(mco, "co"), "co_v": X.fit_logit(mco, "co", eras=True), "B": X.fit_logit(mpf, "pif")}
        co_fit = X.loans[(X.loans.status == "co") & (X.loans.co_m <= NEW) & ~X.loans.state.isin(HOLDOUT_STATES)].copy()
        co_fit["age"] = co_fit.co_m - co_fit.disb_m; co_fit["m"] = co_fit.co_m
        co_fit = X.add_macro(co_fit)
        sev_b = sm.GLM((co_fit.co_amount / co_fit.gross_approval).clip(0, 1), X.sev_X(co_fit), family=sm.families.Binomial()).fit().params
        pickle.dump({"models": M, "sev": sev_b}, open(OUTX / f"r4_models_T{NEW}.pkl", "wb"))
        print("fits at", month_label(NEW), "done", flush=True)
    with Pool(15) as pool:
        res = pool.map(one_origin, ALL)
    bq = pd.DataFrame([r for x in res for r in x[0]]); bq["ratio"] = bq.pred / bq.act
    bg = pd.DataFrame([r for x in res for r in x[1]]); bg["ratio"] = bg.pred_bal24 / bg.act_bal24
    vq = pd.DataFrame([r for x in res for r in x[2]]); vq["ratio"] = vq.forecast / vq.recorded

    # reproduction of round 3 (US, T+24) and of rounds 1 and 2 for S1
    r3 = pd.read_csv(R / "r3_book.csv").set_index(["method", "origin"]).bal24_ratio
    mine = bq[(bq.months_ahead == H) & (bq.origin != month_label(NEW))].set_index(["method", "origin"]).ratio
    worst = 0.0
    for m in ("hazards + V2a", "hazards + E1", "hazards + C1", "hazards + recorded volume", TREND, FLAT):
        d = float((mine.loc[m] / r3.loc[m].reindex(mine.loc[m].index) - 1).abs().max()); worst = max(worst, d)
        print(f"reproduction of round 3, {m}: max relative difference {d:.2e}")
    s1 = pd.concat([pd.read_csv(R / "book.csv"), pd.read_csv(R / "r2_book_check.csv")])
    s1 = s1[(s1.payoff == "B") & (s1.volume == "S1")].drop_duplicates("origin").set_index("origin").bal24_ratio
    d = float((mine.loc["hazards + S1"].reindex(s1.index) / s1 - 1).abs().max()); worst = max(worst, d)
    print(f"reproduction of rounds 1 and 2, hazards + S1: {len(s1)} origins, max relative difference {d:.2e}")
    tot = bg.groupby(["origin", "method"]).pred_bal24.sum()
    assert np.allclose(tot, bq[bq.months_ahead == H].set_index(["origin", "method"]).pred.reindex(tot.index), rtol=1e-9)
    assert worst < 1e-6, worst

    bq.to_csv(R / "r4_book_quarterly.csv", index=False); bg.to_csv(R / "r4_book_by_group.csv", index=False)
    vq.to_csv(R / "r4_volume_quarterly.csv", index=False)
    t = bq[bq.months_ahead == H].pivot(index="origin", columns="method", values="ratio")
    print(t.round(3).tail(8).to_string())
    old = t.drop(month_label(NEW))
    print(pd.DataFrame({"within": old.apply(lambda c: c.between(0.9, 1.1).sum()), "mean_ratio": old.mean(), "mal": np.abs(np.log(old)).mean()}).round(3).to_string())
    g = bg[bg.origin != month_label(NEW)].assign(w=lambda d: d.ratio.between(0.9, 1.1)).pivot_table(index="method", columns="group", values="w", aggfunc="sum")
    print(g.to_string())
