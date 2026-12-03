"""Loan-book study, round 3, Part B (docs/loan_book_followup_round3.md): the balance at T+24 at all 29 origins in one
table, beside two forecasts from history alone. Not part of the plan; nothing in reports/p4 is touched.

Assembly as scripts/63_p4_book.py and 74_p4x_book2.py: registered payoff hazard B and charge-off hazard M1, realised
macro path, fitted models of scripts/73_p4x_runoff2.py (data_work/p4x/r2_models_T*.pkl). Volume: V2a (registered), E1,
C1, the K with the lowest 12-month error (reports/p4x/r3_choice.json) and recorded volume. History alone: the book
balance at T plus its change over the previous 24 months (trend), and the book balance at T (no change).
The published ratios of the registered run and of rounds 1 and 2 are reproduced before anything is written.

Writes reports/p4x/r3_book.csv, r3_book_summary.csv; data_work/p4x/r3_book_parts.pkl.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import sys, json, pickle, time; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import W1, macro_quarterly, macro_monthly, month_label, mi
from mval.p4 import ORIGINS_DEC, CELLS, cell_of, proc3, node_names
from mval.p4book import Projector, bal_at

R = REPORTS / "p4x"; OUT = WORK / "p4"; OUTX = WORK / "p4x"
L = json.loads((REPORTS / "p3" / "champion.json").read_text())["lag_months"]
H = 24
SETS = {"registered Decembers": ORIGINS_DEC, "even-year Decembers": [mi(y, 12) for y in range(2010, 2023, 2)],
        "June origins": [mi(y, 6) for y in range(2010, 2024)]}
SET_OF = {T: s for s, v in SETS.items() for T in v}
ALL = sorted(SET_OF)
KBEST = json.loads((R / "r3_choice.json").read_text())["lowest_12m_error_among_K"]
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["cell"] = cell_of(loans.proc, loans.state); loans["proc3"] = proc3(loans.proc)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
LEAF0 = len(node_names()) - len(CELLS)
VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]
VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
VK = pickle.load(open(OUTX / "volume_k.pkl", "rb"))["F"]
vc = pd.read_parquet(OUT / "volume_cells.parquet")


def book_at(T):
    b = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    b["rate_f"] = b.rate.fillna(float(b.rate.median()))
    return b


def book_balance(T):
    b = book_at(T)
    return float(bal_at(b, T).sum())


def one_origin(T):
    t0 = time.time(); lab = month_label(T)
    S = pickle.load(open(OUTX / f"r2_models_T{T}.pkl", "rb")); M = S["models"]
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
    allr = pd.concat([book, m0, new], ignore_index=True)
    e = allr.exit_m.to_numpy()
    act = np.where((allr.disb_m.to_numpy() <= T + H) & (e > T + H), bal_at(allr, T + H), 0.0).sum()
    act_vol = vc["dollars"].reindex(columns=CELLNAMES).loc[T + 1:T + H].to_numpy().T
    vols = {"recorded volume": act_vol, "V2a": VF[(T, "dollars", "V2a", "MinT")][LEAF0:, :H], "E1": VF[(T, "dollars", "E1", "MinT")][LEAF0:, :H],
            "C1": VX[(T, "C1")][LEAF0:, :H], KBEST: VK[T][KBEST]}
    models = {"co": M["co"], "co_v": M["co_v"], "pif": M["B"], "sev": S["sev"]}
    PJ = Projector(mm, L); s = T + H
    b_ = PJ.run(book, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
    m_ = PJ.run(m0, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
    o = PJ.run(cl, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"] / cl.G.to_numpy()
    per = np.bincount(cl.ci * H + cl.ki, o, 27 * H).reshape(27, H)
    bT = float(bal_at(book, T).sum())
    rows = []
    for src, V in vols.items():
        nb = (per * V).sum()
        rows.append({"origin": lab, "T": T, "set": SET_OF[T], "method": f"hazards + {src}", "pred_bal24": b_ + m_ + nb,
                     "pred_bal24_book": b_, "pred_bal24_new": nb, "act_bal24": act, "pred_new_volume": V.sum(),
                     "act_new_volume": act_vol.sum(), "book_balance": bT})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return rows, {"T": T, "per": per, "book": b_, "m0": m_, "act": act, "book_balance": bT}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    with Pool(15) as pool:
        res = pool.map(one_origin, ALL)
    b = pd.DataFrame([r for x, _ in res for r in x])
    pickle.dump({p["T"]: p for _, p in res}, open(OUTX / "r3_book_parts.pkl", "wb"))

    # history alone: trend and no change, on the book balance at T
    prev = {T: book_balance(T - H) for T in ALL}
    one = b.drop_duplicates("origin")
    hist = []
    for _, r in one.iterrows():
        for name, f in (("trend: book balance plus its 24-month change", 2 * r.book_balance - prev[r["T"]]),
                        ("no change: book balance at T", r.book_balance)):
            hist.append({"origin": r.origin, "T": r["T"], "set": r["set"], "method": name, "pred_bal24": f, "act_bal24": r.act_bal24,
                         "book_balance": r.book_balance, "book_balance_24m_before": prev[r["T"]]})
    b = pd.concat([b, pd.DataFrame(hist)], ignore_index=True)
    b["bal24_ratio"] = b.pred_bal24 / b.act_bal24

    # ---------------------------------------------------------------- reproduction of published numbers
    ro = pd.read_csv(REPORTS / "p4" / "runoff.csv")
    ro = ro[(ro.model == "M1") & (ro.macro == "realised") & (ro.horizon == 24) & (ro.rate_fill == "median") & (ro.scope == "all")].set_index("origin")
    chk = one.set_index("origin").book_balance.reindex(ro.index)
    assert np.allclose(chk, ro.book_balance, rtol=1e-9), "book balance at the registered origins"
    reg = pd.read_csv(REPORTS / "p4" / "book.csv")
    reg = reg[(reg.scope == "US") & (reg.model == "M1") & (reg.macro == "realised")]
    r1 = pd.read_csv(R / "book.csv"); r1 = r1[r1.payoff == "B"]
    r2 = pd.read_csv(R / "r2_book_check.csv"); r2 = r2[r2.payoff == "B"]
    worst = 0.0
    for src in ("recorded volume", "V2a", "E1", "C1"):
        mine = b[b.method == f"hazards + {src}"].set_index("origin").bal24_ratio
        for name, pub in (("registered", reg[reg.volume == src]), ("round 1", r1[r1.volume == src]), ("round 2", r2[r2.volume == src])):
            if len(pub) == 0:
                continue
            p_ = pub.set_index("origin").bal24_ratio
            d = float((mine.reindex(p_.index) / p_ - 1).abs().max()); worst = max(worst, d)
            print(f"reproduction, {src}, {name}: {len(p_)} origins, max relative difference {d:.2e}")
    assert worst < 1e-6, worst

    # ---------------------------------------------------------------- tables
    b["within"] = b.bal24_ratio.between(0.90, 1.10); b["abs_log"] = np.abs(np.log(b.bal24_ratio))
    b.drop(columns="T").to_csv(R / "r3_book.csv", index=False)
    order = [f"hazards + {s}" for s in ("V2a", "E1", "C1", KBEST, "recorded volume")] + ["trend: book balance plus its 24-month change", "no change: book balance at T"]
    summ = []
    for s, d in list(b.groupby("set")) + [("all 29", b)]:
        g = d.groupby("method").agg(origins=("origin", "nunique"), within=("within", "sum"), mean_abs_log=("abs_log", "mean"),
                                    mean_ratio=("bal24_ratio", "mean"), min_ratio=("bal24_ratio", "min"), max_ratio=("bal24_ratio", "max")).reindex(order)
        summ.append(g.assign(set=s).reset_index())
    summ = pd.concat(summ, ignore_index=True)[["set", "method", "origins", "within", "mean_abs_log", "mean_ratio", "min_ratio", "max_ratio"]]
    summ.to_csv(R / "r3_book_summary.csv", index=False)
    print(summ.round(4).to_string())
    t = b.pivot(index="origin", columns="method", values="bal24_ratio")[order]
    t.columns = ["V2a", "E1", "C1", KBEST, "recorded", "trend", "no change"]
    print(t.round(3).to_string())
