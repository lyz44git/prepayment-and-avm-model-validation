"""Loan-book study, exploration after the registered results (docs/loan_book_followup_round1.md): the balance at T+24
with the chosen payoff factor (RC) and the volume candidates, at the eight registered December origins (development)
and the seven even-year ones (check). Not part of the plan; nothing in reports/p4 is touched.

Same assembly as scripts/63_p4_book.py: runoff of the book at T and of the loans first disbursed in month T, plus new
loans represented by the loans disbursed in the same cell in T-11..T, weighted to each volume source. Charge-off
hazard M1, realised macro. At the registered origins the registered combination (payoff B, volume V2a) must
reproduce reports/p4/book.csv. Writes reports/p4x/book.csv.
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
H = 24; CAP = (0.25, 4.0)
CHECK = [mi(y, 12) for y in (2010, 2012, 2014, 2016, 2018, 2020, 2022)]
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["cell"] = cell_of(loans.proc, loans.state); loans["proc3"] = proc3(loans.proc)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
NAMES = node_names(); LEAF0 = len(NAMES) - len(CELLS)
VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]
VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
vc = pd.read_parquet(OUT / "volume_cells.parquet")
KDEV = pd.read_csv(R / "recal_dev.csv").query("hazard == 'payoff' and base == 'B' and group == 'all'").set_index("origin").k


class ProjectorK(Projector):
    """Payoff hazard scaled by k (candidate RC)."""
    def __init__(self, mm, lag, k):
        super().__init__(mm, lag); self.k = k
    def hazards(self, p, models, name):
        hco, hpf = super().hazards(p, models, name)
        return hco, np.clip(hpf * self.k, 0, 1)


def one_origin(T):
    t0 = time.time(); lab = month_label(T); dev = T in ORIGINS_DEC
    if dev:
        models = pickle.load(open(OUT / f"models_T{T}.pkl", "rb")); k = float(np.clip(KDEV[lab], *CAP))
    else:
        models = pickle.load(open(OUTX / f"models_T{T}.pkl", "rb")); k = models["k_payoff"]
    book = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    med = float(book.rate.median())
    nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
    m0 = loans[nv & (loans.disb_m == T)].copy()
    new = loans[nv & (loans.disb_m > T) & (loans.disb_m <= T + H)].copy()
    tmpl = loans[nv & (loans.disb_m >= T - 11) & (loans.disb_m <= T)].copy()
    for d_ in (book, m0, new, tmpl):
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
            "S1": VX[(T, "S1")][LEAF0:, :H], "C1": VX[(T, "C1")][LEAF0:, :H]}
    rows = []
    for pay, kk in (("B", 1.0), ("RC", k)):
        PJ = ProjectorK(mm, L, kk)
        s = T + H
        b_ = PJ.run(book, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
        m_ = PJ.run(m0, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
        o = PJ.run(cl, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"] / cl.G.to_numpy()
        per = np.bincount(cl.ci * H + cl.ki, o, 27 * H).reshape(27, H)
        for src, V in vols.items():
            nb = (per * V).sum()
            rows.append({"origin": lab, "set": "development" if dev else "check", "payoff": pay, "k_payoff": kk, "volume": src,
                         "pred_bal24": b_ + m_ + nb, "pred_bal24_new": nb, "act_bal24": act, "pred_new_volume": V.sum(),
                         "act_new_volume": act_vol.sum()})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return rows


if __name__ == "__main__":
    with Pool(15) as pool:
        res = pool.map(one_origin, sorted(ORIGINS_DEC + CHECK))
    b = pd.DataFrame([r for x in res for r in x]); b["bal24_ratio"] = b.pred_bal24 / b.act_bal24
    reg = pd.read_csv(REPORTS / "p4" / "book.csv").query("model == 'M1' and macro == 'realised' and scope == 'US'")
    for src in ("V2a", "E1", "recorded volume"):
        a_ = b[(b.set == "development") & (b.payoff == "B") & (b.volume == src)].set_index("origin").bal24_ratio
        r_ = reg[reg.volume == src].set_index("origin").bal24_ratio
        assert np.abs(a_ / r_ - 1).max() < 1e-9, (src, np.abs(a_ / r_ - 1).max())
    b.to_csv(R / "book.csv", index=False)
    pd.set_option("display.width", 250)
    b["combo"] = b.payoff + " + " + b.volume
    for s_ in ("development", "check"):
        t = b[b.set == s_].pivot(index="origin", columns="combo", values="bal24_ratio")
        print(s_); print(t.round(3).to_string())
        print(pd.DataFrame({"within_0.90_1.10": t.apply(lambda c: c.between(0.9, 1.1).sum()), "mean_abs_log": np.abs(np.log(t)).mean().round(4)}).T.to_string())
