"""Loan-book study, exploration round 2 (docs/loan_book_followup_round2.md), check origins (June 2010..2023): 24-month US
new-loan dollars by volume method, and the balance at T+24 for the combinations fixed in that file. Not part of the
plan; nothing in reports/p4 is touched. Run after scripts/73_p4x_runoff2.py check (uses its fitted models) and after
reports/p4x/r2_choice.json is written. Assembly as scripts/63_p4_book.py. Writes reports/p4x/r2_volume_check.csv and
r2_book_check.csv.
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
from mval.p4 import V0, CELLS, cell_of, proc3, node_names
from mval.p4book import Projector, bal_at

R = REPORTS / "p4x"; OUT = WORK / "p4"; OUTX = WORK / "p4x"
L = json.loads((REPORTS / "p3" / "champion.json").read_text())["lag_months"]
H = 24
CHECK = [mi(y, 6) for y in range(2010, 2024)]
CHOSEN = json.loads((R / "r2_choice.json").read_text())["payoff"]["chosen"]
SPEC = {"B": ("B", None, 0), "RC": ("B", "B", 1.0), "RCh": ("B", "B", 0.5), "ER": ("ER", None, 0), "CR": ("CR", None, 0),
        "CRA": ("CRA", None, 0), "CRAh": ("CRA", "CRA", 0.5)}                     # model, factor, power of the factor
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
_f = pd.read_csv("data_external/fed2026/2026_Final_Historic_Domestic.csv")
_q = _f["Date"].str.extract(r"(\d{4}) Q(\d)").astype(int)
_c = np.log(_f["Commercial Real Estate Price Index (Level)"]).diff(4)
CRE = pd.Series({mi(int(y), int((q - 1) * 3 + 1 + k)): v for y, q, v in zip(_q[0], _q[1], _c) for k in range(3)})
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["cell"] = cell_of(loans.proc, loans.state); loans["proc3"] = proc3(loans.proc)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
NAMES = node_names(); LEAF0 = len(NAMES) - len(CELLS)
VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]
VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
vc = pd.read_parquet(OUT / "volume_cells.parquet")


class ProjectorX(Projector):
    """Payoff hazard scaled by k; the macro table also carries the real estate price change."""
    def __init__(self, mm, lag, k):
        super().__init__(mm, lag); self.k = k
    def add_macro(self, p, frozen_at=None):
        p = super().add_macro(p, frozen_at)
        p["cre4"] = CRE.reindex(p.m).to_numpy()
        return p
    def hazards(self, p, models, name):
        hco, hpf = super().hazards(p, models, name)
        return hco, np.clip(hpf * self.k, 0, 1)


def one_origin(T):
    t0 = time.time(); lab = month_label(T)
    S = pickle.load(open(OUTX / f"r2_models_T{T}.pkl", "rb")); M = S["models"]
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
    for pay in dict.fromkeys(["B", CHOSEN]):
        key, fac, pw = SPEC[pay]
        k = float(S["K"][fac] ** pw) if fac else 1.0
        models = {"co": M["co"], "co_v": M["co_v"], "pif": M[key], "sev": S["sev"]}
        PJ = ProjectorX(mm, L, k); s = T + H
        b_ = PJ.run(book, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
        m_ = PJ.run(m0, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"].sum()
        o = PJ.run(cl, T + 1, s, models, names=("M1",), snaps=(s,))["M1"]["snap"][s]["rem_bal"] / cl.G.to_numpy()
        per = np.bincount(cl.ci * H + cl.ki, o, 27 * H).reshape(27, H)
        for src, V in vols.items():
            nb = (per * V).sum()
            rows.append({"origin": lab, "payoff": pay, "k_payoff": k, "volume": src, "pred_bal24": b_ + m_ + nb, "pred_bal24_book": b_,
                         "pred_bal24_new": nb, "act_bal24": act, "pred_new_volume": V.sum(), "act_new_volume": act_vol.sum()})
    print(lab, "done in", round(time.time() - t0), "s", flush=True)
    return rows


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    v = []
    for T in CHECK:
        a = vc["dollars"].loc[T + 1:T + H].to_numpy().sum()
        for meth, f in (("V2a", VF[(T, "dollars", "V2a", "MinT")]), ("E1", VF[(T, "dollars", "E1", "MinT")]), ("S1", VX[(T, "S1")]), ("C1", VX[(T, "C1")])):
            v.append({"origin": month_label(T), "method": meth, "forecast": f[0, :H].sum(), "actual": a})
    v = pd.DataFrame(v); v["ratio"] = v.forecast / v.actual; v.to_csv(R / "r2_volume_check.csv", index=False)
    t = v.pivot(index="origin", columns="method", values="ratio"); print(t.round(3).to_string())
    print(pd.DataFrame({"mean_abs_log": np.abs(np.log(t)).mean().round(4), "within_0.75_1.25": t.apply(lambda c: c.between(0.75, 1.25).sum())}).T.to_string())
    with Pool(len(CHECK)) as pool:
        res = pool.map(one_origin, CHECK)
    b = pd.DataFrame([r for x in res for r in x]); b["bal24_ratio"] = b.pred_bal24 / b.act_bal24
    b.to_csv(R / "r2_book_check.csv", index=False)
    b["combo"] = b.payoff + " + " + b.volume
    t = b.pivot(index="origin", columns="combo", values="bal24_ratio"); print(t.round(3).to_string())
    print(pd.DataFrame({"within_0.90_1.10": t.apply(lambda c: c.between(0.9, 1.1).sum()), "mean_abs_log": np.abs(np.log(t)).mean().round(4)}).T.to_string())
