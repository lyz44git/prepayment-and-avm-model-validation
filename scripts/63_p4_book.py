"""Loan-book study, Part 3: the book 24 months ahead = runoff of the book at T + new loans (plan, Part 3).

At each December origin T, with the hazards and severity fitted at T (data_work/p4/models_T{T}.pkl):
- the book at T and the loans first disbursed in month T are run off to T+24 (the book's per-loan results come from
  Part 1 and are checked against a fresh projection of the same loans here);
- new loans are represented, for each cell and each disbursement month d = T+1..T+24, by the loans first disbursed in
  that cell in months T-11..T (fewer than 30: the processing group's loans), entering at age 0, with weights that
  scale their gross approval to the forecast dollars of month d. The results per dollar disbursed are combined with
  each volume forecast (V2 a/b, N1, N2, E1, reconciled as adopted in Part 2) and with recorded volume.
Recorded: estimated balances of all loans open at T+12 and T+24 and charge-off dollars within T+1..T+24, with a
stock-flow check. Writes reports/p4/book.csv, book_rules.json, book_checks.csv.
"""
import os
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import sys, json, pickle, time; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import W1, macro_quarterly, macro_monthly, month_label
from mval.p4 import check_plan, ORIGINS_DEC, CELLS, PROCS, cell_of, proc3, node_names
from mval.p4book import Projector, bal_at

ROOT = Path(".").resolve(); R = REPORTS / "p4"; OUT = WORK / "p4"; R3 = REPORTS / "p3"
check_plan(ROOT, REPORTS)
L = json.loads((R3 / "champion.json").read_text())["lag_months"]
H = 24
mm = macro_monthly(macro_quarterly(Path("data_external/fed2026"), "baseline"), W1 + 400)
PJ = Projector(mm, L)
loans = pd.read_parquet(WORK / "p3" / "loans.parquet"); loans["franchise"] = loans.franchise.astype(bool)
loans["exit_m"] = np.where(loans.status == "pif", loans.pif_m, np.where(loans.status == "co", loans.co_m, 10**6))
loans["cell"] = cell_of(loans.proc, loans.state); loans["proc3"] = proc3(loans.proc)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))
RULES = json.loads((R / "volume_rules.json").read_text()); ADOPT = RULES["reconciliation_adopted"]
NAMES = node_names(); LEAF0 = len(NAMES) - len(CELLS)
vc = pd.read_parquet(OUT / "volume_cells.parquet")


def newvol(T):
    """Loans that count as new volume (plan definition), first disbursed in months a..b."""
    return (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)


def one_origin(T):
    t0 = time.time()
    models = pickle.load(open(OUT / f"models_T{T}.pkl", "rb"))
    pl = pd.read_parquet(OUT / f"runoff_loans_T{T}.parquet")
    book = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= T) & (loans.end_m > T)].copy()
    assert len(book) == len(pl) and (book.loan_id.to_numpy() == pl.loan_id.to_numpy()).all()
    med = float(book.rate.median())
    nv = newvol(T)
    m0 = loans[nv & (loans.disb_m == T)].copy()                     # first disbursed in month T: known at T
    new = loans[nv & (loans.disb_m > T) & (loans.disb_m <= T + H)].copy()
    tmpl = loans[nv & (loans.disb_m >= T - 11) & (loans.disb_m <= T)].copy()
    for d_ in (book, m0, new, tmpl):
        d_["rate_f"] = d_.rate.fillna(med)
    rows, checks = [], []
    # ---------------- check: fresh projection of the book reproduces Part 1 (M1, realised)
    chk = PJ.run(book, T + 1, T + H, models, names=("M1",), snaps=(T + 24,))
    checks.append({"origin": month_label(T), "check": "book remaining balance at T+24, fresh projection vs Part 1 (M1, realised)",
                   "rel_diff": float(abs(chk["M1"]["snap"][T + 24]["rem_bal"].sum() / pl["rem24_M1_real"].sum() - 1))})
    # ---------------- templates for new loans: per-dollar results by cell and entry month
    use = {}
    for c in CELLNAMES:
        t_c = tmpl[tmpl.cell == c]
        if len(t_c) < 30:
            t_c = tmpl[tmpl.proc3 == c.split("|")[0]]
        use[c] = t_c
    fallback = [c for c in CELLNAMES if (tmpl.cell == c).sum() < 30]
    per = {}                                                          # (model, macro) -> dict of arrays [27 cells x 24 entries]
    for frozen in (False, True):
        mac = "held at origin" if frozen else "realised"
        clones = []
        for ci, c in enumerate(CELLNAMES):
            t_c = use[c]
            for k in range(H):
                d = t_c.copy(); d["disb_m"] = T + 1 + k; d["ci"] = ci; d["ki"] = k; d["G"] = t_c.gross_approval.sum()
                clones.append(d)
        cl = pd.concat(clones, ignore_index=True)
        o = PJ.run(cl, T + 1, T + H, models, names=("M1", "M1v"), frozen_at=T if frozen else None, snaps=(T + 12, T + 24))
        for nm in ("M1", "M1v"):
            res = {}
            for key, s, fld in (("bal12", T + 12, "rem_bal"), ("bal24", T + 24, "rem_bal"), ("co24", T + 24, "co_d"),
                                ("co12", T + 12, "co_d")):
                v = o[nm]["snap"][s][fld] / cl.G.to_numpy()
                res[key] = np.bincount(cl.ci * H + cl.ki, v, 27 * H).reshape(27, H)
            per[(nm, mac)] = res
        # book and month-T loans under this macro
        ob = PJ.run(m0, T + 1, T + H, models, names=("M1", "M1v"), frozen_at=T if frozen else None, snaps=(T + 12, T + 24))
        for nm in ("M1", "M1v"):
            per[(nm, mac)]["m0"] = ob[nm]["snap"]
    # ---------------- volume sources: dollars by cell and month T+1..T+24
    act_vol = vc["dollars"].reindex(columns=CELLNAMES).loc[T + 1:T + H].to_numpy().T          # 27 x 24
    vols = {"recorded volume": act_vol}
    for meth in ("V2a", "V2b", "N1", "N2", "E1"):
        vols[meth] = VF["F"][(T, "dollars", meth, ADOPT)][LEAF0:, :H]
    # ---------------- recorded quantities
    allr = pd.concat([book.assign(part="book"), m0.assign(part="month T"), new.assign(part="new")], ignore_index=True)
    e = allr.exit_m.to_numpy()
    for h in (12, 24):
        open_h = (allr.disb_m.to_numpy() <= T + h) & (e > T + h)
        allr[f"rbal{h}"] = np.where(open_h, bal_at(allr, T + h), 0.0)
    allr["rco24"] = np.where((allr.status == "co") & (allr.co_m <= T + H) & (allr.co_m > T), allr.co_amount.fillna(0), 0.0)
    # stock-flow check on recorded data: balance at T + gross of new loans - amortisation - exits = balance at T+24
    bT = np.where(allr.part == "new", 0.0, bal_at(allr, T))
    inside = e <= T + H
    xd = np.where(inside, bal_at(allr, e - 1), 0.0)
    g_new = np.where(allr.part == "new", allr.gross_approval, 0.0)
    amort = np.where(allr.part == "new", allr.gross_approval, bT) - np.where(inside, xd, allr.rbal24)
    gap = bT.sum() + g_new.sum() - amort.sum() - xd.sum() - allr.rbal24.sum()
    checks.append({"origin": month_label(T), "check": "stock-flow identity on recorded data, |gap| / balance at T+24",
                   "rel_diff": float(abs(gap) / allr.rbal24.sum())})
    # ---------------- assemble forecasts vs recorded, US and by processing group
    for nm in ("M1", "M1v"):
        for mac in ("realised", "held at origin"):
            P = per[(nm, mac)]
            col = f"{'rem24' if True else ''}_{nm}_{'real' if mac == 'realised' else 'held'}"
            for src, V in vols.items():
                for scope in ["US"] + PROCS:
                    cm = np.array([scope == "US" or c.split("|")[0] == scope for c in CELLNAMES])
                    bm = (pl.proc3 == scope).to_numpy() if scope != "US" else np.ones(len(pl), bool)
                    m0m = (m0.proc3 == scope).to_numpy() if scope != "US" else np.ones(len(m0), bool)
                    rm_ = allr.proc3.eq(scope).to_numpy() if scope != "US" else np.ones(len(allr), bool)
                    r = {"origin": month_label(T), "model": nm, "macro": mac, "volume": src, "scope": scope}
                    for h in (12, 24):
                        vb = V[cm, :h] if h == 24 else V[cm, :12]
                        new_bal = (P[f"bal{h}"][cm, :h] * vb).sum()
                        book_bal = pl[f"rem{h}_{nm}_{'real' if mac == 'realised' else 'held'}"][bm].sum()
                        m0_bal = P["m0"][T + h]["rem_bal"][m0m].sum()
                        r[f"pred_bal{h}"] = book_bal + m0_bal + new_bal
                        r[f"pred_bal{h}_new"] = new_bal
                        r[f"act_bal{h}"] = allr[f"rbal{h}"][rm_].sum()
                        r[f"act_bal{h}_new"] = allr[f"rbal{h}"][rm_ & (allr.part == "new").to_numpy()].sum()
                    new_co = (P["co24"][cm] * V[cm]).sum()
                    r["pred_co24"] = pl[f"co24_{nm}_{'real' if mac == 'realised' else 'held'}"][bm].sum() + P["m0"][T + 24]["co_d"][m0m].sum() + new_co
                    r["pred_co24_new"] = new_co
                    r["act_co24"] = allr.rco24[rm_].sum()
                    r["act_co24_new"] = allr.rco24[rm_ & (allr.part == "new").to_numpy()].sum()
                    r["pred_new_volume"] = V[cm].sum(); r["act_new_volume"] = act_vol[cm].sum()
                    rows.append(r)
    print(month_label(T), "done in", round(time.time() - t0), "s; fallback cells:", fallback, flush=True)
    return rows, checks, {"origin": month_label(T), "fallback_cells": fallback, "templates": len(tmpl)}


if __name__ == "__main__":
    with Pool(8) as pool:
        res = pool.map(one_origin, ORIGINS_DEC)
    rows = [r for x in res for r in x[0]]; checks = [c for x in res for c in x[1]]; meta = [x[2] for x in res]
    b = pd.DataFrame(rows)
    for h in (12, 24):
        b[f"bal{h}_ratio"] = b[f"pred_bal{h}"] / b[f"act_bal{h}"]
        b[f"new_share_bal{h}_pred"] = b[f"pred_bal{h}_new"] / b[f"pred_bal{h}"]
        b[f"new_share_bal{h}_act"] = b[f"act_bal{h}_new"] / b[f"act_bal{h}"]
    b["co24_ratio"] = b.pred_co24 / b.act_co24
    b["new_share_co24_pred"] = b.pred_co24_new / b.pred_co24; b["new_share_co24_act"] = b.act_co24_new / b.act_co24
    b.to_csv(R / "book.csv", index=False)
    pd.DataFrame(checks).to_csv(R / "book_checks.csv", index=False)
    p3 = b[(b.model == "M1") & (b.macro == "realised") & (b.volume == "V2a") & (b.scope == "US")].sort_values("origin")
    rule = {"rule": "estimated balance at T+24, M1 with V2 (a) reconciled, realised macro: forecast / recorded within 0.90-1.10 at >= 6 of 8 origins",
            "reconciliation": ADOPT, "ratios": dict(zip(p3.origin, p3.bal24_ratio.round(4))),
            "within": int(p3.bal24_ratio.between(0.90, 1.10).sum()), "origins": int(len(p3)), "templates": meta}
    rule["passed"] = rule["within"] >= 6
    (R / "book_rules.json").write_text(json.dumps(rule, indent=1, default=float))
    print(json.dumps({k: v for k, v in rule.items() if k != "templates"}, indent=1, default=float))
    print(pd.DataFrame(checks).to_string(index=False))
