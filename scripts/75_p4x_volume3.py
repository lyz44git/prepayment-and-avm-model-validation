"""Loan-book study, round 3, Part A (docs/loan_book_followup_round3.md): new-loan dollars as counts times loan size.
Not part of the plan; nothing in reports/p4 is touched. No model is fitted: the count forecasts are the registered
exponential-smoothing ones (data_work/p4/volume_forecasts.pkl), the size is the recorded average of the last 12 months
by processing group, held (K0), grown at its 24-month rate (K1) or at its rate since 2001 (K2).

Writes reports/p4x/r3_volume.csv, r3_volume_by_origin.csv, r3_choice.json; data_work/p4x/volume_k.pkl.
"""
import sys, json, pickle; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
import numpy as np, pandas as pd
from _paths import WORK, REPORTS
from mval.p3 import month_label, mi
from mval.p4 import V0, ORIGINS_Q, ORIGINS_DEC, CELLS, PROCS, node_names, dm_hln

R = REPORTS / "p4x"; OUT = WORK / "p4"; OUTX = WORK / "p4x"
H = 24
SETS = {"registered Decembers": ORIGINS_DEC, "even-year Decembers": [mi(y, 12) for y in range(2010, 2023, 2)],
        "June origins": [mi(y, 6) for y in range(2010, 2024)]}
SET_OF = {T: s for s, v in SETS.items() for T in v}
assert len(SET_OF) == 29 and set(SET_OF) <= set(ORIGINS_Q)
CELLNAMES = [f"{p}|{d}" for p, d in CELLS]
GROUP = np.array([PROCS.index(p) for p, _ in CELLS])                    # processing group of each cell
LEAF0 = len(node_names()) - len(CELLS)
VF = pickle.load(open(OUT / "volume_forecasts.pkl", "rb"))["F"]
VX = pickle.load(open(OUTX / "volume_x.pkl", "rb"))["F"]
vc = pd.read_parquet(OUT / "volume_cells.parquet")
D = vc["dollars"].reindex(columns=CELLNAMES); C = vc["count"].reindex(columns=CELLNAMES)
FIRST = V0 + 11                                                          # 2001-12, end of the first 12-month window


def size(T):
    """Average loan size by processing group over months T-11..T."""
    d = D.loc[T - 11:T].to_numpy().sum(0); c = C.loc[T - 11:T].to_numpy().sum(0)
    return np.array([d[GROUP == g].sum() / c[GROUP == g].sum() for g in range(len(PROCS))])


def k_forecasts(T):
    cnt = VF[(T, "count", "E1", "MinT")][LEAF0:, :H]                    # 27 x 24
    s = size(T)
    g1 = np.log(s / size(T - 24)) / 2
    g2 = np.log(s / size(FIRST)) / ((T - FIRST) / 12)
    j = np.arange(1, H + 1) / 12
    out = {}
    for name, g in (("K0", np.zeros(len(PROCS))), ("K1", g1), ("K2", g2)):
        path = s[:, None] * np.exp(g[:, None] * j[None, :])              # group x month
        out[name] = cnt * path[GROUP]
    return out, cnt, {"size": s, "g1": g1, "g2": g2}


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    KF, rows, grow = {}, [], []
    for T in ORIGINS_Q:
        kf, cnt, info = k_forecasts(T)
        KF[T] = kf
        grow.append({"origin": month_label(T), **{f"size_{p}": info["size"][i] for i, p in enumerate(PROCS)},
                     **{f"g24_{p}": info["g1"][i] for i, p in enumerate(PROCS)}, **{f"gall_{p}": info["g2"][i] for i, p in enumerate(PROCS)}})
        meth = {**{k: v.sum(0) for k, v in kf.items()}, "V2a": VF[(T, "dollars", "V2a", "MinT")][0, :H],
                "E1": VF[(T, "dollars", "E1", "MinT")][0, :H], "S1": VX[(T, "S1")][0, :H], "C1": VX[(T, "C1")][0, :H]}
        for h in ((12, 24) if T in SET_OF else (12,)):
            ad = D.loc[T + 1:T + h].to_numpy().sum(); ac = C.loc[T + 1:T + h].to_numpy().sum()
            fc_count = cnt[:, :h].sum()
            for m, f in meth.items():
                r = {"origin": month_label(T), "T": T, "set": SET_OF.get(T, ""), "horizon": h, "method": m, "forecast": f[:h].sum(),
                     "actual": ad, "ratio": f[:h].sum() / ad}
                if m.startswith("K"):
                    r["count_ratio"] = fc_count / ac; r["size_ratio"] = r["ratio"] / r["count_ratio"]
                rows.append(r)
    sc = pd.DataFrame(rows); sc["abs_log"] = np.abs(np.log(sc.ratio))
    pickle.dump({"F": KF, "cells": CELLNAMES}, open(OUTX / "volume_k.pkl", "wb"))
    pd.DataFrame(grow).to_csv(R / "r3_size_by_origin.csv", index=False)

    # reproduction of the published 12-month errors of the shared methods
    u12 = sc[sc.horizon == 12].pivot(index="T", columns="method", values="abs_log")
    reg = json.loads((REPORTS / "p4" / "volume_rules.json").read_text())["P4"]["mean_abs_log_error"]
    ch1 = json.loads((R / "choice.json").read_text())["volume"]["mean_abs_log_12m_57_origins"]
    for m, v in (("V2a", reg["V2a"]), ("E1", reg["E1"]), ("S1", ch1["S1"]), ("C1", ch1["C1"])):
        assert abs(u12[m].mean() - v) < 5e-5, (m, u12[m].mean(), v)

    METHODS = ["V2a", "E1", "S1", "C1", "K0", "K1", "K2"]
    r12 = sc[sc.horizon == 12].pivot(index="T", columns="method", values="ratio")
    tab = pd.DataFrame({"mean_abs_log_12m": u12.mean(), "mean_ratio_12m": r12.mean(), "share_below_recorded_12m": (r12 < 1).mean()})
    tab["dm_p_vs_C1_12m"] = [np.nan if m == "C1" else dm_hln((u12[m] - u12["C1"]).to_numpy(), h=4)["p"] for m in tab.index]
    tab["dm_p_vs_E1_12m"] = [np.nan if m == "E1" else dm_hln((u12[m] - u12["E1"]).to_numpy(), h=4)["p"] for m in tab.index]
    s24 = sc[sc.horizon == 24]
    for s in SETS:
        d = s24[s24.set == s]
        tab[f"mean_abs_log_24m | {s}"] = d.groupby("method").abs_log.mean()
        tab[f"within_0.75_1.25_24m | {s}"] = d.assign(w=d.ratio.between(0.75, 1.25)).groupby("method").w.sum()
    tab["mean_abs_log_24m | all 29"] = s24.groupby("method").abs_log.mean()
    tab["within_0.75_1.25_24m | all 29"] = s24.assign(w=s24.ratio.between(0.75, 1.25)).groupby("method").w.sum()
    tab = tab.reindex(METHODS); tab.index.name = "method"
    tab.to_csv(R / "r3_volume.csv")
    sc.drop(columns="T").to_csv(R / "r3_volume_by_origin.csv", index=False)

    # choice (specification, Part A)
    best = min(("K0", "K1", "K2"), key=lambda m: tab.loc[m, "mean_abs_log_12m"])
    cols24 = [f"mean_abs_log_24m | {s}" for s in SETS]
    replaces = bool(tab.loc[best, "mean_abs_log_12m"] <= tab.loc["C1", "mean_abs_log_12m"]
                    and all(tab.loc[best, c] <= tab.loc["C1", c] for c in cols24))
    parts = sc[(sc.method == best)]
    choice = {"rule": "docs/loan_book_followup_round3.md, Part A", "lowest_12m_error_among_K": best,
              "mean_abs_log_12m": {m: round(float(tab.loc[m, "mean_abs_log_12m"]), 5) for m in METHODS},
              "mean_abs_log_24m": {s: {m: round(float(tab.loc[m, f"mean_abs_log_24m | {s}"]), 5) for m in ("C1", best)} for s in SETS},
              "replaces_C1": replaces, "volume_method": best if replaces else "C1",
              "count_and_size_parts": {f"{h}m": {"count_mean_ratio": round(float(parts[parts.horizon == h].count_ratio.mean()), 4),
                                                 "size_mean_ratio": round(float(parts[parts.horizon == h].size_ratio.mean()), 4),
                                                 "count_mean_abs_log": round(float(np.abs(np.log(parts[parts.horizon == h].count_ratio)).mean()), 4),
                                                 "size_mean_abs_log": round(float(np.abs(np.log(parts[parts.horizon == h].size_ratio)).mean()), 4)}
                                       for h in (12, 24)}}
    (R / "r3_choice.json").write_text(json.dumps(choice, indent=1))
    print(tab.round(4).T.to_string())
    print(json.dumps(choice, indent=1))
    print(s24[s24.method.isin(["E1", "C1", "K0", "K1", "K2"])].pivot(index="origin", columns="method", values="ratio").round(3).to_string())
