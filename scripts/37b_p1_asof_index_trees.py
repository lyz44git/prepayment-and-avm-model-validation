"""Prepayment study check (2026-12-03): the as-of-index refit of scripts/37 with the number of trees held fixed.

37 rebuilt the panel with the as-of house-price index and re-ran early stopping, as 08 does. Early stopping stopped at
a different number of trees (sale 131, new lien 68) from the published fits (sale 125, new lien 96, read here from the
saved models data_work/p1/m2_*.txt). In-sample AUC rises with the number of trees, so the change in LightGBM's
in-sample AUC between the two versions mixes the index with the size of the model. This script separates the two:
LightGBM (same parameters and seed as 08 and 37) is fitted on each panel with each tree count, four fits per cause, and
every split is scored. The fit that repeats 08 runs on the saved panel and must reproduce its table. The as-of panel
is rebuilt from the universe table, whose row order is not fixed (DuckDB with preserve_insertion_order = false), and
LightGBM's row sampling (bagging_fraction 0.8) depends on the order, so the fit that repeats 37 matches its table only
to about 0.004 in AUC; the difference is reported. Here the rows are sorted by property id before the panel is built.
Writes reports/p1/r7_asof_index_fixed_trees.csv. No published table is changed.
"""
import sys, time, json, functools; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from _paths import WORK, REPORTS, duck
from mval import p1
from mval.metrics import auc
import numpy as np, pandas as pd, lightgbm as lgb
print = functools.partial(print, flush=True)
t0 = time.time(); OUT = REPORTS / "p1"; DW = WORK / "p1"; SAMPLE = 0.04; CAUSES = ["sale", "new_lien"]
feat = p1.LGB_FEATURES
mono = {"sale": {"gap": -1}, "new_lien": {"gap": -1, "pmms": -1}}
keep = ["t", "split", "state", "y_sale", "y_new_lien"] + feat

# published panel (08) and the as-of panel, rebuilt exactly as in 37
PANELS = {"published (full)": pd.read_parquet(DW / "panel.parquet", columns=keep)}
con = duck()
u = con.execute(f"SELECT * FROM read_parquet('{WORK}/p1_universe.parquet') WHERE u < {SAMPLE}").df()
u = u.sort_values("addr_id", kind="stable").reset_index(drop=True)          # a fixed row order
pm = p1.rate_vector()
st_idx, loghpi = p1.hpi_matrix(pd.read_parquet(WORK / "hpi_state_monthly.parquet"), pd.read_csv(WORK / "hpi_lookup_xh.csv"), "train_xh")
P = p1.build_panel(p1.add_static(u), pm, st_idx, loghpi)
P["state_code"] = P.state.astype("category").cat.codes
hold = P.state.isin(p1.HOLDOUT_STATES); late = P.t > p1.TRAIN_END
P["split"] = np.select([~hold & ~late, ~hold & late, hold & ~late, hold & late], ["train", "oot", "spatial", "spatial_oot"], default="na")
PANELS["as-of (train_xh, frozen after 2024-06)"] = P[keep]; del P, u
print({k: len(v) for k, v in PANELS.items()}, f"({time.time() - t0:.0f}s)")

TREES = {"trees of the published fit": {c: lgb.Booster(model_file=str(DW / f"m2_{c}.txt")).num_trees() for c in CAUSES},
         "trees of the as-of fit": json.loads((OUT / "r5_asof_index_summary.json").read_text())["lgb_trees"]}
print(TREES)
ref = pd.read_csv(OUT / "r5_asof_index_eval.csv"); ref = ref[ref.model == "m2"].set_index(["index", "cause", "split"])
rows = []
for iname, D in PANELS.items():
    tr = D[D.split == "train"]
    Xp = D[feat].copy(); Xp.loc[D.split.str.startswith("spatial"), "state_code"] = -1
    for c in CAUSES:
        y = f"y_{c}"
        params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=2000, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=30, seed=0,
                      monotone_constraints=[mono[c].get(f, 0) for f in feat], monotone_constraints_method="advanced")
        for tname, tr_n in TREES.items():
            n = int(tr_n[c])
            bst = lgb.train(params, lgb.Dataset(tr[feat], tr[y], categorical_feature=["state_code", "moy"]), n)
            s_all = bst.predict(Xp)
            for sp in ["train", "oot", "spatial", "spatial_oot"]:
                m = (D.split == sp).to_numpy(); yy = D[y].to_numpy()[m]; s = s_all[m]
                row = {"cause": c, "index": iname, "tree_count": tname, "trees": n, "split": sp, "rows": int(m.sum()),
                       "events": int(yy.sum()), "auc": auc(yy, s), "pred_over_actual": float(s.mean() / yy.mean())}
                same = (iname.startswith("published") and tname.endswith("published fit")) or (iname.startswith("as-of") and tname.endswith("as-of fit"))
                if same:                                   # the fit that 08 or 37 made
                    r_ = ref.loc[("published (full, all months and states)" if iname.startswith("published") else iname, c, sp)]
                    row["auc_in_r5_table"] = float(r_.auc)
                rows.append(row)
            print(iname, "|", c, "|", tname, n, {r["split"]: round(r["auc"], 4) for r in rows[-4:]}, f"({time.time() - t0:.0f}s)")
out = pd.DataFrame(rows)
chk = out.dropna(subset=["auc_in_r5_table"]); gap = (chk.auc - chk.auc_in_r5_table).abs()
is_pub = chk["index"].str.startswith("published")
print("largest AUC difference from the published table, repeated fit on the saved panel:", float(gap[is_pub].max()))
print("largest AUC difference from the table of 37, repeated fit on the rebuilt panel:", float(gap[~is_pub].max()))
assert gap[is_pub].max() < 5e-4 and gap[~is_pub].max() < 0.01
out.to_csv(OUT / "r7_asof_index_fixed_trees.csv", index=False)
pd.set_option("display.width", 250)
print(out.pivot_table(index=["cause", "split"], columns=["index", "tree_count"], values="auc").round(4).to_string())
print(f"total {time.time() - t0:.0f}s")
