"""Exploration round 2: record the payoff choice from the development run, by the rule in docs/loan_book_followup_round2.md.
Reads reports/p4x/r2_runoff_dev.csv only; refuses to run once a check file exists. Writes reports/p4x/r2_choice.json."""
import json, sys; sys.path.insert(0, "scripts")
import numpy as np, pandas as pd
from _paths import REPORTS
R = REPORTS / "p4x"
assert not (R / "r2_runoff_check.csv").exists(), "the check run exists; the choice is not rewritten after it"
d = pd.read_csv(R / "r2_runoff_dev.csv"); q = d[d.chargeoff.isin(["M1", "none"])]
e = q.assign(e=np.abs(np.log(q.exit_ratio))).groupby("payoff").e.mean()
cand = e.drop(["B", "RC", "R0 run rate"])
best = cand.idxmin(); chosen = best if e["B"] - cand[best] > 0.02 else "B"
out = {"rule": "lowest mean absolute log error of 24-month exit dollars over the fifteen December origins; B kept unless beaten by more than 0.02",
       "payoff": {"chosen": chosen, "mean_abs_log_exit_24m_dev": e.round(5).to_dict(),
                  "within_0.85_1.15_dev": q.assign(w=q.exit_ratio.between(0.85, 1.15)).groupby("payoff").w.sum().astype(int).to_dict()}}
(R / "r2_choice.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
