"""Loan-book study: collect the four pre-specified rules (plan, "Pass rules, fixed here") in one file.

Reads reports/p4/runoff.csv, volume_rules.json and book_rules.json; writes reports/p4/rules_summary.json.
"""
import sys, json; sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, pandas as pd
from _paths import REPORTS
from mval.p4 import check_plan

ROOT = Path(".").resolve(); R = REPORTS / "p4"
check_plan(ROOT, REPORTS)
r = pd.read_csv(R / "runoff.csv")
q = r[(r.model == "M1") & (r.macro == "realised") & (r.horizon == 24) & (r.rate_fill == "median") & (r.scope == "all")].sort_values("origin")
p1 = {"rule": "exit dollars of the book at T, M1, realised macro, 24 months: forecast / recorded within 0.85-1.15 at >= 6 of 8 origins",
      "ratios": dict(zip(q.origin, q.exit_ratio.round(4))), "within": int(q.exit_ratio.between(0.85, 1.15).sum()), "origins": int(len(q))}
p1["passed"] = p1["within"] >= 6
r0 = r[(r.model == "R0 run rate") & (r.horizon == 24) & (r.scope == "all")].sort_values("origin")
p1["beside_the_rule"] = {"R0_run_rate_within": int(r0.exit_ratio.between(0.85, 1.15).sum()),
                         "mean_abs_log_M1": float(np.abs(np.log(q.exit_ratio)).mean()),
                         "mean_abs_log_R0": float(np.abs(np.log(r0.exit_ratio)).mean())}
v = json.loads((R / "volume_rules.json").read_text()); b = json.loads((R / "book_rules.json").read_text())
out = {"P1": p1, "P2": v["P2"], "P3": {k: b[k] for k in ("rule", "reconciliation", "ratios", "within", "origins", "passed")},
       "P4": v["P4"], "reconciliation_adopted": v["reconciliation_adopted"]}
(R / "rules_summary.json").write_text(json.dumps(out, indent=1, default=float))
for k in ("P1", "P2", "P3", "P4"):
    print(k, "passed" if out[k]["passed"] else "not passed", out[k].get("within", ""), "of", out[k].get("origins", ""))
