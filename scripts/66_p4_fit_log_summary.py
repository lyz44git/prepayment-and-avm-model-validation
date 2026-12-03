"""Loan-book study: counts of the volume-model fits by forecast origin (added 2026-12-02 for the published tables).

scripts/62_p4_volume.py and scripts/71_p4x_volume.py write one row per fit (volume_fit_log.csv: 4,560 and 2,280
rows). The published tables are limited to 2,000 rows, so this script writes the counts by origin and measure:
reports/p4/volume_fit_summary.csv and reports/p4x/volume_fit_summary.csv. No forecast or score is touched.
"""
import sys; sys.path.insert(0, "scripts")
import pandas as pd
from _paths import REPORTS

for sub in ("p4", "p4x"):
    f = pd.read_csv(REPORTS / sub / "volume_fit_log.csv")
    conv = [c for c in f.columns if c.endswith("_converged")]
    g = f.groupby(["origin", "measure"])
    out = g.size().rename("fits").to_frame()
    for c in conv:
        out[c.replace("_converged", "_not_converged")] = g[c].apply(lambda s: int((~s.astype(bool)).sum()))
    out["V2_refit_without_ar"] = g["V2_refit_without_ar"].apply(lambda s: int((s == True).sum()))
    out.reset_index().to_csv(REPORTS / sub / "volume_fit_summary.csv", index=False)
    print(sub, len(out), "rows;", int(out.fits.sum()), "fits;", int(out.V2_refit_without_ar.sum()), "V2 refits without the AR term;",
          {c: int(out[c].sum()) for c in out.columns if c.endswith("_not_converged")})
