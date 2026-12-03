"""Loan-book study: volume forecasts at origins outside the stored set (round 4). The fits are those of
scripts/62_p4_volume.py (E1, V2a; counts and dollars) and scripts/71_p4x_volume.py (S1, C1; dollars), loaded as
modules and called unchanged; each method is reconciled with MinT on its own residuals, as there."""
import importlib.util
from pathlib import Path
import numpy as np

_M = {}


def _mod():
    if not _M:
        spec = importlib.util.spec_from_file_location("p4x_volume", Path("scripts") / "71_p4x_volume.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        _M["x"] = m
    return _M["x"]


def _fit(task):
    T, meas, j = task
    x = _mod()
    if meas == "dollars":
        _, _, fc, res, _ = x.fit_x(task)
        keep = ("E1", "S1", "C1", "V2a")
    else:
        _, _, _, fc, res, _, _ = x.V.fit_one(task)
        keep = ("E1",)
    return T, meas, j, {k: fc[k] for k in keep}, {k: res[k] for k in keep}


def fit_volume(origins, pool):
    """{(T, method): 40 x 24 reconciled forecast}; methods E1, S1, C1, V2a (dollars) and E1_count."""
    from mval.p4 import summing_matrix, g_mint, shrink_cov, reconcile
    S = summing_matrix(); NN = S.shape[0]
    out = {(T, meas, j): (fc, res) for T, meas, j, fc, res in
           pool.imap_unordered(_fit, [(T, meas, j) for T in origins for meas in ("dollars", "count") for j in range(NN)], chunksize=2)}
    F = {}
    for T in origins:
        for meas, methods in (("dollars", ("E1", "S1", "C1", "V2a")), ("count", ("E1",))):
            for m in methods:
                base = np.vstack([out[(T, meas, j)][0][m] for j in range(NN)])
                E = np.column_stack([out[(T, meas, j)][1][m] for j in range(NN)])
                F[(T, m if meas == "dollars" else "E1_count")] = reconcile(S, g_mint(S, shrink_cov(E)[0]), base)
    return F
