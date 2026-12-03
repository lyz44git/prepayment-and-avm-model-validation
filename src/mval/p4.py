"""Small-business loan book: balance runoff and new-loan volume (plan: docs/loan_book_plan.md).

Constants, the segment hierarchy, linear forecast reconciliation and the Diebold-Mariano test. The reconciliation
functions follow Wickramasuriya, Athanasopoulos and Hyndman (2019) in the form that never inverts W, with the
Schafer-Strimmer shrinkage of the residual covariance used by MinT-shrink."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from .p3 import mi

PLAN = Path("docs") / "loan_book_plan.md"
V0 = mi(2001, 1)                                     # first month of the volume series
ORIGINS_DEC = [mi(y, 12) for y in (2009, 2011, 2013, 2015, 2017, 2019, 2021, 2023)]
ORIGINS_Q = list(range(mi(2009, 12), mi(2023, 12) + 1, 3))      # 57 quarter-end origins
assert len(ORIGINS_Q) == 57

DIVISIONS = {
    "New England": "CT ME MA NH RI VT", "Middle Atlantic": "NJ NY PA", "East North Central": "IL IN MI OH WI",
    "West North Central": "IA KS MN MO NE ND SD", "South Atlantic": "DE DC FL GA MD NC SC VA WV",
    "East South Central": "AL KY MS TN", "West South Central": "AR LA OK TX", "Mountain": "AZ CO ID MT NV NM UT WY",
    "Pacific": "AK CA HI OR WA"}
STATE_DIV = {s: d for d, v in DIVISIONS.items() for s in v.split()}
DIVS = list(DIVISIONS)
PROCS = ["express", "preferred", "standard_other"]
PROC_LABEL = {"express": "Express", "preferred": "Preferred Lenders", "standard_other": "Standard and other"}
CELLS = [(p, d) for p in PROCS for d in DIVS]        # 27 leaves


def proc3(proc: pd.Series) -> pd.Series:
    return proc.where(proc.isin(["express", "preferred"]), "standard_other")


def cell_of(proc: pd.Series, state: pd.Series) -> pd.Series:
    return proc3(proc) + "|" + state.map(STATE_DIV)


def node_names() -> list[str]:
    return ["US"] + [f"P:{p}" for p in PROCS] + [f"D:{d}" for d in DIVS] + [f"{p}|{d}" for p, d in CELLS]


def summing_matrix() -> np.ndarray:
    """40 x 27, aggregates first (US, 3 processing groups, 9 divisions) and the 27 cells last as the identity."""
    m = len(CELLS)
    rows = [np.ones(m)]
    rows += [np.array([c[0] == p for c in CELLS], float) for p in PROCS]
    rows += [np.array([c[1] == d for c in CELLS], float) for d in DIVS]
    return np.vstack(rows + [np.eye(m)])


# ---------------------------------------------------------------- plan hash
def plan_sha(root: Path) -> str:
    return hashlib.sha256((root / PLAN).read_bytes()).hexdigest()


def check_plan(root: Path, reports: Path, record: bool = False) -> str:
    """record=True (first script only): write the hash if no hash is recorded. Always: refuse to run on a changed plan."""
    f = reports / "p4" / "plan_hash.json"
    sha = plan_sha(root)
    if record and not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"file": str(PLAN), "sha256": sha}, indent=1))
    rec = json.loads(f.read_text())["sha256"]
    if rec != sha:
        raise SystemExit(f"plan changed since its hash was recorded ({rec[:12]} != {sha[:12]})")
    return sha


# ---------------------------------------------------------------- reconciliation (y_tilde = S G y_hat)
def _split(S):
    n, m = S.shape
    k = n - m
    if not np.allclose(S[k:], np.eye(m)):
        raise ValueError("S must be [C; I] with the leaves last")
    return n, m, k, S[:k]


def g_bottom_up(S):
    n, m, k, _ = _split(S)
    return np.hstack([np.zeros((m, k)), np.eye(m)])


def g_mint(S, W):
    n, m, k, C = _split(S)
    J = np.hstack([np.zeros((m, k)), np.eye(m)])
    Ut = np.hstack([np.eye(k), -C])
    WU = W @ Ut.T
    return J - (J @ WU) @ np.linalg.solve(Ut @ WU, Ut)


def shrink_cov(E):
    """Schafer-Strimmer shrinkage of the covariance of residuals E (T x n) toward its diagonal. Returns (W, lambda)."""
    E = np.asarray(E, float)
    T, n = E.shape
    X = E - E.mean(0)
    sd = np.sqrt(np.diag(X.T @ X / (T - 1)))
    ok = sd > 0
    Z = np.zeros_like(X)
    Z[:, ok] = X[:, ok] / sd[ok]
    R = Z.T @ Z / (T - 1)
    Z2 = Z ** 2
    var_r = (Z2.T @ Z2 - T * (Z.T @ Z / T) ** 2) * T / (T - 1) ** 3
    off = ~np.eye(n, dtype=bool)
    denom = (R[off] ** 2).sum()
    lam = 1.0 if denom == 0 else float(np.clip(var_r[off].sum() / denom, 0.0, 1.0))
    Rs = (1 - lam) * R
    np.fill_diagonal(Rs, 1.0)
    return Rs * np.outer(sd, sd), lam


def reconcile(S, G, y_hat):
    """y_hat: n x h base forecasts -> n x h coherent forecasts."""
    return S @ (G @ y_hat)


# ---------------------------------------------------------------- Diebold-Mariano with the HLN correction
def dm_hln(d, h: int) -> dict:
    """Loss differentials d (length T); Bartlett long-run variance with bandwidth h - 1 (h - 1 overlapping
    neighbours); Harvey-Leybourne-Newbold correction; t(T-1) reference; two-sided."""
    d = np.asarray(d, float)
    T = len(d)
    dc = d - d.mean()
    lrv = dc @ dc / T
    for k in range(1, h):
        lrv += 2 * (1 - k / h) * (dc[k:] @ dc[:-k]) / T
    if lrv <= 0:
        return {"mean_d": float(d.mean()), "stat": float("nan"), "p": float("nan")}
    dm = d.mean() / np.sqrt(lrv / T)
    hln = dm * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return {"mean_d": float(d.mean()), "stat": float(hln), "p": float(2 * stats.t.sf(abs(hln), df=T - 1))}
