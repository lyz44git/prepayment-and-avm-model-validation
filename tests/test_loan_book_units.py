"""Unit checks of the loan-book helpers on simulated inputs (no data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mval.p4 import (summing_matrix, node_names, CELLS, PROCS, DIVS, STATE_DIV, g_bottom_up, g_mint, shrink_cov,  # noqa: E402
                     reconcile, dm_hln, ORIGINS_Q, ORIGINS_DEC)
from mval.p3 import STATES51  # noqa: E402
from mval.p4book import bal_at  # noqa: E402


def test_hierarchy_covers_every_state_once():
    assert sorted(STATE_DIV) == sorted(STATES51)
    S = summing_matrix()
    assert S.shape == (40, 27) and len(node_names()) == 40
    assert np.allclose(S[0], 1) and np.allclose(S[1:4].sum(0), 1) and np.allclose(S[4:13].sum(0), 1)


def test_origins():
    assert len(ORIGINS_Q) == 57 and set(ORIGINS_DEC) <= set(ORIGINS_Q)


@pytest.mark.parametrize("method", ["BU", "MinT"])
def test_reconciled_forecasts_add_up(method):
    rng = np.random.default_rng(0)
    S = summing_matrix()
    y_hat = rng.gamma(5, 100, size=(40, 24))                     # incoherent base forecasts
    if method == "BU":
        G = g_bottom_up(S)
    else:
        G = g_mint(S, shrink_cov(rng.normal(size=(60, 40)) * 50)[0])
    yt = reconcile(S, G, y_hat)
    leaves = yt[13:]
    assert np.allclose(yt[0], leaves.sum(0))
    for i, p in enumerate(PROCS):
        assert np.allclose(yt[1 + i], leaves[[k for k, c in enumerate(CELLS) if c[0] == p]].sum(0))
    for i, d in enumerate(DIVS):
        assert np.allclose(yt[4 + i], leaves[[k for k, c in enumerate(CELLS) if c[1] == d]].sum(0))
    if method == "BU":
        assert np.allclose(leaves, y_hat[13:])


def test_mint_leaves_coherent_forecasts_unchanged():
    rng = np.random.default_rng(1)
    S = summing_matrix()
    coherent = S @ rng.gamma(5, 100, size=(27, 12))
    G = g_mint(S, shrink_cov(rng.normal(size=(60, 40)))[0])
    assert np.allclose(reconcile(S, G, coherent), coherent)


def test_dm_hln_is_zero_mean_insensitive_and_detects_a_shift():
    rng = np.random.default_rng(2)
    d0 = rng.normal(size=57)
    assert dm_hln(d0 - d0.mean(), h=4)["p"] > 0.99
    assert dm_hln(d0 * 0.1 - 1.0, h=4)["p"] < 1e-6


def test_balance_and_stock_flow_identity():
    """Balance at T = scheduled amortisation + exits (balance at the start of the exit month) + balance at T+h."""
    rng = np.random.default_rng(3)
    n = 2000
    df = pd.DataFrame({"gross_approval": rng.uniform(1e4, 1e6, n), "rate_f": rng.uniform(3, 9, n),
                       "term": rng.choice([60, 84, 120, 300], n), "disb_m": rng.integers(0, 100, n)})
    T, h = 120, 24
    exit_m = np.where(rng.random(n) < 0.3, T + rng.integers(1, 40, n), 10**6)
    inside = exit_m <= T + h
    bT = bal_at(df, T)
    exits = np.where(inside, bal_at(df, exit_m - 1), 0.0)
    rem = np.where(inside, 0.0, bal_at(df, T + h))
    amort = bT - np.where(inside, bal_at(df, exit_m - 1), bal_at(df, T + h))
    assert (amort >= -1e-6).all()
    assert bT.sum() == pytest.approx(amort.sum() + exits.sum() + rem.sum(), rel=1e-12)
    # zero before disbursement and from scheduled maturity
    assert (bal_at(df, df.disb_m.to_numpy() - 1) == 0).all()
    assert np.allclose(bal_at(df, df.disb_m.to_numpy() + df.term.to_numpy()), 0, atol=1e-6)


def test_scoring_rule():
    from mval.p4score import BANDS, inside, first_flag
    assert BANDS["balance"] == (0.90, 1.10) and BANDS["dollars"] == BANDS["count"] == BANDS["average size"] == (0.75, 1.25)
    assert list(inside("balance", [0.90, 1.10, 0.899, 1.101])) == [True, True, False, False]
    assert first_flag([True, True, True]) is None and first_flag([False, True, False, True]) is None      # never two in a row
    assert first_flag([True, False, False, True]) == 3 and first_flag([False, False]) == 2 and first_flag([False]) is None


def test_recorded_side_of_a_score():
    from mval.p4score import recorded_volume, recorded_balance
    vc = pd.concat({"dollars": pd.DataFrame({"a": [1.0, 2, 3, 4]}, index=[10, 11, 12, 13]), "count": pd.DataFrame({"a": [1.0, 1, 1, 1]}, index=[10, 11, 12, 13])}, axis=1)
    assert recorded_volume(vc, 10, 12) == (5.0, 2.0)                       # months after the origin, up to and including `through`
    loans = pd.DataFrame({"in_window": True, "disb_m": [80, 80, 101, 99], "approval_m": [80, 80, 101, 99], "end_m": [200, 200, 221, 219],
                          "term": 120, "gross_approval": 1000.0, "rate": [6.0, 6.0, 6.0, np.nan], "exit_m": [10**6, 103, 10**6, 10**6]})
    full = recorded_balance(loans, 100, 106)
    gone = recorded_balance(loans.assign(exit_m=10**6), 100, 106)
    assert 0 < full < gone and "rate_f" not in loans.columns               # a loan that left before the date carries no balance; the table is not changed
    one = recorded_balance(loans.iloc[[0]], 100, 106)
    assert np.isclose(gone, one * 2 + recorded_balance(loans.iloc[[0, 2]], 100, 106) - one + recorded_balance(loans.iloc[[0, 3]], 100, 106) - one)
