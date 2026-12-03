"""Loan-book study: scoring of a forecast against recorded lending and balances (round 4). The same functions score
the replay at past origins and the forecast frozen on 2026-12-02 against later SBA files."""
from __future__ import annotations
import numpy as np, pandas as pd
from .p4book import bal_at

BANDS = {"dollars": (0.75, 1.25), "count": (0.75, 1.25), "average size": (0.75, 1.25), "balance": (0.90, 1.10)}


def inside(quantity: str, ratio) -> np.ndarray:
    lo, hi = BANDS[quantity]
    return (np.asarray(ratio, float) >= lo) & (np.asarray(ratio, float) <= hi)


def first_flag(inside_by_release) -> int | None:
    """Index (from 1) of the first release at which a series has been outside its band at two releases in a row."""
    x = list(inside_by_release)
    for k in range(1, len(x)):
        if not x[k - 1] and not x[k]:
            return k + 1
    return None


def recorded_volume(vc: pd.DataFrame, origin: int, through: int) -> tuple[float, float]:
    """Recorded US new-loan dollars and counts in months origin+1 .. through (vc: the volume table of script 60)."""
    return float(vc["dollars"].loc[origin + 1:through].to_numpy().sum()), float(vc["count"].loc[origin + 1:through].to_numpy().sum())


def recorded_balance(loans: pd.DataFrame, origin: int, at: int) -> float:
    """Estimated balance at month `at` of the book at `origin` and of the loans first disbursed from `origin` to `at`,
    net of the loans that have left, as on the recorded side of the back-tests. loans: the loan table of the
    credit-loss study, with exit_m (pif_m or co_m; a large number while the loan is open)."""
    nv = (loans.end_m > loans.disb_m) & ~(loans.disb_m < loans.approval_m - 12)
    book = loans[loans.in_window & (np.maximum(loans.disb_m + 1, 72) <= origin) & (loans.end_m > origin)]
    med = float(book.rate.median())
    new = loans[nv & (loans.disb_m >= origin) & (loans.disb_m <= at)]
    a = pd.concat([book, new], ignore_index=True)
    a = a.assign(rate_f=a.rate.fillna(med))
    return float(np.where(a.exit_m.to_numpy() > at, bal_at(a, at), 0.0).sum())
