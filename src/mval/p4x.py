"""Loan-book study, exploration after the registered results: logit designs of the candidates (not part of the plan)."""
from .p3 import CreditDesign


class AmountAge(CreditDesign):
    """Adds log amount x age-spline interactions (same columns as the class of that name in scripts/70_p4x_runoff.py)."""
    def _raw(self, p):
        X = super()._raw(p)
        la = X["log_amount"] - 11.5
        for c in [c for c in X.columns if c.startswith("age_ns")]:
            X[f"la_{c}"] = la * X[c]
        return X


class Cre(CreditDesign):
    """Adds the 4-quarter log change of the commercial real estate price index (column cre4) to the macro terms."""
    def macro_cols(self):
        return super().macro_cols() + ["cre4"]


class CreAmount(Cre):
    def _raw(self, p):
        Z = super()._raw(p)
        Z["cre4_la"] = Z["cre4"] * (Z["log_amount"] - 11.5)
        return Z
