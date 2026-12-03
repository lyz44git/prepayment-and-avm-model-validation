"""Loan-book study: monthly projection of loans with the credit-loss hazards and severity, carrying balances.

The hazard, lookup and severity code is that of scripts/48_p3_backtest_v2.py, unchanged. A loan is at risk from the
later of `start` and the month after its first disbursement, to `end`. Survival, expected charge-off dollars, exit
dollars (estimated balance at the start of the exit month) and the expected balance at the end of each month are
returned per loan at snapshot months and as monthly totals."""
from __future__ import annotations
import numpy as np, pandas as pd
from .p3 import CreditDesign, ns_basis, AGE_KNOTS, SECTORS, balance_share, start_survival


def bal_at(df: pd.DataFrame, m) -> np.ndarray:
    """Estimated balance at the end of month m: gross x level-payment share at age m - disbursement; zero before
    disbursement and from scheduled maturity. df needs gross_approval, rate_f, term, disb_m."""
    m = np.asarray(m)
    age = m - df.disb_m.to_numpy()
    b = df.gross_approval.to_numpy() * balance_share(df.rate_f.to_numpy(), df.term.to_numpy(), np.maximum(age, 0))
    return np.where(age >= 0, b, 0.0)


class Projector:
    def __init__(self, mm: pd.DataFrame, lag: int):
        self.mm, self.L = mm, lag

    def add_macro(self, p, frozen_at=None):
        mm, L = self.mm, self.L
        mcol = lambda c, lag: mm[c].reindex((p.m - lag) if frozen_at is None else np.minimum(p.m - lag, frozen_at)).to_numpy()
        p["dur4"], p["bbb_spread"] = mcol("dur4", L), mcol("bbb_spread", L)
        p["prime"], p["dprime4"] = mcol("prime", 0), mcol("dprime4", 0)
        p["dur4_pif"] = mcol("dur4", 0)
        return p

    @staticmethod
    def pred_logit(m, p, cause):
        q = p if cause == "co" else p.assign(dur4=p.dur4_pif)
        X = m["design"].transform(q)
        st_cols = [c for c in m["design"].columns if c.startswith("st_")]
        ho = ~q.state.isin(m["design"].states).to_numpy()
        if ho.any():
            X.loc[ho, st_cols] = np.array([m["shares"].get(c[3:], 0.0) for c in st_cols], np.float32)
        X.insert(0, "const", 1.0)
        return 1 / (1 + np.exp(-(X.to_numpy(np.float64) @ m["beta"].reindex(X.columns).to_numpy())))

    @staticmethod
    def pred_lookup(m, p):
        a = np.minimum(p.age // 12, 20)
        v = m[0].reindex(pd.MultiIndex.from_arrays([a, p.proc])).to_numpy()
        v2 = m[1].reindex(range(21)).ffill().bfill().reindex(a).to_numpy()
        return np.where(np.isnan(v), v2, v)

    @staticmethod
    def sev_X(p):
        X = pd.DataFrame(index=p.index)
        B = ns_basis(np.clip(p.age.to_numpy(float), 1, 400), AGE_KNOTS)
        for j in range(B.shape[1]): X[f"age_ns{j}"] = B[:, j]
        X["log_amount"] = np.log(p.gross_approval.clip(1000, 1e8)); X["gty_share"] = p.gty_share
        for g in ["express", "preferred", "lowdoc", "other"]: X[f"proc_{g}"] = (p.proc == g).astype(float)
        for g in ["startup", "new", "unknown"]: X[f"bage_{g}"] = (p.bage == g).astype(float)
        for s in SECTORS + ["na"]: X[f"naics_{s}"] = (p.naics2 == s).astype(float)
        X["dur4"], X["bbb_spread"] = p.dur4, p.bbb_spread
        X.insert(0, "const", 1.0); return X

    def hazards(self, p, models, name):
        if name == "M0":
            return self.pred_lookup(models["co0"], p), self.pred_lookup(models["pif0"], p)
        co = models["co_v"] if name == "M1v" else models["co"]
        return self.pred_logit(co, p, "co"), self.pred_logit(models["pif"], p, "pif")

    def run(self, df, start, end, models, names=("M1", "M1v"), frozen_at=None, snaps=(), chunk_rows=3_000_000):
        """df: loans with the loan-table columns plus rate_f. Returns {name: {"snap": {s: per-loan dict}, "monthly": DataFrame}}."""
        df = df.reset_index(drop=True)
        s0 = np.maximum(start, df.disb_m.to_numpy() + 1)
        n = np.clip(end - s0 + 1, 0, None)
        nmon = end - start + 1
        out = {nm: {"snap": {s: {k: np.zeros(len(df)) for k in ("surv", "co_d", "co_n", "exit_d", "exit_pif_d", "exit_co_d")}
                             for s in snaps},
                    "mon": {k: np.zeros(nmon) for k in ("co_d", "co_n", "exit_d", "bal_end", "co_d_lender")}} for nm in names}
        for nm in names:
            for s in snaps:
                out[nm]["snap"][s]["surv"][:] = 1.0
        cum = np.cumsum(n); edges = [0]
        while edges[-1] < len(df):
            base = cum[edges[-1] - 1] if edges[-1] > 0 else 0
            nxt = int(np.searchsorted(cum, base + chunk_rows, side="right"))
            edges.append(min(max(nxt, edges[-1] + 1), len(df)))
        for lo, hi in zip(edges[:-1], edges[1:]):
            nn = n[lo:hi]
            if nn.sum() == 0:
                continue
            loc = np.repeat(np.arange(lo, hi), nn)
            step = np.arange(nn.sum()) - np.repeat(np.cumsum(nn) - nn, nn)
            p = df.iloc[loc].reset_index(drop=True)
            p["m"] = s0[loc] + step; p["age"] = p.m - p.disb_m; p["moy"] = (p.m % 12) + 1
            p = self.add_macro(p, frozen_at)
            g = p.gross_approval.to_numpy()
            bstart = g * balance_share(p.rate_f.to_numpy(), p.term.to_numpy(), p.age.to_numpy() - 1)
            bend = g * balance_share(p.rate_f.to_numpy(), p.term.to_numpy(), p.age.to_numpy())
            sev = None
            mrow = p.m.to_numpy(); kmon = mrow - start
            lender = 1 - p.gty_share.to_numpy()
            wr = p["w"].to_numpy() if "w" in p.columns else np.ones(len(p))     # weights apply to monthly totals only
            hcache = {}
            for nm in names:
                if nm in ("M1", "M1v") and "pif" in hcache:
                    hco = self.pred_logit(models["co_v"] if nm == "M1v" else models["co"], p, "co"); hpf = hcache["pif"]
                else:
                    hco, hpf = self.hazards(p, models, nm)
                    if nm in ("M1", "M1v"):
                        hcache["pif"] = hpf
                if sev is None:
                    sev = np.clip(1 / (1 + np.exp(-(self.sev_X(p).to_numpy(np.float64) @ models["sev"].to_numpy()))), 0, 1)
                sprev, _, _ = start_survival(loc, hco, hpf)
                send = sprev * np.clip(1 - hco - hpf, 0, 1)
                con = sprev * hco; cod = con * sev * g
                exd_pif = sprev * hpf * bstart; exd_co = con * bstart
                M = out[nm]["mon"]
                M["co_d"] += np.bincount(kmon, cod * wr, nmon); M["co_n"] += np.bincount(kmon, con * wr, nmon)
                M["exit_d"] += np.bincount(kmon, (exd_pif + exd_co) * wr, nmon)
                M["bal_end"] += np.bincount(kmon, send * bend * wr, nmon)
                M["co_d_lender"] += np.bincount(kmon, cod * lender * wr, nmon)
                for s in snaps:
                    w = mrow <= s
                    D = out[nm]["snap"][s]
                    D["co_d"][lo:hi] += np.bincount(loc[w] - lo, cod[w], hi - lo)
                    D["co_n"][lo:hi] += np.bincount(loc[w] - lo, con[w], hi - lo)
                    D["exit_pif_d"][lo:hi] += np.bincount(loc[w] - lo, exd_pif[w], hi - lo)
                    D["exit_co_d"][lo:hi] += np.bincount(loc[w] - lo, exd_co[w], hi - lo)
                    at = mrow == s
                    D["surv"][loc[at]] = send[at]
        for nm in names:
            for s in snaps:
                D = out[nm]["snap"][s]
                D["exit_d"] = D["exit_pif_d"] + D["exit_co_d"]
                D["rem_bal"] = D["surv"] * bal_at(df, s)
        return out
