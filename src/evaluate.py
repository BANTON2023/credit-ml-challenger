"""How to judge a challenger against a champion, the way a model validation team would.

  1. Ranking     AUC / Gini / KS: does it put risky loans above safe ones?
  2. Certainty   Paired bootstrap: is the AUC gain bigger than luck? Both models are
                 scored on the SAME resampled loans each time, so the noise cancels.
  3. Level       Brier score and average PD against the real bad rate.
  4. Business    If the lender approves its safest X% of applicants, how many of the
                 approved loans go bad? And the swap set: who would one model approve
                 that the other would decline, and how did those loans turn out?
  5. Segments    Does the gain hold in each kind of borrower, or only on average?
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

SEED = 7


def ks(y, p) -> float:
    """Largest gap between the cumulative share of bads and of goods, sorted by PD."""
    order = np.argsort(-p)
    y = np.asarray(y)[order]
    cb = np.cumsum(y) / y.sum()
    cg = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cb - cg)))


def metrics(y, p) -> dict:
    a = roc_auc_score(y, p)
    return {"loans": len(y), "bad_rate_pct": 100 * float(np.mean(y)), "avg_pd_pct": 100 * float(np.mean(p)),
            "auc": a, "gini": 2 * a - 1, "ks": ks(y, p), "brier": brier_score_loss(y, p)}


def auc_gain_bootstrap(y, p_champ, p_chall, n=500, seed=SEED) -> dict:
    """AUC(challenger) - AUC(champion) with a 95% interval from a paired bootstrap."""
    y, p_champ, p_chall = map(np.asarray, (y, p_champ, p_chall))
    rng = np.random.default_rng(seed)
    gains = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(y), len(y))
        gains[i] = roc_auc_score(y[idx], p_chall[idx]) - roc_auc_score(y[idx], p_champ[idx])
    return {"auc_gain": roc_auc_score(y, p_chall) - roc_auc_score(y, p_champ),
            "ci_low": float(np.quantile(gains, 0.025)), "ci_high": float(np.quantile(gains, 0.975)),
            "share_of_resamples_better": float(np.mean(gains > 0))}


def approval_tradeoff(y, pds: dict, rates=(0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95)) -> pd.DataFrame:
    """Bad rate among approved loans when each model approves its safest X%."""
    y = np.asarray(y)
    rows = []
    for rate in rates:
        row = {"approval_rate_pct": round(100 * rate)}
        for name, p in pds.items():
            approved = np.asarray(p) <= np.quantile(p, rate)
            row[f"{name}_bad_rate_pct"] = 100 * y[approved].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def swap_set(y, p_champ, p_chall, rate=0.85) -> pd.DataFrame:
    """At one approval rate, split loans by the two models' decisions."""
    y = np.asarray(y)
    a_champ = np.asarray(p_champ) <= np.quantile(p_champ, rate)
    a_chall = np.asarray(p_chall) <= np.quantile(p_chall, rate)
    groups = {
        "both approve": a_champ & a_chall,
        "champion only approves (swap out)": a_champ & ~a_chall,
        "challenger only approves (swap in)": ~a_champ & a_chall,
        "both decline": ~a_champ & ~a_chall,
    }
    return pd.DataFrame([{"group": g, "loans": int(m.sum()), "bad_rate_pct": 100 * y[m].mean() if m.any() else np.nan}
                         for g, m in groups.items()])


def segment_auc(df: pd.DataFrame, pds: dict, segments: dict, min_bads=30) -> pd.DataFrame:
    """AUC per borrower segment. Segments with fewer than min_bads defaults are skipped:
    an AUC from a handful of bads is mostly noise."""
    rows = []
    for seg_name, col in segments.items():
        for value, part in df.groupby(col, observed=True):
            if part["bad_24m"].sum() < min_bads or part["bad_24m"].sum() == len(part):
                continue
            row = {"segment": seg_name, "value": str(value), "loans": len(part),
                   "bad_rate_pct": 100 * part["bad_24m"].mean()}
            for name, p in pds.items():
                row[f"{name}_auc"] = roc_auc_score(part["bad_24m"], np.asarray(p)[part.index])
            rows.append(row)
    return pd.DataFrame(rows)
