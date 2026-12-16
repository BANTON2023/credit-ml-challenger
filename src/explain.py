"""Opening the black box with SHAP.

SHAP splits each loan's prediction into a part per trait: "this credit score added
+0.4 to the log-odds of default, this LTV took away 0.1". Summed over traits plus a
base value, it gives the model's output exactly.

Three uses here, all published as aggregates only:
  importance    average size of each trait's push, across loans
  fico_effect   average push of the credit score, by credit score band
  reason_codes  for the loans a lender would decline, which trait pushed hardest
                toward "decline". In lending, the decline letter must give reasons.
"""
import numpy as np
import pandas as pd
import shap


def shap_values(model, X: pd.DataFrame) -> np.ndarray:
    values = shap.TreeExplainer(model).shap_values(X)
    return values[1] if isinstance(values, list) else values  # log-odds contribution per trait


def importance(sv: np.ndarray, features: list) -> pd.DataFrame:
    return (pd.DataFrame({"trait": features, "mean_abs_shap": np.abs(sv).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False))


def effect_by_band(sv: np.ndarray, X: pd.DataFrame, trait: str, edges: list) -> pd.DataFrame:
    i = list(X.columns).index(trait)
    band = pd.cut(X[trait], edges)
    out = (pd.DataFrame({"band": band, "shap": sv[:, i]}).groupby("band", observed=True)["shap"]
           .agg(loans="size", mean_shap="mean").reset_index())
    out["band"] = out["band"].astype(str)
    return out


def reason_codes(sv: np.ndarray, features: list, declined: np.ndarray) -> pd.DataFrame:
    """Share of declined loans for which each trait is the No. 1 reason (largest push toward default)."""
    top = np.array(features)[np.argmax(sv[declined], axis=1)]
    counts = pd.Series(top).value_counts()
    return pd.DataFrame({"trait": counts.index, "declined_loans": counts.values,
                         "share_pct": 100 * counts.values / declined.sum()})
