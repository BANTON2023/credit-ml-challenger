"""Checks that protect the comparison from the usual ways ML projects fool themselves.

Run:  python -m pytest -q
These need no database: they use small made-up data, except the outputs check.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import data  # noqa: E402
import evaluate as ev  # noqa: E402
import models  # noqa: E402


def test_no_feature_is_known_only_after_origination():
    """Leakage guard: no model may use a field that is only known once the loan is running."""
    for name, spec in models.SPECS.items():
        leaked = set(spec["features"]) & data.POST_ORIGINATION
        assert not leaked, f"{name} uses post-origination fields: {leaked}"


def test_same6_matches_champion_traits():
    """The fair comparison only works if both models see the same 6 traits."""
    assert set(models.SPECS["same6"]["features"]) == {"fico", "dti", "ltv", "rate_spread", "mi_pct", "n_borrowers"}


def fake_loans(n=6000, seed=1):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in data.SAME6})
    df["fico"] = rng.uniform(600, 820, n)
    logit = -3.5 - 0.02 * (df["fico"] - 720) + 0.8 * df["dti"]
    df["bad_24m"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["sample"] = "train"
    return df


def test_monotone_model_never_raises_pd_with_higher_credit_score():
    """The promise made to customers and regulators: a better credit score never makes you riskier."""
    df = fake_loans()
    model = models.fit(df, "monotone")
    base = df.iloc[[0] * 50][data.SAME6].copy()
    base["fico"] = np.linspace(580, 850, 50)
    pd_ = models.predict(model, base, "monotone")
    assert np.all(np.diff(pd_) <= 1e-12)


def test_ks_and_auc_agree_with_known_cases():
    y = np.array([0, 0, 1, 1])
    assert ev.ks(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    m = ev.metrics(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["auc"] == pytest.approx(1.0) and m["gini"] == pytest.approx(1.0)


def test_bootstrap_gain_is_zero_for_identical_models():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = rng.random(2000)
    g = ev.auc_gain_bootstrap(y, p, p, n=50)
    assert g["auc_gain"] == 0 and g["ci_low"] == 0 and g["ci_high"] == 0


def test_swap_set_groups_cover_every_loan_once():
    rng = np.random.default_rng(0)
    y, a, b = rng.integers(0, 2, 1000), rng.random(1000), rng.random(1000)
    assert ev.swap_set(y, a, b)["loans"].sum() == 1000


def test_approval_tradeoff_matches_direct_count():
    y = np.array([0, 0, 0, 1, 0, 1, 0, 1, 1, 1])
    p = np.arange(10) / 10
    t = ev.approval_tradeoff(y, {"m": p}, rates=(0.5,))
    approved = p <= np.quantile(p, 0.5)
    assert t["m_bad_rate_pct"].iloc[0] == pytest.approx(100 * y[approved].mean())


def test_outputs_hold_no_loan_level_rows():
    """Freddie Mac's terms: aggregates only. No published file may carry a loan identifier."""
    files = list((ROOT / "outputs").glob("*.csv"))
    if not files:
        pytest.skip("run src/run_all.py first")
    for f in files:
        cols = pd.read_csv(f, nrows=0).columns
        assert "loan_identifier" not in cols, f.name
        assert len(pd.read_csv(f)) < 1000, f"{f.name} looks loan-level"
