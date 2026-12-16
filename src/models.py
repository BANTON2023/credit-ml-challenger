"""Three LightGBM challengers to the logistic scorecard.

  same6      Same 6 traits as the champion. Any gain comes from the model alone:
             trees can bend and combine traits; logistic regression on WoE cannot.
  monotone   Same 6 traits, but forced to move the "sensible" way (higher credit
             score never raises PD, higher LTV/DTI never lowers it). This is what
             a bank needs to explain a decline to a customer or a regulator.
  wide       Every origination field, including those the champion dropped as
             year proxies. Tests whether more data helps on a NEW year.

Training uses only the champion's train loans (2007 + 2012). 20% of them are held
back to decide when to stop adding trees (early stopping), so the test and 2019
loans are never looked at while training.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd

from data import SAME6, WIDE_CATEGORICAL, WIDE_NUMERIC

SEED = 7

# +1: PD may only rise as the trait rises; -1: only fall; 0: free.
MONOTONE = {"fico": -1, "dti": 1, "ltv": 1, "rate_spread": 1, "mi_pct": 0, "n_borrowers": -1}

PARAMS = dict(
    objective="binary",
    learning_rate=0.03,
    num_leaves=15,           # small trees: 2.7% bad rate means few bads to learn from
    min_child_samples=200,   # no leaf built on a handful of loans
    subsample=0.8, subsample_freq=1,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    n_estimators=3000,       # upper limit; early stopping picks the real number
    random_state=SEED,
    verbose=-1,
)

SPECS = {
    "same6": {"features": SAME6, "monotone": None},
    "monotone": {"features": SAME6, "monotone": [MONOTONE[f] for f in SAME6]},
    "wide": {"features": WIDE_NUMERIC + WIDE_CATEGORICAL, "monotone": None},
}


# A small tuning grid. Each setting is judged on the held-back 20% of TRAIN loans only,
# so a fair critic can't say the challenger lost because it was never tuned.
GRID = [{"num_leaves": nl, "min_child_samples": mcs} for nl in (7, 15, 31) for mcs in (100, 400)]


def fit(df: pd.DataFrame, name: str) -> lgb.LGBMClassifier:
    """Fit every grid setting, keep the one with the best AUC on the held-back loans."""
    spec = SPECS[name]
    train = df[df["sample"] == "train"]
    rng = np.random.default_rng(SEED)
    stop = rng.random(len(train)) < 0.2
    X, y = train[spec["features"]], train["bad_24m"]
    best, best_auc = None, -1.0
    for setting in GRID:
        params = {**PARAMS, **setting}
        if spec["monotone"]:
            params["monotone_constraints"] = spec["monotone"]
            params["monotone_constraints_method"] = "advanced"
        model = lgb.LGBMClassifier(**params)
        model.fit(X[~stop], y[~stop], eval_X=(X[stop],), eval_y=(y[stop],), eval_metric="auc",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        auc = model.best_score_["valid_0"]["auc"]
        if auc > best_auc:
            best, best_auc = model, auc
    best.chosen_setting_ = {k: best.get_params()[k] for k in GRID[0]} | {"trees": best.best_iteration_,
                                                                       "holdout_auc": round(best_auc, 4)}
    return best


def predict(model: lgb.LGBMClassifier, df: pd.DataFrame, name: str) -> np.ndarray:
    return model.predict_proba(df[SPECS[name]["features"]], num_iteration=model.best_iteration_)[:, 1]
