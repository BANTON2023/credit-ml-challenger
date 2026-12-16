"""Load the loans and the champion scorecard's PDs from the Freddie Mac database.

The database is built by the sibling project freddie-mac-credit-risk (steps 1-7).
This project only READS it. Loan-level rows never leave it: Freddie Mac's terms
allow publishing aggregates only, so everything in outputs/ is a summary.
"""
import os
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(os.environ.get("FREDDIE_DB", Path.home() / "freddie-data" / "freddie.db"))

# The champion (logistic scorecard) uses these 6 traits, all known on the day the loan is made.
SAME6 = ["fico", "dti", "ltv", "rate_spread", "mi_pct", "n_borrowers"]

# The "wide" challenger gets every origination field, including the ones the
# champion left out on purpose because they track the calendar year (channel,
# original_upb, loan_purpose). It tests the claim that more data always helps.
WIDE_NUMERIC = SAME6 + ["cltv", "interest_rate", "original_upb"]
WIDE_CATEGORICAL = ["channel", "loan_purpose", "occupancy", "property_type", "first_time_buyer",
                    "n_units", "property_state"]

# Fields that are only known AFTER the loan is made. Using any of them would be
# leakage: the model would look brilliant in testing and be useless in real life.
# tests/test_no_leakage.py checks no feature list contains one.
POST_ORIGINATION = {"bad_24m", "defaulted", "default_period", "default_age", "ead", "defaulted_ex_fb",
                    "default_period_ex_fb", "default_age_ex_fb", "zero_balance_code", "end_status",
                    "first_period", "last_period", "last_age", "months_observed", "ever_forbearance",
                    "ever_modified", "vintage", "first_payment_date", "maturity_date"}

QUERY = """
SELECT d.loan_identifier, d.vintage, d.bad_24m,
       d.fico, d.dti, d.ltv, d.cltv, d.rate_spread, d.mi_pct, d.n_borrowers, d.interest_rate,
       d.original_upb, d.channel, d.loan_purpose, d.occupancy, d.property_type,
       d.first_time_buyer, d.n_units, o.property_state,
       s.sample, s.pd_24m AS champion_pd
FROM mart_pd_dataset d
JOIN int_loan_outcome o USING (loan_identifier)
JOIN model_pd_scores s USING (loan_identifier)
"""


def load() -> pd.DataFrame:
    """One row per loan. `sample` is the champion's own split (train / test / oot_2019),
    so both models are judged on exactly the same loans."""
    if not DB_PATH.exists():
        raise FileNotFoundError(f"{DB_PATH} not found: build freddie-mac-credit-risk first "
                                "(or set FREDDIE_DB to the database path).")
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query(QUERY, con)
    for c in WIDE_CATEGORICAL:
        df[c] = df[c].fillna("Missing").astype(str).astype("category")
    return df
