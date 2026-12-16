# Champion vs challenger: does machine learning beat a credit scorecard?

Banks still approve most loans with logistic-regression scorecards. Machine learning (here LightGBM, a gradient-boosted tree model) usually wins Kaggle competitions. This project asks whether it also wins **on a year it has never seen**, the test that counts when a lender uses the model for real.

**Answer: no, not on this data.** Boosting adds a little accuracy on familiar years and nothing on a new one. Feeding it more fields makes it *worse* on the new year, because it learns which year a loan comes from instead of how risky the borrower is.

![Champion vs challenger](outputs/champion_vs_challenger.png)

## The simple story (start here)

1. **The champion** is the logistic-regression scorecard from [freddie-mac-credit-risk](https://github.com/BANTON2023/freddie-mac-credit-risk). It uses 6 traits known on the day the loan is made, and it predicts default within 24 months.
2. **The challengers** are three LightGBM models, trained on exactly the same 2007 + 2012 loans:
   - **same 6:** the champion's 6 traits, so any gain comes from the model alone;
   - **monotone:** the same 6, forced to move the sensible way (a higher credit score never raises the PD), so a decline can be explained to a customer;
   - **all 16 fields:** every origination field, including those the champion dropped as stand-ins for the year.
3. **The exam:** all four models are scored on held-back 2007 + 2012 loans and on 50,000 loans from 2019.

## Five findings

**1. On familiar years, boosting wins a little.**
Test AUC: champion 0.853, LightGBM (same 6) 0.859. The gain of +0.006 is real (95% interval +0.003 to +0.010), but small.

**2. On 2019, the gain disappears.**
2019 AUC: champion 0.717, LightGBM (same 6) 0.717, monotone 0.714. The gain is 0.000 (95% interval −0.005 to +0.006). A lender approving its safest 85% of 2019 applicants would see 0.87% of approved loans default under either model.

**3. More fields made it worse on the new year.**
With all 16 fields, the test AUC jumps to 0.893, but the 2019 AUC falls to 0.689: −0.027 against the champion (95% interval −0.039 to −0.016). At an 85% approval rate it swaps out 2,802 loans that defaulted at 1.39% and swaps in 2,799 that defaulted at 2.36%. It leans hardest on the interest rate, which mostly reflects the market rate of the year, and on the property state and CLTV. Those fields described 2007–2012 well and 2019 badly.

**4. Explanations still work, and they make sense.**
Using SHAP on the monotone model, the credit score is the No. 1 reason for 68% of the loans it would decline, and debt-to-income for 13%. A score of 620 or less adds about 1.25 to the log-odds of default; above 780 it takes away about 0.45.

**5. No segment hides a win.**
Across 13 borrower segments in 2019 (credit score band, first-time buyer, number of borrowers, loan purpose, occupancy), the 6-trait models stay within 0.03 AUC of the champion, and neither is consistently ahead. The 16-field model is lower in 12 of the 13.

## What I would tell a model risk committee

- **Keep the scorecard as champion.** The challenger is not better on a new year, and the scorecard is easier to explain, audit and monitor.
- **Judge every challenger out of time.** A random test split rewarded the 16-field model with +0.040 AUC. A new year showed it was worse.
- **Boosting needs new information, not just a new algorithm.** With 6 traits already well binned, there was little left for trees to find. It earns its place with richer data: bureau payment history, bank transactions, app data. This is the situation in Nigerian digital lending.
- **If ML is used, constrain it.** The monotone model gave up almost nothing and guarantees decisions that make sense to a customer.

## Limits

- One out-of-time year (2019), whose defaults are partly shaped by COVID payment pauses (handled by the forbearance rule from the champion project).
- Six traits from the loan application only. With richer data the result could differ, and that is the next test.
- The Freddie Mac data has no protected attributes, so this is a segment-stability check, not a fairness audit.
- AUC compares ranking. Both 6-trait models overpredict 2019's level (about 2.6% against 1.22%). The champion project fixed that by recalibrating.

## How it was built

| Step | What it does | File |
|---|---|---|
| Data | Reads the champion's loans, split and PDs from the local SQLite database | `src/data.py` |
| Models | 3 LightGBM challengers; 6-setting tuning grid judged on 20% of the training loans; early stopping | `src/models.py` |
| Evaluation | AUC, Gini, KS, Brier; paired bootstrap of the AUC gain (500 resamples); approval trade-off; swap set; segment AUC | `src/evaluate.py` |
| Explanation | SHAP importance, credit-score effect, reason codes for declines | `src/explain.py` |
| Run | Everything above, plus the chart | `src/run_all.py` |
| Tests | 8 checks: no leakage, same traits as champion, monotone promise kept, metrics correct, no loan-level output | `tests/` |

## Run it

Needs the database from [freddie-mac-credit-risk](https://github.com/BANTON2023/freddie-mac-credit-risk) (steps 1–7). By default it looks in `~/freddie-data/freddie.db`; set `FREDDIE_DB` to use another path.

```powershell
python -m pip install -r requirements.txt
python src/run_all.py      # about 3 minutes
python -m pytest -q
```

## Data rules

Freddie Mac's terms allow publishing aggregates only. `outputs/` holds summaries, and a test fails if any output file has a loan identifier. Each loan's challenger PD stays in the local database (table `model_pd_challengers`).

Source: Freddie Mac Single-Family Loan-Level Dataset, sample vintages 2007, 2012 and 2019.
