"""Champion vs challenger: does gradient boosting beat the logistic scorecard?

    python src/run_all.py

Reads the Freddie Mac database (built by freddie-mac-credit-risk), trains three
LightGBM challengers on the champion's own training loans, and judges all four
models on the test loans (2007 + 2012, unseen) and on 2019 (a later year, the
honest exam). Writes aggregates only to outputs/; each loan's challenger PD stays
inside the local database (table model_pd_challengers).
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import data
import evaluate as ev
import explain
import models

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
NAMES = {"champion_pd": "Champion: logistic scorecard", "same6": "LightGBM, same 6 traits",
         "monotone": "LightGBM, same 6, monotone", "wide": "LightGBM, all 16 fields"}
MODELS = list(NAMES)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = data.load()
    fitted = {}
    for name in models.SPECS:
        fitted[name] = models.fit(df, name)
        df[name] = models.predict(fitted[name], df, name)
        print(f"{name:9} chosen {fitted[name].chosen_setting_}")
    save_scores(df)

    # 1-3: ranking, certainty, level
    rows, gains = [], []
    for s in ("test", "oot_2019"):
        d = df[df["sample"] == s]
        for m in MODELS:
            rows.append({"set": s, "model": m, **ev.metrics(d["bad_24m"], d[m])})
        for m in models.SPECS:
            gains.append({"set": s, "challenger": m,
                          **ev.auc_gain_bootstrap(d["bad_24m"], d["champion_pd"], d[m])})
    metrics, gains = pd.DataFrame(rows), pd.DataFrame(gains)

    # 4: business view on 2019
    oot = df[df["sample"] == "oot_2019"].reset_index(drop=True)
    tradeoff = ev.approval_tradeoff(oot["bad_24m"], {m: oot[m] for m in MODELS})
    swaps = pd.concat([ev.swap_set(oot["bad_24m"], oot["champion_pd"], oot[m]).assign(challenger=m)
                       for m in models.SPECS])

    # 5: segments on 2019
    oot["fico_band"] = pd.cut(oot["fico"], [0, 680, 720, 760, 900], labels=["<=680", "681-720", "721-760", ">760"])
    segments = ev.segment_auc(oot, {m: oot[m] for m in MODELS},
                              {"credit score": "fico_band", "first-time buyer": "first_time_buyer",
                               "borrowers": "n_borrowers", "loan purpose": "loan_purpose",
                               "occupancy": "occupancy"})

    # SHAP on 2019 loans: the deployable model (monotone) and the wide one
    shap_imp, reasons, fico_effect = [], None, None
    for m in ("monotone", "wide"):
        feats = models.SPECS[m]["features"]
        sv = explain.shap_values(fitted[m], oot[feats])
        shap_imp.append(explain.importance(sv, feats).assign(model=m))
        if m == "monotone":
            declined = oot[m].to_numpy() > np.quantile(oot[m], 0.85)
            reasons = explain.reason_codes(sv, feats, declined)
            fico_effect = explain.effect_by_band(sv, oot[feats], "fico", [300, 620, 660, 700, 740, 780, 850])
    shap_imp = pd.concat(shap_imp)

    chosen = pd.DataFrame([{"model": m, **fitted[m].chosen_setting_} for m in models.SPECS])
    for frame, fname in ((metrics, "metrics"), (gains, "auc_gain_vs_champion"), (tradeoff, "approval_tradeoff"),
                         (swaps, "swap_set"), (segments, "segment_auc"), (shap_imp, "shap_importance"),
                         (reasons, "reason_codes"), (fico_effect, "shap_fico_effect"), (chosen, "chosen_settings")):
        frame.round(4).to_csv(OUT / f"{fname}.csv", index=False)
    print(metrics.round(4).to_string(index=False))
    print(gains.round(4).to_string(index=False))
    chart(metrics, gains, tradeoff, shap_imp)


def save_scores(df: pd.DataFrame) -> None:
    """Loan-level PDs stay in the local database, never in outputs/ (Freddie Mac terms)."""
    with sqlite3.connect(data.DB_PATH) as con:
        df[["loan_identifier", "sample", *models.SPECS]].to_sql("model_pd_challengers", con,
                                                                if_exists="replace", index=False)


def chart(metrics, gains, tradeoff, shap_imp) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"champion_pd": "#191919", "same6": "#9bbfe8", "monotone": "#257de0", "wide": "#f47230"}
    plt.rcParams.update({"font.family": "Segoe UI", "font.size": 10, "text.color": TEXT,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": MUTED})
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5.8), gridspec_kw={"width_ratios": [1, 1.1, 1]})

    # 1) AUC on test vs 2019, one line per model; labels nudged apart so close values don't overlap
    def spread(values: dict, gap: float) -> dict:
        out, last = {}, None
        for k in sorted(values, key=values.get):
            out[k] = values[k] if last is None else max(values[k], last + gap)
            last = out[k]
        return out

    auc = {m: metrics[metrics["model"] == m].set_index("set")["auc"] for m in MODELS}
    right = spread({m: auc[m]["oot_2019"] for m in MODELS}, 0.008)
    left = spread({m: auc[m]["test"] for m in MODELS}, 0.008)
    for m in MODELS:
        v = auc[m]
        a1.plot([0, 1], [v["test"], v["oot_2019"]], color=COL[m], marker="o", linewidth=2.2 if m != "same6" else 1.5)
        a1.text(1.04, right[m], f"{NAMES[m]}  {v['oot_2019']:.3f}", va="center", fontsize=9, color=COL[m])
        a1.text(-0.04, left[m], f"{v['test']:.3f}", va="center", ha="right", fontsize=9, color=COL[m])
    a1.set_xticks([0, 1], ["Test: 2007 + 2012\n(years it trained on)", "2019\n(a year it never saw)"])
    a1.set_xlim(-0.35, 1.9)
    a1.set_ylabel("AUC (1.0 = perfect ranking, 0.5 = coin toss)")
    a1.set_title("Boosting wins on familiar years, not on a new one", loc="left", fontsize=11)

    # 2) approval trade-off on 2019
    x = tradeoff["approval_rate_pct"]
    for m in MODELS:
        a2.plot(x, tradeoff[f"{m}_bad_rate_pct"], color=COL[m], marker="o", markersize=4,
                linewidth=2.2 if m != "same6" else 1.5, label=NAMES[m])
    a2.set_xlabel("Share of 2019 applicants approved (the safest first), %")
    a2.set_ylabel("Approved loans that defaulted within 24 months, %")
    a2.legend(frameon=False, fontsize=9, loc="upper left")
    a2.set_title("What a lender would feel: bad rate of approved 2019 loans", loc="left", fontsize=11)

    # 3) what each model leans on (SHAP), monotone vs wide
    order = (shap_imp[shap_imp["model"] == "wide"].sort_values("mean_abs_shap")["trait"].tolist())
    y = np.arange(len(order))
    for off, m in ((0.2, "monotone"), (-0.2, "wide")):
        s = shap_imp[shap_imp["model"] == m].set_index("trait")["mean_abs_shap"].reindex(order)
        a3.barh(y + off, s.fillna(0), height=0.38, color=COL[m], label=NAMES[m])
    a3.set_yticks(y, order)
    a3.set_xlabel("Average push on the log-odds of default (mean |SHAP|), 2019 loans")
    a3.legend(frameon=False, fontsize=9, loc="lower right")
    a3.set_title("What each model leans on", loc="left", fontsize=11)

    for ax in (a1, a2, a3):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color(GRID)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(length=0)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
    a3.grid(axis="x", color=GRID)
    a3.set_axisbelow(True)
    g = gains[(gains["set"] == "oot_2019") & (gains["challenger"] == "monotone")].iloc[0]
    fig.suptitle("Does gradient boosting beat a logistic scorecard on Freddie Mac mortgages?",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.text(0.01, 0.01, f"Source: Freddie Mac Single-Family Loan-Level Dataset, sample vintages 2007, 2012, 2019; "
             f"default = 90+ days late within 24 months. All models trained on the same 2007 + 2012 loans. "
             f"2019 AUC gain of the monotone model vs the champion: {g['auc_gain']:+.3f} "
             f"(95% interval {g['ci_low']:+.3f} to {g['ci_high']:+.3f}).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(OUT / "champion_vs_challenger.png", dpi=150)
    print(f"Wrote {OUT / 'champion_vs_challenger.png'}")


if __name__ == "__main__":
    main()
