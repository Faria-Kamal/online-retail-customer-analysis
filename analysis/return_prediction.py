"""Benchmark whether first-purchase features can rank 90-day repeat buyers.

The headline result in ``repeat_purchase.py`` is descriptive: 39.1% of eligible
customers bought again within 90 days. This script asks a narrower, testable
question: using only information from a customer's first purchase day, how well
can a simple model rank who will return within 90 days?

It uses a time-ordered split (earlier cohorts train, later cohorts test), reports
against the base rate, and includes a 30-day non-returner subgroup where a
follow-up campaign might plausibly be targeted.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repeat_purchase import clean, customer_history, eligible, summarize  # noqa: E402

TRAIN_END = pd.Timestamp("2011-02-28")
FEATURES = [
    "log_spend",
    "log_products",
    "log_avg_price",
    "is_uk",
    "is_non_uk",
    "month_sin",
    "month_cos",
]
SPEND_LABELS = ["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"]


def build_features(sales, selected):
    """Features known on the first purchase day plus the later-observed target."""
    x = sales.loc[sales["Customer ID"].isin(selected.index)].copy()
    x["first_day"] = x["Customer ID"].map(selected["first_day"])
    day1 = x.loc[x["purchase_day"].eq(x["first_day"])].copy()
    day1["spend"] = day1["Quantity"] * day1["Price"]
    g = day1.groupby("Customer ID")
    f = pd.DataFrame(
        {
            "n_lines": g.size(),
            "n_products": g["StockCode"].nunique(),
            "n_invoices": g["Invoice"].nunique(),
            "total_qty": g["Quantity"].sum(),
            "total_spend": g["spend"].sum(),
        }
    )
    f["avg_unit_price"] = f["total_spend"] / f["total_qty"]
    f = f.join(selected[["first_day", "market", "days_to_return"]])
    f["cohort"] = f["first_day"].dt.strftime("%Y-%m")
    f["repeat_90"] = f["days_to_return"].between(1, 90).astype(int)
    f["repeat_after_30"] = f["days_to_return"].between(31, 90).astype(int)
    f["log_spend"] = np.log1p(f["total_spend"])
    f["log_products"] = np.log1p(f["n_products"])
    f["log_avg_price"] = np.log1p(f["avg_unit_price"])
    f["is_uk"] = f["market"].eq("UK").astype(int)
    f["is_non_uk"] = f["market"].eq("Non-UK").astype(int)
    angle = 2 * np.pi * f["first_day"].dt.month / 12
    f["month_sin"] = np.sin(angle)
    f["month_cos"] = np.cos(angle)
    return f.reset_index()


def logistic_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def fit_and_score(model, train, test, target):
    model.fit(train[FEATURES], train[target])
    return model, model.predict_proba(test[FEATURES])[:, 1]


def wilson_interval(hits, n, z=1.96):
    """95% Wilson score interval for a binomial proportion."""
    if n == 0:
        return [None, None]
    p = hits / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(100 * (centre - half), 1), round(100 * (centre + half), 1)]


def bootstrap_auc(y_true, scores, draws=2000, seed=20261218):
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        values.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(v), 3) for v in np.percentile(values, [2.5, 97.5])]


def evaluate(y_true, scores):
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(scores, dtype=float)
    n = len(y)
    base = float(y.mean())
    k = int(np.ceil(n * 0.10))  # top decile, matching the decile table below
    order = np.argsort(-p, kind="mergesort")
    hits = int(y[order[:k]].sum())
    predicted = (p >= 0.5).astype(int)
    return {
        "customers": n,
        "repeaters": int(y.sum()),
        "base_rate_pct": round(100 * base, 1),
        "auc": round(float(roc_auc_score(y, p)), 3),
        "auc_95ci": bootstrap_auc(y, p),
        "accuracy_pct": round(100 * float((predicted == y).mean()), 1),
        "majority_baseline_accuracy_pct": round(100 * max(base, 1 - base), 1),
        "log_loss": round(float(log_loss(y, p, labels=[0, 1])), 3),
        "brier_score": round(float(brier_score_loss(y, p)), 3),
        "top_decile": {
            "customers": k,
            "repeaters": hits,
            "precision_pct": round(100 * hits / k, 1),
            "precision_wilson_95ci_pct": wilson_interval(hits, k),
            "recall_pct": round(100 * hits / int(y.sum()), 1),
            "excess_repeaters_vs_random": round(hits - k * base, 1),
            "lift": round((hits / k) / base, 2),
            "base_rate_pct": round(100 * base, 1),
        },
    }


def quintile_table(frame, train_end=TRAIN_END):
    """Spend quintiles using cut-points learned only from the training period."""
    train = frame.loc[frame["first_day"] <= train_end]
    edges = train["total_spend"].quantile([0, 0.2, 0.4, 0.6, 0.8, 1.0]).to_numpy(dtype=float, copy=True)
    edges[0] = -np.inf
    edges[-1] = np.inf
    out = frame.copy()
    out["quintile"] = pd.cut(out["total_spend"], bins=edges, labels=SPEND_LABELS)
    rows = []
    for label in SPEND_LABELS:
        group = out.loc[out["quintile"].eq(label)]
        tr = group.loc[group["first_day"] <= train_end]
        te = group.loc[group["first_day"] > train_end]
        rows.append(
            {
                "quintile": label,
                "spend_min": round(float(group["total_spend"].min()), 2),
                "spend_max": round(float(group["total_spend"].max()), 2),
                "all_customers": int(len(group)),
                "all_repeat_rate_pct": round(100 * float(group["repeat_90"].mean()), 1),
                "train_customers": int(len(tr)),
                "train_repeat_rate_pct": round(100 * float(tr["repeat_90"].mean()), 1),
                "test_customers": int(len(te)),
                "test_repeat_rate_pct": round(100 * float(te["repeat_90"].mean()), 1),
            }
        )
    edges_out = {
        f"p{int(round(q * 100))}": round(float(v), 2)
        for q, v in train["total_spend"].quantile([0.2, 0.4, 0.6, 0.8]).items()
    }
    return pd.DataFrame(rows), edges_out


def decile_table(y_true, scores):
    y = pd.Series(np.asarray(y_true, dtype=int), name="repeated_90")
    decile = pd.qcut(pd.Series(scores).rank(method="first"), 10, labels=False) + 1
    table = (
        pd.DataFrame({"risk_decile": decile.to_numpy(), "predicted": scores, "repeated_90": y})
        .groupby("risk_decile")
        .agg(
            customers=("repeated_90", "size"),
            repeaters=("repeated_90", "sum"),
            mean_predicted_pct=("predicted", lambda s: round(100 * float(s.mean()), 1)),
            actual_repeat_pct=("repeated_90", lambda s: round(100 * float(s.mean()), 1)),
        )
        .reset_index()
    )
    return table


def make_chart(deciles, quintiles, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "svg.fonttype": "none",
            "svg.hashsalt": "online-retail-ii-return-prediction",
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), layout="constrained")

    ax = axes[0]
    ax.plot(deciles["risk_decile"], deciles["actual_repeat_pct"], marker="o", color="#126674", linewidth=2, label="Actual repeat rate")
    ax.plot(deciles["risk_decile"], deciles["mean_predicted_pct"], marker="o", markersize=4, color="#8C4D26", linestyle="--", linewidth=1.5, label="Model prediction")
    ax.axhline(deciles["repeaters"].sum() / deciles["customers"].sum() * 100, color="#6B7B88", linestyle=":", linewidth=1.2, label="Test base rate")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title("Test customers by predicted risk", loc="left", weight="bold", pad=10)
    ax.set_xlabel("Risk decile (10 = highest predicted chance)")
    ax.set_ylabel("Share who repeated within 90 days")
    ax.grid(axis="y", color="#E0E8ED")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    x = np.arange(len(quintiles))
    ax.plot(x, quintiles["train_repeat_rate_pct"], marker="o", color="#5798A5", linewidth=2, label="Train cohorts")
    ax.plot(x, quintiles["test_repeat_rate_pct"], marker="o", color="#126674", linewidth=2, label="Test cohorts")
    ax.set_xticks(x, ["Q1", "Q2", "Q3", "Q4", "Q5"])
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title("Repeat rate by first-day spend quintile", loc="left", weight="bold", pad=10)
    ax.set_xlabel("First-day spend (Q1 lowest, Q5 highest)")
    ax.set_ylabel("Share who repeated within 90 days")
    ax.grid(axis="y", color="#E0E8ED")
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)

    for ext in ("svg", "png"):
        fig.savefig(
            out / f"return_prediction_benchmark.{ext}",
            dpi=200,
            bbox_inches="tight",
            metadata={"Date": None} if ext == "svg" else None,
        )
    plt.close(fig)


def run(workbook, output, figures):
    sheets = pd.read_excel(workbook, sheet_name=None)
    if len(sheets) != 2:
        raise ValueError("Expected the two sheets in the UCI Online Retail II workbook")
    raw = pd.concat(sheets.values(), ignore_index=True)
    valid_dates = pd.to_datetime(raw["InvoiceDate"], errors="coerce").dropna()
    start, end = (valid_dates.min().normalize(), valid_dates.max().normalize())
    sales, audit = clean(raw)
    customers = customer_history(sales)
    selected, (left, right) = eligible(customers, start, end)
    frame = build_features(sales, selected)
    assert len(frame) == len(selected) == 3537

    train_mask = frame["first_day"] <= TRAIN_END
    train, test = frame.loc[train_mask].copy(), frame.loc[~train_mask].copy()
    assert train["first_day"].max() <= TRAIN_END < test["first_day"].min()

    model, proba = fit_and_score(logistic_model(), train, test, "repeat_90")
    holdout = evaluate(test["repeat_90"], proba)
    holdout["accuracy_gain_vs_majority_pp"] = round(
        holdout["accuracy_pct"] - holdout["majority_baseline_accuracy_pct"], 1
    )
    coefficients = {
        name: round(float(value), 3)
        for name, value in zip(FEATURES, model[-1].coef_[0])
    }
    deciles = decile_table(test["repeat_90"], proba)
    quintiles, spend_edges = quintile_table(frame)

    # Same setup for customers who did not repeat in the first 30 days: can a
    # first-day model rank who will come back on days 31-90?
    sub = frame.loc[~frame["days_to_return"].between(1, 30)].copy()
    sub_train, sub_test = sub.loc[sub["first_day"] <= TRAIN_END], sub.loc[sub["first_day"] > TRAIN_END]
    sub_model, sub_proba = fit_and_score(logistic_model(), sub_train, sub_test, "repeat_after_30")
    subgroup = evaluate(sub_test["repeat_after_30"], sub_proba)
    subgroup["accuracy_gain_vs_majority_pp"] = round(
        subgroup["accuracy_pct"] - subgroup["majority_baseline_accuracy_pct"], 1
    )
    subgroup["description"] = "Customers with no repeat purchase in days 1-30; target is a purchase in days 31-90."
    subgroup["all_customers"] = int(len(sub))
    subgroup["all_later_returners"] = int(sub["repeat_after_30"].sum())
    subgroup["all_later_return_rate_pct"] = round(100 * float(sub["repeat_after_30"].mean()), 1)

    # A more flexible model on the same features is a robustness check, not the
    # headline model.
    gbm = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, random_state=0
    )
    gbm.fit(train[FEATURES], train["repeat_90"])
    gbm_proba = gbm.predict_proba(test[FEATURES])[:, 1]
    flexible = {
        "model": "HistGradientBoostingClassifier",
        "auc": round(float(roc_auc_score(test["repeat_90"], gbm_proba)), 3),
        **evaluate(test["repeat_90"], gbm_proba)["top_decile"],
    }
    flexible.pop("base_rate_pct", None)

    summary = {
        "data": {
            "workbook": str(Path(workbook).name),
            "raw_rows": audit["raw_rows"],
            "positive_purchase_lines": audit["positive_purchase_lines"],
            "eligible_customers": int(len(frame)),
            "first_day_min": str(frame["first_day"].min().date()),
            "first_day_max": str(frame["first_day"].max().date()),
            "first_30d_repeat_pct": summarize(selected)["rate_30_pct"],
            "repeat_90d_count": summarize(selected)["repeat_90"],
            "repeat_90d_pct": summarize(selected)["rate_90_pct"],
        },
        "split": {
            "method": "time-ordered by first observed purchase day; no shuffling",
            "train_end": str(TRAIN_END.date()),
            "train": {
                "customers": int(len(train)),
                "first_day_min": str(train["first_day"].min().date()),
                "first_day_max": str(train["first_day"].max().date()),
                "repeat_rate_pct": round(100 * float(train["repeat_90"].mean()), 1),
            },
            "test": {
                "customers": int(len(test)),
                "first_day_min": str(test["first_day"].min().date()),
                "first_day_max": str(test["first_day"].max().date()),
                "repeat_rate_pct": round(100 * float(test["repeat_90"].mean()), 1),
            },
        },
        "features": FEATURES,
        "model": "LogisticRegression (standardised, C=1.0)",
        "standardised_coefficients": coefficients,
        "holdout_90d": holdout,
        "subgroup_no_repeat_in_30d": subgroup,
        "robustness_flexible_model_90d": flexible,
        "spend_quintiles": {
            "note": "Quintile cut-points learned on training cohorts only and applied to test cohorts.",
            "train_internal_edges": spend_edges,
            "rows": quintiles.to_dict(orient="records"),
        },
        "notes": [
            "Features use only purchase lines on each customer's first observed purchase day.",
            "The target uses a later purchase on days 1-90 after that day; same-day invoices do not count.",
            "The top decile is the 10% of test customers with the highest predicted probability.",
            "Bootstrap 95% CI for AUC uses 2,000 paired resamples of the test set; seed 20261218.",
        ],
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "return_prediction_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    quintiles.to_csv(output / "spend_quintiles.csv", index=False, lineterminator="\n")
    deciles.to_csv(output / "return_risk_deciles.csv", index=False, lineterminator="\n")
    make_chart(deciles, quintiles, figures)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    summary = run(args.workbook, args.output, args.figures)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
