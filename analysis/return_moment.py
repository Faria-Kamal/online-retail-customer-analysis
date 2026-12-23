"""Examine the return moment among eligible first-time buyers.

The main repeat-purchase report deliberately removes cancellations and negative
quantities. This companion asks whether the *return moment* is a useful place
to intervene. It cannot estimate the effect of an incentive or validate a
vendor's methodology; it measures how often return/cancellation records occur
after a first purchase, how a return before the second purchase relates to
later repeat buying, and what a randomised pilot would need in sample size and
unit economics.

Primary definition: a return/cancellation record is a deduplicated raw row with
a usable Customer ID whose invoice starts with "C" or whose Quantity is
negative, is linked to an eligible customer, uses a product StockCode (contains
a digit and is not a carriage code), and falls 1 to 90 days after the
customer's first observed qualifying purchase. Day 0 and adjustment-only lines
are kept as sensitivity checks, not in the headline group.
"""
import argparse
import json
import sys
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from repeat_purchase import clean, customer_history, eligible, summarize  # noqa: E402

HORIZON_DAYS = 90
POWER_LIFTS_PP = (5.0, 8.0, 10.0, 12.0, 15.0)
ILLUSTRATIVE_MARGINS = (0.20, 0.30, 0.40)
ILLUSTRATIVE_NET_COSTS = (2.0, 5.0, 10.0, 20.0)
CARRIAGE_CODES = {"C2", "C3"}


def flag_return_lines(raw):
    """Flag cancellation invoices, negative quantities and non-product codes."""
    df = raw.copy()
    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["purchase_day"] = df["InvoiceDate"].dt.normalize()
    df["is_cancel_invoice"] = df["Invoice"].str.upper().str.startswith("C", na=False)
    df["is_negative_line"] = df["Quantity"].lt(0)
    df["is_return_line"] = df["is_cancel_invoice"] | df["is_negative_line"]
    code = df["StockCode"].str.upper()
    df["is_non_product_code"] = (
        ~df["StockCode"].str.contains(r"\d", regex=True, na=False)
        | code.isin(CARRIAGE_CODES)
    )
    return df


def audit_raw_returns(flags):
    has_id = flags["Customer ID"].notna()
    is_return = flags["is_return_line"]
    duplicates = flags.duplicated()
    return {
        "raw_rows": int(len(flags)),
        "raw_return_or_cancel_rows": int(is_return.sum()),
        "raw_return_rows_missing_customer_id": int((is_return & ~has_id).sum()),
        "raw_return_rows_without_date": int(
            (is_return & has_id & flags["purchase_day"].isna()).sum()
        ),
        "duplicate_return_rows": int((is_return & duplicates).sum()),
        "raw_cancel_invoice_rows": int(flags["is_cancel_invoice"].sum()),
        "raw_negative_quantity_rows": int(flags["is_negative_line"].sum()),
        "raw_cancel_and_negative_rows": int(
            (flags["is_cancel_invoice"] & flags["is_negative_line"]).sum()
        ),
        "raw_non_customer_negative_only_rows": int(
            (~flags["is_cancel_invoice"] & flags["is_negative_line"] & ~has_id).sum()
        ),
        "raw_non_product_code_return_rows": int(
            (is_return & flags["is_non_product_code"]).sum()
        ),
    }


def customer_return_frame(
    flags,
    selected,
    horizon=HORIZON_DAYS,
    min_day=1,
    product_only=True,
):
    """Attach first return day and pre-second-purchase return flag to customers."""
    dedup = flags.loc[~flags.duplicated()]
    mask = (
        dedup["is_return_line"]
        & dedup["Customer ID"].notna()
        & dedup["purchase_day"].notna()
    )
    if product_only:
        mask &= ~dedup["is_non_product_code"]
    ret = dedup.loc[mask, [
        "Invoice",
        "Customer ID",
        "purchase_day",
        "is_cancel_invoice",
        "is_negative_line",
    ]].copy()
    ret["Customer ID"] = ret["Customer ID"].astype("int64")
    ret = ret.loc[ret["Customer ID"].isin(selected.index)].join(
        selected[["first_day", "second_day", "days_to_return"]], on="Customer ID"
    )
    ret["days_since_first"] = (ret["purchase_day"] - ret["first_day"]).dt.days
    lines_all_dates = int(len(ret))
    ret = ret.loc[ret["days_since_first"].between(min_day, horizon)].copy()

    first = ret.groupby("Customer ID").agg(
        first_return_day=("purchase_day", "min"),
        return_lines_90d=("purchase_day", "size"),
        cancel_lines_90d=("is_cancel_invoice", "sum"),
        negative_lines_90d=("is_negative_line", "sum"),
    )
    frame = selected.join(first)
    frame["has_return_90"] = frame["first_return_day"].notna()
    frame["first_return_days"] = (
        frame["first_return_day"] - frame["first_day"]
    ).dt.days
    # A return after the second purchase cannot have prompted that purchase.
    frame["return_before_second"] = frame["has_return_90"] & (
        frame["second_day"].isna() | (frame["first_return_day"] < frame["second_day"])
    )
    frame["repeat_90"] = frame["days_to_return"].between(1, horizon).astype(int)
    audit = {
        "eligible_return_lines_all_dates": lines_all_dates,
        "eligible_return_lines_in_window": int(len(ret)),
        "eligible_customers_with_return_in_window": int(
            frame["has_return_90"].sum()
        ),
    }
    return frame, ret, audit


def add_purchase_after_return(frame, sales, horizon=HORIZON_DAYS):
    """Flag customers with a positive purchase after the first return, in window."""
    positive = sales.loc[
        sales["Customer ID"].isin(frame.index), ["Customer ID", "purchase_day"]
    ].drop_duplicates()
    sub = frame.loc[
        frame["return_before_second"], ["first_day", "first_return_day"]
    ]
    later = positive.merge(sub, left_on="Customer ID", right_index=True)
    later = later.loc[
        later["purchase_day"].gt(later["first_return_day"])
        & (later["purchase_day"] - later["first_day"]).dt.days.le(horizon)
    ]
    frame["purchase_after_return"] = frame.index.isin(set(later["Customer ID"]))
    return frame


def group_stats(frame, mask):
    rows = frame.loc[mask]
    n = int(len(rows))
    repeaters = int(rows["repeat_90"].sum())
    return {
        "customers": n,
        "repeaters_within_90d": repeaters,
        "repeat_rate_90d_pct": round(100 * repeaters / n, 1) if n else None,
    }


def rate_difference_ci_pp(frame, a_mask, b_mask, alpha=0.05):
    """Observed repeat-rate difference and normal-approximation 95% CI (pp)."""
    a = frame.loc[a_mask, "repeat_90"].astype(float)
    b = frame.loc[b_mask, "repeat_90"].astype(float)
    diff = float(a.mean() - b.mean())
    se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z = NormalDist().inv_cdf(1 - alpha / 2.0)
    return round(100 * diff, 1), [
        round(100 * (diff - z * se), 1),
        round(100 * (diff + z * se), 1),
    ]


def definition_stats(frame):
    before = frame["return_before_second"]
    return {
        "any_return_in_window": group_stats(frame, frame["has_return_90"]),
        "return_before_second": group_stats(frame, before),
        "not_return_before_second": group_stats(frame, ~before),
        "return_after_second_purchase": group_stats(
            frame, frame["has_return_90"] & ~before
        ),
        "median_days_to_first_return_before_second": float(
            frame.loc[before, "first_return_days"].median()
        )
        if before.any()
        else None,
        "repeat_rate_gap_pp": round(
            100
            * (
                float(frame.loc[before, "repeat_90"].mean())
                - float(frame.loc[~before, "repeat_90"].mean())
            ),
            1,
        ),
    }


def sample_size_per_arm(p0, lift_pp, alpha=0.05, power=0.80):
    """Normal-approximation two-proportion sample size per arm (no continuity correction)."""
    if not (0 < p0 < 1):
        raise ValueError("p0 must be between 0 and 1")
    if lift_pp <= 0:
        raise ValueError("lift_pp must be positive")
    p1 = p0 + lift_pp / 100.0
    if p1 >= 1:
        raise ValueError("lift takes p1 to or above 1")
    z_alpha = NormalDist().inv_cdf(1 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    pbar = (p0 + p1) / 2.0
    numerator = (
        z_alpha * sqrt(2 * pbar * (1 - pbar))
        + z_power * sqrt(p0 * (1 - p0) + p1 * (1 - p1))
    )
    return int(ceil((numerator / (p1 - p0)) ** 2))


def minimum_detectable_lift(p0, n_per_arm, alpha=0.05, power=0.80):
    """Smallest absolute lift (percentage points) detectable with fixed balanced n."""
    lo, hi = 1e-6, 100 * (1 - p0)
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if sample_size_per_arm(p0, mid, alpha, power) <= n_per_arm:
            hi = mid
        else:
            lo = mid
    return hi


def break_even_lift_pct(net_cost_per_treated, contribution_per_repeat):
    """Absolute repeat-rate lift needed to cover a net per-customer intervention cost."""
    if contribution_per_repeat <= 0:
        raise ValueError("contribution_per_repeat must be positive")
    if net_cost_per_treated < 0:
        return 0.0
    return 100.0 * net_cost_per_treated / contribution_per_repeat


def planning_tables(frame, pool_mask, median_order_value):
    """Power and illustrative break-even tables for a return-moment pilot."""
    pool = frame.loc[pool_mask]
    n_pool = int(len(pool))
    n_all = int(len(frame))
    p0 = float(pool["repeat_90"].mean())
    n_arm_available = n_pool // 2
    event_rate = n_pool / n_all
    power_rows = []
    for lift in POWER_LIFTS_PP:
        n_arm = sample_size_per_arm(p0, lift)
        total = 2 * n_arm
        power_rows.append(
            {
                "lift_pp": lift,
                "customers_per_arm": n_arm,
                "total_returners_needed": total,
                "available_returners_total": n_pool,
                "available_returners_per_arm": n_arm_available,
                "fits_historical_pool": bool(total <= n_pool),
                "multiple_of_historical_pool": round(total / n_pool, 1),
                "first_time_buyers_to_screen_at_observed_rate": int(
                    ceil(total / event_rate)
                ),
            }
        )
    economics_rows = []
    for cost in ILLUSTRATIVE_NET_COSTS:
        row = {"net_cost_per_treated_return": cost}
        for margin in ILLUSTRATIVE_MARGINS:
            contribution = median_order_value * margin
            row[f"break_even_lift_pct_margin_{int(round(margin * 100))}"] = round(
                break_even_lift_pct(cost, contribution), 1
            )
        economics_rows.append(row)
    total_needed_5pp = 2 * sample_size_per_arm(p0, 5.0)
    return {
        "baseline_repeat_rate_pct": round(100 * p0, 1),
        "historical_return_before_second_pool": n_pool,
        "share_of_eligible_customers_pct": round(100 * event_rate, 1),
        "balanced_per_arm_in_historical_pool": n_arm_available,
        "power_assumptions": "two-sided alpha 0.05, 80% power, balanced arms, no clustering",
        "minimum_detectable_lift_pp_with_historical_pool": round(
            minimum_detectable_lift(p0, n_arm_available), 1
        ),
        "total_returners_needed_for_5pp_lift": int(total_needed_5pp),
        "historical_pool_multiple_needed_for_5pp": round(
            total_needed_5pp / n_pool, 1
        ),
        "first_time_buyers_to_screen_for_5pp_at_observed_rate": int(
            ceil(total_needed_5pp / event_rate)
        ),
        "power_by_lift": power_rows,
        "illustrative_median_repeat_order_value": round(float(median_order_value), 2),
        "illustrative_economics": economics_rows,
        "illustrative_economics_note": (
            "Hypothetical margins, not measured. Uses median positive invoice value "
            "on days after the first purchase. Net cost includes incentive and added "
            "process cost minus handling savings per treated return; fixed setup costs excluded."
        ),
    }


def make_chart(frame, pool_mask, power_rows, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "svg.fonttype": "none",
            "svg.hashsalt": "online-retail-ii-return-moment",
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), layout="constrained")

    ax = axes[0]
    total = len(frame)
    stages = [
        ("Eligible first-time buyers", total),
        ("Return/cancellation, days 1-90", int(frame["has_return_90"].sum())),
        ("Return before second purchase", int(frame["return_before_second"].sum())),
        (
            "Repeated within 90 days",
            int((frame["repeat_90"].eq(1) & frame["return_before_second"]).sum()),
        ),
    ]
    labels = [s[0] for s in stages][::-1]
    counts = [s[1] for s in stages][::-1]
    colors = ["#9BB7BF", "#5798A5", "#126674", "#8C4D26"][::-1]
    bars = ax.barh(labels, counts, color=colors, height=0.58)
    ax.bar_label(
        bars,
        labels=[f"{c:,} ({100 * c / total:.1f}%)" for c in counts],
        padding=4,
        fontsize=8.5,
        color="#183444",
    )
    ax.set_xlim(0, total * 1.32)
    ax.set_xlabel("Customers")
    ax.set_title("Who reaches the return moment?", loc="left", weight="bold", pad=10)
    ax.grid(axis="x", color="#E0E8ED")
    ax.set_axisbelow(True)

    ax = axes[1]
    lifts = [r["lift_pp"] for r in power_rows]
    needed = [r["total_returners_needed"] for r in power_rows]
    pool_n = int(pool_mask.sum())
    bar_colors = [
        "#126674" if r["fits_historical_pool"] else "#9BB7BF" for r in power_rows
    ]
    bars = ax.bar(
        [f"+{l:g}pp" for l in lifts], needed, color=bar_colors, width=0.62
    )
    ax.axhline(pool_n, color="#8C4D26", linestyle="--", linewidth=1.4)
    ax.text(
        0.99,
        0.985,
        f"Dashed line: {pool_n}-returner historical pool",
        transform=ax.transAxes,
        color="#8C4D26",
        fontsize=8.5,
        va="top",
        ha="right",
    )
    ax.bar_label(
        bars,
        labels=[f"{n:,}" for n in needed],
        padding=3,
        fontsize=8.2,
        color="#183444",
    )
    ax.set_ylim(0, max(needed) * 1.22)
    ax.set_ylabel("Returners needed (both arms)")
    ax.set_xlabel("Absolute lift in 90-day repeat rate to detect")
    ax.set_title(
        f"A {pool_n}-returner pool detects only large lifts",
        loc="left",
        weight="bold",
        pad=10,
    )
    ax.grid(axis="y", color="#E0E8ED")
    ax.set_axisbelow(True)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)

    for ext in ("svg", "png"):
        fig.savefig(
            out / f"return_moment_pilot.{ext}",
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
    assert len(selected) == 3537

    flags = flag_return_lines(raw)
    r_audit = audit_raw_returns(flags)
    frame, ret, primary_audit = customer_return_frame(
        flags, selected, horizon=HORIZON_DAYS, min_day=1, product_only=True
    )
    assert len(frame) == len(selected)
    has = frame["has_return_90"]
    before = frame["return_before_second"]
    frame = add_purchase_after_return(frame, sales)
    after = frame["purchase_after_return"] & before
    assert int(after.sum()) == int(frame.loc[before, "repeat_90"].sum())
    assert bool((frame.loc[after, "repeat_90"] == 1).all())

    sensitivities = {}
    for label, min_day, product_only in [
        ("include_day_0_product_codes", 0, True),
        ("days_1_90_all_return_lines", 1, False),
        ("include_day_0_all_return_lines", 0, False),
    ]:
        sframe, sret, saudit = customer_return_frame(
            flags, selected, horizon=HORIZON_DAYS, min_day=min_day, product_only=product_only
        )
        s = definition_stats(sframe)
        s["return_lines_in_window"] = int(len(sret))
        s["return_lines_all_dates"] = saudit["eligible_return_lines_all_dates"]
        sensitivities[label] = s

    sales_e = sales.loc[sales["Customer ID"].isin(selected.index)].copy()
    sales_e["line_spend"] = sales_e["Quantity"] * sales_e["Price"]
    sales_e = sales_e.join(selected[["first_day"]], on="Customer ID")
    post_orders = (
        sales_e.loc[sales_e["purchase_day"].gt(sales_e["first_day"])]
        .groupby("Invoice")["line_spend"]
        .sum()
    )
    median_order_value = float(post_orders.median())

    planning = planning_tables(frame, before, median_order_value)
    pool_stats = group_stats(frame, before)
    first_ret_before = frame.loc[before, "first_return_days"]

    summary = {
        "data": {
            "workbook": str(Path(workbook).name),
            "raw_rows": r_audit["raw_rows"],
            "positive_purchase_lines": audit["positive_purchase_lines"],
            "eligible_customers": int(len(frame)),
            "first_day_min": str(left.date()),
            "first_day_max": str(right.date()),
            "headline_repeat_90d_pct": summarize(selected)["rate_90_pct"],
        },
        "return_or_cancel_audit": {
            **r_audit,
            **primary_audit,
            "eligible_return_lines_all_dates": primary_audit[
                "eligible_return_lines_all_dates"
            ],
        },
        "primary_definition": (
            "Product-code return/cancellation records 1-90 days after the first "
            "observed qualifying purchase: deduplicated raw rows with a Customer "
            "ID, linked to an eligible customer, Invoice starting with C or "
            "Quantity < 0, StockCode containing a digit and not C2/C3 carriage."
        ),
        "return_moment": {
            "all_eligible": group_stats(frame, pd.Series(True, index=frame.index)),
            "any_return_or_cancel_1_to_90d": {
                **group_stats(frame, has),
                "share_of_eligible_pct": round(100 * float(has.mean()), 1),
                "return_lines_in_window": int(primary_audit["eligible_return_lines_in_window"]),
                "median_days_to_first_return": float(
                    frame.loc[has, "first_return_days"].median()
                ),
            },
            "no_return_or_cancel_1_to_90d": group_stats(frame, ~has),
            "return_before_second_purchase": {
                **pool_stats,
                "share_of_eligible_pct": round(100 * float(before.mean()), 1),
                "share_of_any_returners_pct": round(
                    100 * float(before.sum() / has.sum()), 1
                ),
                "median_days_to_first_return": float(first_ret_before.median()),
                "later_purchase_after_return_within_90d": int(after.sum()),
                "later_purchase_after_return_pct": round(
                    100 * float(after.sum() / before.sum()), 1
                ),
            },
            "not_return_before_second_purchase": group_stats(frame, ~before),
            "return_only_after_second_purchase": group_stats(frame, has & ~before),
            "difference_in_repeat_rate_pp": rate_difference_ci_pp(frame, before, ~before)[0],
            "difference_in_repeat_rate_95ci_pp": rate_difference_ci_pp(frame, before, ~before)[1],
            "timing_note": (
                "Any return by day 90 is not a clean return-moment comparison: a "
                "return can occur after the repeat purchase. The before-second-"
                "purchase cut is a descriptive association, not a causal effect."
            ),
        },
        "sensitivity_definitions": sensitivities,
        "pilot_planning": planning,
        "repeat_order_value_context": {
            "positive_post_first_day_invoices": int(len(post_orders)),
            "mean": round(float(post_orders.mean()), 1),
            "median": round(median_order_value, 1),
            "p90": round(float(post_orders.quantile(0.9)), 1),
            "note": (
                "Price units in the workbook; margin, handling cost and incentive "
                "cost are not in the data."
            ),
        },
        "notes": [
            "Return/cancellation lines are cancellation invoices (Invoice starts with C) or negative Quantity rows, exact-deduplicated, with a usable Customer ID and date, linked to eligible customers.",
            "All non-cancellation negative-quantity rows in this workbook lack a Customer ID, so identifiable returns are effectively C-invoice lines; adjustment-only lines (M, POST, D, CRUK, carriage codes, etc.) are excluded from the primary count by the product-code rule.",
            "A return is counted from day 1 (the day after the first observed qualifying purchase) through day 90; day-0 and adjustment-inclusive variants are reported as sensitivity checks.",
            "Return before second purchase means the first return day is strictly before the next distinct positive purchase day, or no next positive purchase was observed within 90 days.",
            "The pilot power calculation uses the observed 90-day repeat rate among return-before-second customers as an illustrative control baseline; a real pilot should use its own control baseline and allow for clustering.",
            "Economics tables are explicitly hypothetical and are not estimates of R2 or any vendor's results.",
        ],
    }

    output.mkdir(parents=True, exist_ok=True)
    (output / "return_moment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    pd.DataFrame(planning["power_by_lift"]).to_csv(
        output / "return_moment_pilot_power.csv", index=False, lineterminator="\n"
    )
    pd.DataFrame(planning["illustrative_economics"]).to_csv(
        output / "return_moment_illustrative_economics.csv",
        index=False,
        lineterminator="\n",
    )
    make_chart(frame, before, planning["power_by_lift"], figures)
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
