"""Build the Online Retail II repeat-purchase case study from the UCI workbook."""
import argparse
import json
from pathlib import Path

import pandas as pd

HORIZONS = (30, 60, 90)
REQUIRED = {"Invoice", "StockCode", "InvoiceDate", "Customer ID", "Country", "Quantity", "Price"}


def clean(raw, deduplicate=True):
    """Keep identifiable positive purchase lines; audit overlapping flags separately."""
    if REQUIRED - set(raw):
        raise ValueError(f"Missing columns: {sorted(REQUIRED-set(raw))}")
    df = raw.copy()
    df["Invoice"] = df["Invoice"].astype("string").str.strip()
    df["StockCode"] = df["StockCode"].astype("string").str.strip()
    df["Country"] = df["Country"].astype("string").str.strip()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    duplicates = raw.duplicated()
    cancel = df["Invoice"].str.upper().str.startswith("C", na=False)
    audit = {
        "raw_rows": len(raw),
        "raw_exact_duplicates": int(duplicates.sum()),
        "raw_missing_customer_id": int(df["Customer ID"].isna().sum()),
        "raw_cancelled_invoice_rows": int(cancel.sum()),
        "raw_negative_quantity_rows": int(df["Quantity"].lt(0).sum()),
    }
    if deduplicate:
        df = df.loc[~duplicates].copy()
    stages = [
        ("after_exact_deduplication", pd.Series(True, index=df.index)),
        ("after_identifiable_customer", df["Customer ID"].notna()),
        ("after_valid_date_and_invoice", df["InvoiceDate"].notna() & df["Invoice"].fillna("").ne("")),
        ("after_excluding_cancelled_invoices", ~cancel.reindex(df.index)),
        ("positive_purchase_lines", df["Quantity"].gt(0) & df["Price"].gt(0)),
    ]
    keep = pd.Series(True, index=df.index)
    for label, condition in stages:
        keep &= condition.fillna(False)
        audit[label] = int(keep.sum())
    sales = df.loc[keep].copy()
    sales["purchase_day"] = sales["InvoiceDate"].dt.normalize()
    return sales, audit


def customer_history(sales):
    """First and second distinct purchase dates; the market comes from day one."""
    x = sales.sort_values(["InvoiceDate", "Invoice", "StockCode", "Country"], kind="stable")
    days = x.drop_duplicates(["Customer ID", "purchase_day"])
    first = days.drop_duplicates("Customer ID").set_index("Customer ID")
    # Rank days directly; same-day invoices never count as a second visit.
    rank = days.groupby("Customer ID", sort=False).cumcount()
    second = days.loc[rank.eq(1)].set_index("Customer ID")["purchase_day"]
    result = first[["purchase_day", "Country"]].rename(columns={"purchase_day": "first_day", "Country": "market_origin"})
    result = result.join(second.rename("second_day"))
    result["days_to_return"] = (result["second_day"] - result["first_day"]).dt.days
    return result


def eligible(customers, observed_from, observed_to, warmup_days=90, horizon_days=90):
    # Use full start months and full follow-up. The final observed day is
    # excluded as it may be incomplete.
    left = observed_from + pd.Timedelta(days=warmup_days)
    right = observed_to - pd.Timedelta(days=horizon_days + 1)
    first_month = left if left.day == 1 else left + pd.offsets.MonthBegin(1)
    last_month = right if right.is_month_end else right - pd.offsets.MonthEnd(1)
    if first_month > last_month:
        raise ValueError("Not enough coverage for complete cohort months")
    selected = customers.loc[customers["first_day"].between(first_month, last_month)].copy()
    selected["cohort"] = selected["first_day"].dt.strftime("%Y-%m")
    selected["market"] = selected["market_origin"].map(
        lambda value: "Unknown" if pd.isna(value) or not str(value).strip() or str(value).strip().casefold() in ("unspecified", "unknown") else ("UK" if value == "United Kingdom" else "Non-UK")
    )
    return selected, (first_month, last_month)


def summarize(rows):
    n = len(rows)
    return {
        "customers": n,
        **{f"repeat_{h}": int(rows["days_to_return"].between(1, h).sum()) for h in HORIZONS},
        **{f"rate_{h}_pct": round(100 * rows["days_to_return"].between(1, h).sum() / n, 2) if n else None for h in HORIZONS},
    }


def charts(summary, cohorts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "online-retail-ii-cohorts"})
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.35), layout="constrained")
    pct = [100 * summary[f"repeat_{h}"] / summary["customers"] for h in HORIZONS]
    bars = ax.barh([f"Within {h} days" for h in HORIZONS], pct, color=["#A8CBD3", "#5798A5", "#126674"], height=.55)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in pct], padding=5, color="#183444", fontsize=11)
    ax.set_xlim(0, max(50, max(pct) + 10))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel("Share of eligible customers")
    ax.set_title("Repeat buying continued after the first month", loc="left", weight="bold", pad=15)
    ax.grid(axis="x", color="#E0E8ED")
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for ext in ("svg", "png"):
        fig.savefig(out / f"repeat_by_window.{ext}", dpi=200, bbox_inches="tight", metadata={"Date": None} if ext=="svg" else None)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.2, 3.3), layout="constrained")
    xpos = list(range(len(cohorts)))
    ax.plot(xpos, cohorts["rate_90_pct"], color="#126674", linewidth=2)
    ax.scatter(xpos, cohorts["rate_90_pct"], c="#126674", s=(cohorts["customers"]/cohorts["customers"].max()*62)+18, zorder=3)
    ax.axhline(summary["rate_90_pct"], color="#8C4D26", linestyle="--", linewidth=1, label="Overall rate")
    ticks = xpos[::2]
    ax.set_xticks(ticks, [cohorts.iloc[i]["cohort"] for i in ticks], rotation=32, ha="right")
    ax.set_ylim(0, min(100, max(60, cohorts["rate_90_pct"].max() + 8)))
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_title("90-day repeat rate by first observed month", loc="left", weight="bold", pad=15)
    ax.set_xlabel("Larger dots indicate larger cohorts")
    ax.grid(axis="y", color="#E0E8ED")
    ax.set_axisbelow(True)
    ax.legend(loc="best", frameon=False)
    for s in ax.spines.values():
        s.set_visible(False)
    for ext in ("svg", "png"):
        fig.savefig(out / f"cohort_repeat_90d.{ext}", dpi=200, bbox_inches="tight", metadata={"Date": None} if ext=="svg" else None)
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
    e, (left, right) = eligible(customers, start, end)
    overall = summarize(e)
    early = e.loc[e["days_to_return"].between(1, 90), "days_to_return"]
    cohorts = pd.DataFrame([{"cohort": name, **summarize(g)} for name, g in e.groupby("cohort", sort=True)])
    segments = pd.DataFrame([{"market": name, **summarize(g)} for name, g in e.groupby("market", sort=True)])
    sensitivity = []
    for n in (0, 90, 180):
        es, dates = eligible(customers, start, end, warmup_days=n)
        sensitivity.append({"check": f"{n}-day warm-up", "first_cohort": str(dates[0].date()), "last_cohort": str(dates[1].date()), **summarize(es)})
    without_dedup, _ = clean(raw, deduplicate=False)
    raw_history = customer_history(without_dedup)
    undedup, _ = eligible(raw_history, start, end)
    sensitivity.append({"check": "retained exact duplicates", "first_cohort": str(left.date()), "last_cohort": str(right.date()), **summarize(undedup)})
    a = {"sheets": {name: len(frame) for name, frame in sheets.items()}, "columns": len(raw.columns),
         "start": str(start.date()), "end": str(end.date()), **audit,
         "unique_buyers_all_dates": len(customers), "eligible_first_day": str(left.date()),
         "eligible_last_day": str(right.date()), "overall": overall,
         "median_days_returned_by_90": float(early.median())}
    assert sum(cohorts["customers"]) == overall["customers"] == sum(segments["customers"])
    for h in HORIZONS:
        k = f"repeat_{h}"
        assert sum(cohorts[k]) == overall[k] == sum(segments[k])
    assert 0 <= overall["repeat_30"] <= overall["repeat_60"] <= overall["repeat_90"] <= overall["customers"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(a, indent=2) + "\n", encoding="utf-8")
    cohorts.to_csv(output / "monthly_cohorts.csv", index=False, lineterminator="\n")
    segments.to_csv(output / "market_comparison.csv", index=False, lineterminator="\n")
    pd.DataFrame(sensitivity).to_csv(output / "sensitivity_checks.csv", index=False, lineterminator="\n")
    charts(overall, cohorts, figures)
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    print(json.dumps(run(args.workbook, args.output, args.figures), indent=2))


if __name__ == "__main__":
    main()
