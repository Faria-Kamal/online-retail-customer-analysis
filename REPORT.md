# Online Retail II: How soon do customers buy again?

**Faria Kamal · Data analytics portfolio case study**

A 30-day repeat rate is easy to report, but what does it miss? This project follows identifiable buyers from their first observed purchase and looks at what changes when they are given a longer window to return.

## What I found

1,382 of 3,537 customers bought again on a different day within 90 days (39.1%). At 30 days, 16.8% had bought again. Another 788 returned between days 31 and 90, more than half of those who returned by day 90. Among customers who returned within 90 days, the median time to return was **35 days**.

| Time after first observed purchase | Customers who returned | Repeat rate |
|---|---:|---:|
| 30 days | 594 | 16.8% |
| 60 days | 1,070 | 30.3% |
| 90 days | 1,382 | 39.1% |

![Cumulative 30-, 60- and 90-day repeat purchase rates](figures/repeat_by_window.svg)

## What changed month to month

The monthly 90-day rate ranged from 15.8% in 2010-12 (76 customers) to 52.0% in 2011-07 (102 customers). Some points come from small cohorts, so a peak alone is not evidence of improvement.

![90-day repeat rates by first observed purchase month](figures/cohort_repeat_90d.svg)

The observed 90-day rate was 38.6% for UK starters (3,195 customers) and 44.1% for non-UK starters (338). The non-UK group pools different markets and is much smaller. This is a comparison, not evidence that location caused a customer to return.

## How the numbers were built

1. Combine both sheets. Remove exact duplicate rows and keep rows with a customer ID, a valid invoice and date, and positive quantity and price. Exclude invoice numbers beginning with C.
2. Count distinct purchase dates per customer. A second invoice on the same calendar day does not count as a return.
3. Start with full months after a 90-day warm-up. Include first observed purchases from March 2010 to August 2011. Every included customer has 90 days of follow-up; the final recorded day is treated as potentially incomplete.
4. Compare 30, 60 and 90 days using the same customers. Market means the country on the first qualifying purchase, not necessarily where the customer lived.

| Data checks, in order | Rows remaining |
|---|---:|
| Raw rows | 1,067,371 |
| After exact deduplication | 1,033,036 |
| After requiring a usable customer ID | 797,885 |
| After checking date and invoice | 797,885 |
| After removing cancellation invoices | 779,495 |
| After requiring positive quantity and price | 779,425 |

The filtered data contained **5,878** identifiable buyers across all dates. The main comparison uses the **3,537** who met the cohort and follow-up rules. Keeping the exact duplicate rows left the 90-day result unchanged (39.1%). The rate was 44.4% with no warm-up and 39.2% with 180 days, compared with 39.1% in the main analysis. Those choices also change which calendar cohorts are included.

## What I would do next

Track 90-day repeat buying as the main measure and use 30 days as an early signal. If testing a follow-up reminder, randomly assign eligible new buyers to receive it or not, then compare their 90-day repeat rates. The historical differences in this report do not show that a reminder would work.

### What this can’t tell us

- A first purchase here means the first one seen in the workbook, not necessarily the first one ever. A warm-up helps but cannot recover earlier records.
- 22.8% of raw rows had no usable customer ID. Repeat buying can only be measured for identifiable customers; that may make these rates unrepresentative of all shoppers.
- Positive purchase lines exclude returns and cancellations but do not measure net sales, profitability or whether an order was later returned.
- The data represents one retailer in 2009–2011 and does not establish what shoppers do today.

**Follow-up:** [Can a first purchase predict who comes back?](RETURN_PREDICTION.md) adds a time-ordered prediction benchmark. First-day information gave a small lift over the base rate, not a reliable individual prediction.

**Follow-up 2:** [After a return: how often is there a second chance?](RETURN_MOMENT_PILOT.md) examines return/cancellation records after a first purchase and what a controlled pilot at the return moment would need. A return before the next purchase was not a strong churn signal here (43.5% still repeated vs 38.4% of others), and detecting a 5 pp pilot lift would need about 3,118 returners, roughly 6.4× the historical pool. That note is exploratory and does not validate any incentive or vendor.

## Reproduce it

- [Original data audit](notebooks/01_data_quality_audit.ipynb) and [repeat-purchase notebook](notebooks/02_repeat_purchase.ipynb)
- [Analysis script](analysis/repeat_purchase.py) and [setup instructions](README.md#reproduce-the-analysis)
- [Summary](results/summary.json), [monthly cohorts](results/monthly_cohorts.csv), [markets](results/market_comparison.csv) and [sensitivity checks](results/sensitivity_checks.csv)

**Source:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). Dataset licence: CC BY 4.0. The repository contains aggregate results only from the new analysis; the original audit notebook is retained as a separate exploratory artifact.
