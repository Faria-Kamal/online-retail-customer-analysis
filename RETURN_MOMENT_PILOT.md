# After a return: how often is there a second chance?

**Companion analysis to the repeat-purchase study and the prediction benchmark.**  
Lab-run on the public UCI Online Retail II workbook, 23 Dec 2026. All numbers are descriptive or planning assumptions, not causal effects.

The [prediction benchmark](RETURN_PREDICTION.md) asked who comes back. A related, practical question is what happens at the **return moment**: when a first-time buyer cancels or returns an item before buying again, is that a moment worth acting on? This note measures how often that moment occurs, whether those customers still come back, and what a controlled pilot would need in sample size and unit economics to test that idea.

It does **not** test any incentive, return-process redesign, or vendor methodology. The workbook has no margin, handling-cost, or incentive-cost fields.

![Return moment funnel and pilot sample sizes](figures/return_moment_pilot.svg)

## How a return is counted

Starting from the same **3,537** eligible customers (first observed purchase March 2010 – August 2011, with 90 days of observed follow-up), a return/cancellation record is a deduplicated raw workbook row that:

- has a usable Customer ID and a date, and belongs to an eligible customer;
- has an invoice number starting with `C` **or** a negative quantity;
- uses a product StockCode (contains a digit and is not the C2/C3 carriage code);
- falls **1 to 90 days after** the customer's first observed qualifying purchase.

Why these rules: every non-cancellation negative-quantity row in the workbook lacks a Customer ID, so identifiable returns are effectively C-invoice lines. Adjustment-only lines (StockCode M, POST, D, CRUK, etc.) are not returned goods; 81 such lines (22 customers) are excluded in the primary count. A return on day 0 is kept only in sensitivity checks because a same-day cancellation cannot be separated cleanly from the first order itself.

## What the data shows

| Group (primary definition) | Customers | Share of eligible | Repeaters within 90 days |
|---|---:|---:|---:|
| All eligible first-time buyers | 3,537 | 100.0% | 39.1% |
| Any return/cancellation, days 1–90 | 780 | 22.1% | 64.5% |
| Return **before** the next purchase | 490 | 13.9% | 43.5% |
| No return before the next purchase | 3,047 | 86.1% | 38.4% |
| Return only **after** a repeat purchase | 290 | 8.2% | 100.0% |

- **The return moment is early and fairly common.** 780 of 3,537 customers (22.1%) have a return/cancellation record within 90 days. 490 (13.9% of all eligible buyers, 62.8% of returners) return before their next purchase. Their median first return is **8 days** after the first purchase.
- **"Any return" is the wrong comparison.** Customers who return only after already buying again are repeaters by construction (290 of them, 100%). That is why the 64.5% repeat rate in the "any return" row is misleading.
- **Returning before the next purchase is associated with only a slightly higher repeat rate.** 43.5% of these 490 customers buy again within 90 days, versus 38.4% of everyone else: **+5.1 percentage points** (normal-approximation 95% CI 0.4 to 9.8 pp). This is a descriptive association, not evidence that a return causes or prevents a repeat purchase. It suggests a return is not, by itself, a strong "lost customer" signal in this dataset.
- **The pattern holds under reasonable variations:**

| Definition | Any return | Return before next purchase | Repeat rate (before vs not) | Gap |
|---|---:|---:|---:|---:|
| Primary: product lines, days 1–90 | 780 | 490 | 43.5% vs 38.4% | +5.1 pp |
| Include day 0, product lines | 826 | 540 | 42.6% vs 38.4% | +4.2 pp |
| All return lines, days 1–90 | 802 | 502 | 43.0% vs 38.4% | +4.6 pp |
| Include day 0, all return lines | 866 | 573 | 41.9% vs 38.5% | +3.4 pp |

The full numbers are in [`results/return_moment_summary.json`](results/return_moment_summary.json).

## What a controlled pilot would need

A realistic pilot would randomize customers **at the return moment** to the current process or a redesigned return experience. The table below asks how many returning first-time buyers are needed to detect a given absolute lift in the 90-day repeat rate, using the observed 43.5% repeat rate of the return-before-next-purchase group as the baseline, with two-sided alpha 0.05, 80% power, balanced arms, and no clustering.

| Lift to detect | Per arm | Total returners | Multiple of 490-returner pool | First-time buyers to screen (at 13.9% event rate) |
|---:|---:|---:|---:|---:|
| +5 pp | 1,559 | 3,118 | 6.4× | 22,507 |
| +8 pp | 611 | 1,222 | 2.5× | 8,821 |
| +10 pp | 391 | 782 | 1.6× | 5,645 |
| +12 pp | 272 | 544 | 1.1× | 3,927 |
| +15 pp | 174 | 348 | 0.7× | 2,512 |

- The entire historical pool (490 returners, split 245/245) can reliably detect only a lift of about **+12.6 pp** or larger. Of the options above, only +15 pp fits entirely within the pool. In practice, a pilot needs to run longer or across more first-time buyers to detect smaller, more plausible lifts.
- Detecting +5 pp needs about **3,118 returners**, roughly **6.4×** the historical pool. At the observed rate of 13.9% of first-time buyers reaching this moment, that means screening about **22,500 first-time buyers** — assuming this retailer's rates carried over, which a real pilot should not assume.
- "First-time buyers to screen" is an illustrative pipeline estimate: if every returner who returns before a second purchase is eligible and randomized, this is how many first-time buyers would be needed to produce the required returners.

## Illustrative break-even economics

The workbook has prices (in price units), not costs or margins. On days after the first purchase, the median positive invoice value is **274.6** (mean 411.6, 90th percentile 697.1; 11,073 invoices). The table below is a planning calculator, **not a measured result**: it shows the repeat-rate lift needed for a per-treated-return intervention to cover its net cost, where net cost = incentive + added process cost − handling savings per treated return, using the median repeat order value and hypothetical margins.

| Net cost per treated return | 20% margin | 30% margin | 40% margin |
|---:|---:|---:|---:|
| 2 | +3.6 pp | +2.4 pp | +1.8 pp |
| 5 | +9.1 pp | +6.1 pp | +4.6 pp |
| 10 | +18.2 pp | +12.1 pp | +9.1 pp |
| 20 | +36.4 pp | +24.3 pp | +18.2 pp |

Read it alongside the power table: at a 30% margin and a $5 net cost per treated return, the break-even lift is about +6.1 pp, which needs roughly 2,100 returners (about 15,100 first-time buyers screened). A 5 pp lift would break even only if the net cost were about $4.12 or less per treated return. Fixed setup costs are excluded, and real order values vary widely (mean above median), so these tables are for framing a pilot, not for forecasting profit.

## What this cannot say

- **It is not causal.** Buyers who return may differ from those who do not in ways the workbook does not record. The 95% CI around the +5.1 pp gap runs from 0.4 to 9.8 pp, so this sample cannot pin the association down precisely, and a pilot is needed to estimate an effect of any intervention.
- **A cancellation invoice is not the same as a physical return.** The data records credits/cancellations by invoice date; it does not link a return to the original order line, the reason for return, whether the item was resold, or fraud/abuse. Net revenue after refunds and reverse-logistics cost cannot be measured here.
- **It does not validate any incentive or vendor.** No incentive was tested, and no outside vendor's software or methodology was run or evaluated.
- **It is one retailer, 2009–2011.** Rates, invoice values and cost structures may not transfer to another retailer. Repeat rate here means one later purchase day within 90 days, not profit, loyalty or lifetime value.
- **Power assumptions are rough.** The normal approximation ignores clustering, multiple arms, multiple looks and attrition; a real experiment should be powered on its own control baseline and analysis plan, define whether the 90-day window starts at the return or at the first purchase, and pre-specify secondary outcomes such as contribution margin net of handling cost.

## What I would do next

If the goal is to test a return-moment direction, run a staged controlled pilot rather than a retrospective analysis:

1. **Stage 1 — measure the inputs (2–4 weeks).** In the chosen retail setting, measure the baseline repeat rate at the return moment, net handling cost per return, product margin, and the share of first-time buyers who reach a return. Replace the assumed 43.5% baseline and 13.9% event rate with local ones.
2. **Stage 2 — randomize at the return moment.** Assign eligible first-time buyers with a return to current process or the redesigned return process (add an incentive arm only if separately justified and funded). Primary outcome: repeat purchase in a fixed window; key secondary outcomes: net contribution after handling cost and any incentive, return processing time, repeat return rate. Pre-register the primary metric and stopping rule.
3. **Stage 3 — decide on economics, not repeat rate alone.** Treat the study as a success only if it lifts repeat purchase enough to cover the net cost of the intervention and any extra returns per repeat order. The tables above show the scale a credible pilot needs; the historical data alone is too small to settle a 5–8 pp question.

## Reproduce

From the repository root, with the UCI workbook downloaded to `data/online_retail_II.xlsx`:

```bash
python -m unittest discover -s tests -v
python analysis/return_moment.py path/to/online_retail_II.xlsx
```

The script writes [`results/return_moment_summary.json`](results/return_moment_summary.json), [`results/return_moment_pilot_power.csv`](results/return_moment_pilot_power.csv), [`results/return_moment_illustrative_economics.csv`](results/return_moment_illustrative_economics.csv) and `figures/return_moment_pilot.svg` / `.png`. No customer-level rows are exported.

**Data:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) (CC BY 4.0).
