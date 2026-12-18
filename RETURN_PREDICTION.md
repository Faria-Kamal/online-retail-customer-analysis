# Online Retail II: Can a first purchase predict who comes back?

**Faria Kamal — Data analytics portfolio, follow-up analysis**

The main case study found that **39.1%** of eligible customers bought again within 90 days, while only **16.8%** did so within 30 days. A natural next question is whether the first purchase contains enough signal to rank customers by their chance of returning.

This follow-up adds a deliberately simple, **time-ordered prediction benchmark**. The short answer: first-day information separates groups a little, but it is weak for predicting individuals.

## Headline result: modest lift, not a reliable individual prediction

Two earlier cohorts were used for training (2,825 customers, March 2010 to February 2011); the last six months were held out as a test period (712 customers, March to August 2011). The model uses only what was known on each customer's first observed purchase day.

| Test-period result (712 customers) | Value | Reference point |
|---|---:|---:|
| Customers who repeated within 90 days | 316 (44.4%) | base rate |
| Model accuracy at 0.5 threshold | 56.9% | 55.6% for always predicting "no repeat" |
| ROC AUC | 0.625 | 0.5 = random ranking; 95% CI 0.583–0.665 |
| Top 10% by predicted risk | 72 customers, 41 repeated (56.9%) | 44.4% base rate; Wilson 95% CI 45.4–67.7% |
| Lift in the top 10% | 1.28× | 1.0 = no better than the base rate |
| Repeaters captured by the top 10% | 41 of 316 (13.0%) | random 10% would capture about 31.6 |
| Bottom vs top risk decile | 27.8% vs 56.9% repeated | bottom 72 customers vs top 72 |

The top decile is **12.5 percentage points above the base rate**, about **9 extra repeaters** compared with picking 72 customers at random. The bottom-to-top spread shows the scores do rank customers, but the middle deciles are noisy and most of the top decile still did not return.

![Return prediction benchmark](figures/return_prediction_benchmark.svg)

## The clearest signal: first-day spend

First-day spend shows a steady gradient. The table uses spending cut-points learned on the training cohorts only and applies the same cut-points to the test cohorts. Each training quintile has 565 customers; test group sizes differ slightly because the cut-points come from training.

| First-day spend group | Observed range | Training repeat rate | Test repeat rate | All eligible |
|---|---:|---:|---:|---:|
| Q1 lowest | 1.55–147.45 | 26.5% | 33.8% | 28.1% |
| Q2 | 147.55–231.79 | 32.0% | 38.9% | 33.3% |
| Q3 | 231.93–333.49 | 38.6% | 46.8% | 40.4% |
| Q4 | 333.74–526.96 | 43.4% | 50.4% | 44.7% |
| Q5 highest | 527.94–39,916.50 | 48.1% | 52.9% | 49.1% |

The ordering is monotonic in both periods: higher first-day spend is associated with a higher repeat rate. This is a descriptive association, not evidence that spending more causes a customer to return. It is also the main reason the model has any signal at all: in the fitted logistic model, log spend and log number of distinct products have positive coefficients, while log average unit price has a small negative coefficient.

## What about customers who did not return in the first 30 days?

The main report highlights 788 customers who returned only on days 31–90. A practical targeting question is whether first-day information can identify them at day 30, when they have not yet repeated. It can, but only weakly.

Using the same features and time split for the 2,943 customers with no repeat in days 1–30 (788 later returners, 26.8%), the test subgroup has 583 customers and 187 later returners (32.1%).

| Test subgroup: no repeat in days 1–30 | Value | Reference point |
|---|---:|---:|
| ROC AUC | 0.611 | 95% CI 0.565–0.658 |
| Accuracy at 0.5 threshold | 67.6% | 67.9% for always predicting "no later repeat" |
| Top 10% by predicted risk | 59 customers, 23 returned on days 31–90 (39.0%) | 32.1% base rate; Wilson 95% CI 27.6–51.7% |
| Lift in the top 10% | 1.22× | about 4 extra returners vs random |

For this subgroup, model accuracy is actually slightly **worse** than the majority-class baseline, while the top decile shows a small lift. That combination is exactly why accuracy alone is a poor scorecard for a rare-event targeting problem.

## Checks and robustness

- **Flexible model check:** A gradient-boosted tree model on the same features achieved AUC 0.601 and top-decile precision 58.3% (42 of 72, lift 1.31). A more flexible model did not materially change the conclusion.
- **Time-ordered split:** Training uses earlier cohorts and testing uses later cohorts, with no shuffling. This is stricter than a random split because it tests whether the pattern holds for future customers. The test period also had a higher repeat rate (44.4%) than training (37.7%), which is a reminder that base rates drift.
- **Calibration in the test period:** The top risk decile had an average predicted probability of 53.0% and an actual repeat rate of 56.9%. The model was not badly miscalibrated, but its top scores were still only around a coin flip.
- **Spend cut-points:** All spend quintile boundaries were computed on training cohorts only and then applied to the test cohorts.
- **Uncertainty:** With 712 test customers the estimates are uncertain. The AUC 95% interval comes from 2,000 paired bootstrap resamples of the test set; precision intervals use the Wilson score method.

## Why the result is useful

1. **Start with the base rate.** At a 44.4% base rate, 56.9% precision sounds strong until it is expressed as a 1.28× lift. Roughly 43% of the "highest-risk" customers still did not return.
2. **Accuracy can hide a weak model.** Always predicting "no repeat" gets 55.6% accuracy; the model gets 56.9%. The gap is only 1.3 percentage points. Accuracy would have made this look almost uselessly similar to the baseline; lift and recall show the small amount of ranking value that does exist.
3. **Time order matters.** A random split would mix cohorts from the same period into training and testing and would not test generalization to later customers. The base rate shift here shows why future-facing validation is worth the extra care.
4. **Segment, do not over-promise.** First-day spend is a reasonable variable for forming broad groups. It is not enough to justify a high-cost, one-to-one intervention on its own.
5. **Next test:** A randomized trial by spend tier (for example, a follow-up message to higher-spend first-time buyers vs no message) would measure whether contacting the group changes behavior. This dataset can show a correlation and a benchmark; it cannot show that a campaign would pay for itself. Cost per contact, margin and the value of a repeat order are needed for that decision.

## How the benchmark was built

1. Reuse the cleaned data from the main analysis: positive purchase lines with a usable customer ID and valid invoice/date, excluding cancellations and exact duplicates.
2. For each eligible customer, compute features using **only lines on their first observed purchase day**: log total spend, log distinct products, log average unit price, UK and non-UK indicators, and sine/cosine of the first purchase month. Four customers with an unknown market remain in the data with both market indicators set to zero.
3. Target: 1 if the customer made a purchase on a different day within 90 days, otherwise 0. Same-day invoices never count as a return.
4. Train a standardised logistic regression (`C=1.0`, fixed defaults, no hyperparameter search) on first days through **28 February 2011**. Test on first days from **1 March to 31 August 2011**.
5. Report the base rate, majority-class accuracy, AUC, top-decile precision, recall and lift. The top decile is the highest 10% of predicted probabilities (`ceil(0.10 × n)` customers).

### What this does and does not tell us

- A first purchase here is the first one visible in the workbook, not necessarily the customer's first purchase ever. The 90-day warm-up reduces but cannot remove this limitation.
- The data covers one retailer in 2009–2011. The test window is only six months (712 customers), so the confidence intervals are wide.
- Features come from the first purchase day only; marketing contact, margin, product category, returns, loyalty status and customer demographics are not available. Richer data might predict better, but that is an untested possibility.
- The spend quintiles and top decile are descriptive comparisons, not causal effects. A model that ranks returners is not a model that creates returners.
- This is a deliberately simple baseline, not a pre-registered confirmatory study. The feature set and model were chosen for interpretability and time order, so the exact lift should be read as an exploratory benchmark.
- This is a benchmark, not a production model. The 22.8% of raw rows without a customer ID remain excluded, as in the main report.

## Reproduce it

From the repository root, with the UCI workbook downloaded separately:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis/return_prediction.py path/to/online_retail_II.xlsx
```

The script writes aggregate tables to `results/` and a chart to `figures/`; no customer-level rows are exported:

- [Prediction summary](results/return_prediction_summary.json)
- [Test risk deciles](results/return_risk_deciles.csv)
- [Spend quintiles](results/spend_quintiles.csv)
- [Benchmark figure](figures/return_prediction_benchmark.svg)
- [Analysis script](analysis/return_prediction.py) and [tests](tests/test_return_prediction.py)

**Source:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D). Licence: CC BY 4.0.
