# Online Retail II: Customer Repeat Purchase

**Faria Kamal · Data analytics portfolio**

How much repeat buying would a retailer miss by looking only at the first 30 days?

**39.1%** of eligible customers bought again within 90 days, compared with **16.8%** within 30 days. The analysis follows **3,537** identifiable buyers whose first recorded purchase fell between March 2010 and August 2011. Both rates use the same customers and require a purchase on a different day.

![Repeat buying continued after the first month](figures/repeat_by_window.svg)

[Read the full case study](REPORT.md) · [Download the PDF](Online_Retail_II_Case_Study.pdf) · [View the underlying results](results/)

## Follow-up: can a first purchase predict who comes back?

A time-ordered benchmark tested whether first-day basket information can rank customers by their chance of repeating within 90 days. It adds a modest amount of signal, not a reliable individual prediction: on the later test cohorts, ROC AUC was **0.625**, accuracy was **56.9%** versus **55.6%** for always predicting "no repeat", and the top 10% of scores contained **56.9%** repeaters versus a **44.4%** base rate (lift **1.28x**). The clearest pattern is a spend gradient: test-period repeat rates rose from **33.8%** in the lowest first-day spend quintile to **52.9%** in the highest.

[Read the prediction note](RETURN_PREDICTION.md) - [Summary JSON](results/return_prediction_summary.json) - [Spend quintiles](results/spend_quintiles.csv) - [Test risk deciles](results/return_risk_deciles.csv)

## Follow-up: what happens at the return moment?

Cancellation invoices and negative quantities, excluded from the main report, support a second question: is a first-time buyer's return a moment to act on? Among the 3,537 eligible buyers, **780 (22.1%)** had a return/cancellation record 1–90 days after their first purchase, and **490 (13.9%)** returned before buying again (median **8 days**). **43.5%** of those 490 still repeated within 90 days, versus **38.4%** of other buyers (+5.1 pp, descriptive association). A pilot randomising at that moment would need about **3,118 returners** to detect a 5 pp lift, against a historical pool of 490.

[Read the return-moment note](RETURN_MOMENT_PILOT.md) - [Summary JSON](results/return_moment_summary.json) - [Pilot power](results/return_moment_pilot_power.csv) - [Illustrative economics](results/return_moment_illustrative_economics.csv)

## Reproduce the analysis

Download the original Excel workbook from [UCI Online Retail II](https://doi.org/10.24432/C5CG6D). The workbook is not stored in this repository.

**Colab:** Open the [analysis notebook](https://colab.research.google.com/github/Faria-Kamal/online-retail-customer-analysis/blob/main/notebooks/02_repeat_purchase.ipynb), upload the file as `online_retail_II.xlsx` and run the cells. The [original audit notebook](notebooks/01_data_quality_audit.ipynb) is kept separately.

**Local (Python 3.11+):** From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis/repeat_purchase.py path/to/online_retail_II.xlsx
python analysis/return_prediction.py path/to/online_retail_II.xlsx
python analysis/return_moment.py path/to/online_retail_II.xlsx
```

The scripts write aggregate tables to `results/` and charts to `figures/`. No customer-level data is exported by the analysis scripts.

**Data:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) (CC BY 4.0).
