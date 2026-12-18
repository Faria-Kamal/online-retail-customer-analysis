# Online Retail II: Customer Repeat-Purchase Analysis

**Current stage: data-quality audit.** This project investigates repeat purchases in the UCI Online Retail II dataset. The notebook inspects the raw workbook; it does not yet report repeat-purchase or loyalty results.

## Run the audit

1. Download the Excel workbook from [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online%2Bretail%2Bii).
2. Open the [audit notebook](notebooks/01_data_quality_audit.ipynb) in Google Colab and upload the workbook as `online_retail_II.xlsx` to the session. The notebook reads it from `/content/online_retail_II.xlsx`.
3. Run the cells from top to bottom. Both sheets are loaded before the checks.

The original workbook is not stored in this repository. Audit findings should be checked before deciding how to handle returns, missing customer IDs or duplicate rows.
