# Online Retail II: Customer Repeat Purchase

**Faria Kamal · Data analytics portfolio**

How much repeat buying would a retailer miss by looking only at the first 30 days?

**39.1%** of eligible customers bought again within 90 days, compared with **16.8%** within 30 days. The analysis follows **3,537** identifiable buyers whose first recorded purchase fell between March 2010 and August 2011. Both rates use the same customers and require a purchase on a different day.

![Repeat buying continued after the first month](figures/repeat_by_window.svg)

[Read the full case study](REPORT.md) · [Download the PDF](Online_Retail_II_Case_Study.pdf) · [View the underlying results](results/)

## Reproduce the analysis

Download the original Excel workbook from [UCI Online Retail II](https://doi.org/10.24432/C5CG6D). The workbook is not stored in this repository.

**Colab:** Open the [analysis notebook](https://colab.research.google.com/github/Faria-Kamal/online-retail-customer-analysis/blob/main/notebooks/02_repeat_purchase.ipynb), upload the file as `online_retail_II.xlsx` and run the cells. The [original audit notebook](notebooks/01_data_quality_audit.ipynb) is kept separately.

**Local (Python 3.11+):** From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python analysis/repeat_purchase.py path/to/online_retail_II.xlsx
```

The script writes aggregate tables to `results/` and charts to `figures/`. No customer-level data is exported by the analysis script.

**Data:** Chen, D. (2012). *Online Retail II* [Dataset]. UCI Machine Learning Repository. [DOI: 10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) (CC BY 4.0).
