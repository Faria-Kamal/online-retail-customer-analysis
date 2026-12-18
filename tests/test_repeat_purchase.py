import unittest

import pandas as pd

from analysis.repeat_purchase import clean, customer_history, eligible, summarize


def line(invoice, date, cid=101, qty=1, price=5, market="United Kingdom"):
    return [invoice, "12345", date, cid, market, qty, price]


def frame(rows):
    return pd.DataFrame(rows, columns=["Invoice", "StockCode", "InvoiceDate", "Customer ID", "Country", "Quantity", "Price"])


class RepeatPurchaseTests(unittest.TestCase):
    def test_cancelled_line_and_missing_id_cannot_become_purchases(self):
        data = frame([line("1", "2010-06-01"), line("C2", "2010-06-02"),
                      line("3", "2010-06-03", cid=None), line("4", "2010-06-04", qty=-1),
                      line("5", "2010-06-05", price=0), line("", "2010-06-06")])
        sales, a = clean(data)
        self.assertEqual(a["raw_cancelled_invoice_rows"], 1)
        self.assertEqual(a["raw_missing_customer_id"], 1)
        self.assertEqual(sales["Invoice"].to_list(), ["1"])

    def test_repeat_requires_different_purchase_day(self):
        first = line("1", "2010-06-01 10:00")
        data = frame([first, first, line("2", "2010-06-01 12:00"), line("3", "2010-07-01 09:00")])
        sales, a = clean(data)
        hist = customer_history(sales)
        self.assertEqual(a["raw_exact_duplicates"], 1)
        self.assertEqual(int(hist.iloc[0]["days_to_return"]), 30)
        self.assertEqual(summarize(hist)["repeat_30"], 1)
        self.assertEqual(summarize(hist)["repeat_90"], 1)

    def test_warmup_and_full_followup(self):
        data = frame([line("0", "2009-12-01", cid=100), line("1", "2010-03-01"),
                      line("2", "2010-05-30"), line("3", "2011-08-31", cid=102),
                      line("4", "2011-12-01", cid=102), line("5", "2011-09-01", cid=103)])
        sales, _ = clean(data)
        hist = customer_history(sales)
        selection, dates = eligible(hist, pd.Timestamp("2009-12-01"), pd.Timestamp("2011-12-09"))
        self.assertEqual([d.strftime("%Y-%m-%d") for d in dates], ["2010-03-01", "2011-08-31"])
        self.assertEqual(selection.index.tolist(), [101, 102])
        self.assertEqual(summarize(selection)["repeat_90"], 1)
        self.assertEqual(summarize(selection)["repeat_60"], 0)


if __name__ == "__main__":
    unittest.main()
