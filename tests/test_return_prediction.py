import unittest

import numpy as np
import pandas as pd

from analysis.return_prediction import (
    FEATURES,
    TRAIN_END,
    build_features,
    evaluate,
    quintile_table,
)


def sale(invoice, day, stock="10001", cid=101, qty=1, price=5.0):
    return {
        "Invoice": invoice,
        "StockCode": stock,
        "InvoiceDate": pd.Timestamp(day) + pd.Timedelta(hours=10),
        "Customer ID": cid,
        "Country": "United Kingdom",
        "Quantity": qty,
        "Price": price,
        "purchase_day": pd.Timestamp(day),
    }


def selected(rows):
    index = pd.Index([r["cid"] for r in rows], name="Customer ID")
    return pd.DataFrame(
        {
            "first_day": [pd.Timestamp(r["first_day"]) for r in rows],
            "market": [r.get("market", "UK") for r in rows],
            "days_to_return": [r["days_to_return"] for r in rows],
        },
        index=index,
    )


class ReturnPredictionTests(unittest.TestCase):
    def test_features_use_only_the_first_purchase_day(self):
        sales = pd.DataFrame(
            [
                sale("1", "2010-06-01", stock="A", qty=2, price=5),
                sale("2", "2010-06-01", stock="B", qty=1, price=10),
                # Later repeat purchase with huge values must not enter features.
                sale("3", "2010-06-20", stock="C", qty=1000, price=999),
            ]
        )
        people = selected([{"cid": 101, "first_day": "2010-06-01", "days_to_return": 19}])
        f = build_features(sales, people).set_index("Customer ID").loc[101]
        self.assertEqual(f["total_spend"], 20)
        self.assertEqual(f["total_qty"], 3)
        self.assertEqual(f["n_products"], 2)
        self.assertEqual(f["n_lines"], 2)
        self.assertEqual(f["repeat_90"], 1)
        self.assertEqual(f["repeat_after_30"], 0)

    def test_target_boundaries_and_30_day_subgroup(self):
        sales = pd.DataFrame(
            [sale(str(i), "2010-06-01", cid=100 + i) for i in range(6)]
        )
        people = selected(
            [
                {"cid": 100, "first_day": "2010-06-01", "days_to_return": 0},
                {"cid": 101, "first_day": "2010-06-01", "days_to_return": 30},
                {"cid": 102, "first_day": "2010-06-01", "days_to_return": 31},
                {"cid": 103, "first_day": "2010-06-01", "days_to_return": 90},
                {"cid": 104, "first_day": "2010-06-01", "days_to_return": 91},
                {"cid": 105, "first_day": "2010-06-01", "days_to_return": np.nan},
            ]
        )
        f = build_features(sales, people).set_index("Customer ID")
        self.assertEqual(f["repeat_90"].to_dict(), {100: 0, 101: 1, 102: 1, 103: 1, 104: 0, 105: 0})
        self.assertEqual(f["repeat_after_30"].to_dict(), {100: 0, 101: 0, 102: 1, 103: 1, 104: 0, 105: 0})
        subgroup = f.loc[~f["days_to_return"].between(1, 30)]
        self.assertEqual(subgroup.index.tolist(), [100, 102, 103, 104, 105])

    def test_features_exist_and_are_finite(self):
        sales = pd.DataFrame([sale("1", "2011-07-01", qty=2, price=7.5)])
        people = selected([{"cid": 101, "first_day": "2011-07-01", "days_to_return": np.nan}])
        f = build_features(sales, people)
        self.assertEqual(set(FEATURES) - set(f.columns), set())
        self.assertTrue(np.isfinite(f[FEATURES].to_numpy()).all())
        self.assertLessEqual(TRAIN_END, pd.Timestamp("2011-02-28"))

    def test_quintiles_are_cut_from_training_cohorts_only(self):
        frame = pd.DataFrame(
            {
                "first_day": pd.to_datetime(
                    ["2011-01-01"] * 5 + ["2011-07-01"]
                ),
                "total_spend": [1.0, 2.0, 3.0, 4.0, 5.0, 1000.0],
                "repeat_90": [1, 0, 1, 0, 0, 1],
            }
        )
        table, edges = quintile_table(frame)
        self.assertEqual(table["train_customers"].tolist(), [1, 1, 1, 1, 1])
        self.assertEqual(table["test_customers"].tolist(), [0, 0, 0, 0, 1])
        self.assertAlmostEqual(edges["p20"], 1.8)
        self.assertAlmostEqual(edges["p80"], 4.2)

    def test_metrics_compare_with_base_rate_and_show_lift(self):
        y = np.array([1] * 20 + [0] * 80)
        scores = np.array([0.9] * 10 + [0.6] * 10 + [0.1] * 80)
        result = evaluate(y, scores)
        self.assertEqual(result["base_rate_pct"], 20.0)
        self.assertEqual(result["top_decile"]["customers"], 10)
        self.assertEqual(result["top_decile"]["repeaters"], 10)
        self.assertEqual(result["top_decile"]["precision_pct"], 100.0)
        self.assertEqual(result["top_decile"]["recall_pct"], 50.0)
        self.assertEqual(result["top_decile"]["lift"], 5.0)
        self.assertEqual(result["accuracy_pct"], 100.0)
        self.assertEqual(result["majority_baseline_accuracy_pct"], 80.0)
        lo, hi = result["top_decile"]["precision_wilson_95ci_pct"]
        self.assertLess(lo, 100.0)
        self.assertLessEqual(hi, 100.0)
        self.assertGreaterEqual(result["auc_95ci"][0], 0.0)
        self.assertLessEqual(result["auc_95ci"][1], 1.0)


if __name__ == "__main__":
    unittest.main()
