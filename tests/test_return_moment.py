import math
import unittest

import pandas as pd

from analysis.return_moment import (
    add_purchase_after_return,
    break_even_lift_pct,
    customer_return_frame,
    flag_return_lines,
    group_stats,
    minimum_detectable_lift,
    planning_tables,
    sample_size_per_arm,
)


def raw_row(invoice, day, stock, cid, qty=-1, price=5.0):
    return {
        "Invoice": invoice,
        "StockCode": stock,
        "Description": "test",
        "Quantity": qty,
        "InvoiceDate": pd.Timestamp(day) + pd.Timedelta(hours=10),
        "Price": price,
        "Customer ID": cid,
        "Country": "United Kingdom",
    }


def people():
    rows = [
        # cid, first_day, second_day, days_to_return
        (1, "2010-06-01", "2010-06-20", 19),   # return before second, repeats
        (2, "2010-06-01", None, None),          # return before no second purchase
        (3, "2010-06-01", "2010-06-05", 4),    # return after second purchase
        (4, "2010-06-01", "2010-06-15", 14),   # return on day 0 only
        (5, "2010-06-01", "2010-06-15", 14),   # adjustment-only line
        (6, "2010-06-01", "2010-09-15", 106),  # return on day 91 only
        (7, "2010-06-01", "2010-06-20", 19),   # duplicate return rows
        (8, "2010-06-01", "2010-06-20", 19),   # negative qty on non-C invoice
    ]
    index = pd.Index([r[0] for r in rows], name="Customer ID")
    return pd.DataFrame(
        {
            "first_day": [pd.Timestamp(r[1]) for r in rows],
            "second_day": [pd.Timestamp(r[2]) if r[2] else pd.NaT for r in rows],
            "days_to_return": [r[3] for r in rows],
        },
        index=index,
    )


class ReturnMomentTests(unittest.TestCase):
    def setUp(self):
        rows = [
            raw_row("C1", "2010-06-05", "85123A", 1),
            raw_row("C2", "2010-06-10", "85123A", 2),
            raw_row("C3", "2010-06-10", "85123A", 3),
            raw_row("C4", "2010-06-01", "85123A", 4),
            raw_row("C5", "2010-06-05", "M", 5),
            raw_row("C6", "2010-09-01", "85123A", 6),
            raw_row("C7", "2010-06-08", "85123A", 7),
            raw_row("C7", "2010-06-08", "85123A", 7),
            raw_row("500", "2010-06-03", "85123A", 8, qty=-2),
            raw_row("501", "2010-06-03", "85123A", 9, qty=3),
            raw_row("C10", "2010-06-04", "C2", 4),
            raw_row("C11", "2010-06-04", "85123A", None),
        ]
        self.flags = flag_return_lines(pd.DataFrame(rows))
        self.people = people()

    def test_flagging_keeps_every_row_and_marks_non_product_codes(self):
        self.assertEqual(len(self.flags), 12)
        self.assertEqual(int(self.flags["is_return_line"].sum()), 11)
        self.assertTrue(self.flags.loc[self.flags["Invoice"].eq("500"), "is_return_line"].iloc[0])
        self.assertFalse(self.flags.loc[self.flags["Invoice"].eq("501"), "is_return_line"].iloc[0])
        self.assertTrue(self.flags.loc[self.flags["StockCode"].eq("M"), "is_non_product_code"].iloc[0])
        self.assertTrue(self.flags.loc[self.flags["StockCode"].eq("C2"), "is_non_product_code"].iloc[0])
        self.assertFalse(self.flags.loc[self.flags["StockCode"].eq("85123A"), "is_non_product_code"].iloc[0])
        self.assertTrue(self.flags.loc[self.flags["Invoice"] == "C1", "is_cancel_invoice"].iloc[0])

    def test_primary_definition_uses_days_1_to_90_and_product_codes(self):
        frame, ret, audit = customer_return_frame(self.flags, self.people)
        self.assertEqual(audit["eligible_return_lines_in_window"], 5)
        self.assertEqual(int(frame["has_return_90"].sum()), 5)
        self.assertFalse(frame.loc[4, "has_return_90"])  # day 0 excluded
        self.assertFalse(frame.loc[5, "has_return_90"])  # adjustment excluded
        self.assertFalse(frame.loc[6, "has_return_90"])  # day 91 excluded
        self.assertEqual(frame.loc[7, "return_lines_90d"], 1)  # duplicates removed
        self.assertTrue(frame.loc[8, "has_return_90"])  # negative-quantity line
        self.assertEqual(int(frame.loc[7, "repeat_90"]), 1)
        self.assertEqual(int(frame.loc[2, "repeat_90"]), 0)

    def test_return_before_second_purchase_requires_strictly_earlier_day(self):
        frame, _, _ = customer_return_frame(self.flags, self.people)
        before = frame["return_before_second"]
        self.assertTrue(before.loc[1])
        self.assertTrue(before.loc[2])   # no second purchase observed
        self.assertFalse(before.loc[3])  # return came after the second purchase
        self.assertFalse(before.loc[4])
        self.assertEqual(
            group_stats(frame, before),
            {"customers": 4, "repeaters_within_90d": 3, "repeat_rate_90d_pct": 75.0},
        )

    def test_sensitivity_variants_include_day_0_and_adjustment_lines(self):
        f0, _, _ = customer_return_frame(self.flags, self.people, min_day=0)
        self.assertTrue(f0.loc[4, "has_return_90"])
        self.assertTrue(f0.loc[4, "return_before_second"])
        fall, _, _ = customer_return_frame(self.flags, self.people, product_only=False)
        self.assertTrue(fall.loc[5, "has_return_90"])
        self.assertTrue(fall.loc[5, "return_before_second"])
        # Carriage code C2 is never a product return even with product_only=False.
        self.assertEqual(int(fall.loc[4, "return_lines_90d"]), 1)

    def test_purchase_after_return_requires_a_later_day_within_window(self):
        frame, _, _ = customer_return_frame(self.flags, self.people)
        frame.loc[3, "return_before_second"] = True  # force group for the timing test
        sales = pd.DataFrame(
            [
                {"Customer ID": 1, "purchase_day": pd.Timestamp("2010-06-01")},
                {"Customer ID": 1, "purchase_day": pd.Timestamp("2010-06-12")},
                {"Customer ID": 2, "purchase_day": pd.Timestamp("2010-06-01")},
                {"Customer ID": 3, "purchase_day": pd.Timestamp("2010-06-01")},
                {"Customer ID": 3, "purchase_day": pd.Timestamp("2010-06-10")},  # same day as return
                {"Customer ID": 8, "purchase_day": pd.Timestamp("2010-06-20")},
            ]
        )
        out = add_purchase_after_return(frame, sales)
        self.assertTrue(out.loc[1, "purchase_after_return"])
        self.assertFalse(out.loc[2, "purchase_after_return"])
        self.assertFalse(out.loc[3, "purchase_after_return"])
        self.assertTrue(out.loc[8, "purchase_after_return"])

    def test_power_math_matches_reference_values(self):
        self.assertEqual(sample_size_per_arm(0.419, 5.0), 1549)
        self.assertEqual(sample_size_per_arm(0.419, 8.0), 608)
        self.assertLess(
            sample_size_per_arm(0.419, 10.0), sample_size_per_arm(0.419, 8.0)
        )
        self.assertAlmostEqual(minimum_detectable_lift(0.419, 286), 11.68, places=2)
        self.assertLess(minimum_detectable_lift(0.419, 600), minimum_detectable_lift(0.419, 286))
        self.assertAlmostEqual(
            break_even_lift_pct(5.0, 274.56 * 0.30), 5.0 / (274.56 * 0.30) * 100
        )
        self.assertAlmostEqual(break_even_lift_pct(5.0, 82.368), 6.070, places=3)
        self.assertEqual(break_even_lift_pct(0.0, 100.0), 0.0)
        with self.assertRaises(ValueError):
            sample_size_per_arm(0.419, 60.0)

    def test_planning_tables_use_return_moment_pool_as_baseline(self):
        frame = pd.DataFrame(
            {
                "repeat_90": [1] * 80 + [0] * 120 + [1] * 300 + [0] * 500,
                "return_before_second": [True] * 200 + [False] * 800,
            }
        )
        tables = planning_tables(frame, frame["return_before_second"], 300.0)
        self.assertEqual(tables["baseline_repeat_rate_pct"], 40.0)
        self.assertEqual(tables["historical_return_before_second_pool"], 200)
        self.assertEqual(tables["share_of_eligible_customers_pct"], 20.0)
        self.assertEqual(tables["balanced_per_arm_in_historical_pool"], 100)
        total_5 = 2 * sample_size_per_arm(0.4, 5.0)
        self.assertEqual(tables["total_returners_needed_for_5pp_lift"], total_5)
        self.assertEqual(
            tables["first_time_buyers_to_screen_for_5pp_at_observed_rate"],
            int(math.ceil(total_5 / 0.2)),
        )
        first = tables["power_by_lift"][0]
        self.assertEqual(first["lift_pp"], 5.0)
        self.assertEqual(first["total_returners_needed"], total_5)
        self.assertFalse(first["fits_historical_pool"])
        self.assertEqual(
            tables["minimum_detectable_lift_pp_with_historical_pool"],
            round(minimum_detectable_lift(0.4, 100), 1),
        )
        econ = tables["illustrative_economics"][0]
        self.assertEqual(econ["net_cost_per_treated_return"], 2.0)
        self.assertAlmostEqual(
            econ["break_even_lift_pct_margin_20"],
            round(2.0 / (300.0 * 0.20) * 100, 1),
        )


if __name__ == "__main__":
    unittest.main()
