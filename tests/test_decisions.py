import os
import tempfile
import unittest
from unittest.mock import patch
import pandas as pd
from prepare import samples, main
from app.scoring import score_from_tables, load_dashboard_frames
from app.formula import load_formula
from app.incremental import merge_incremental
from app.timeutil import today_ts_amsterdam


class Decisions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = samples()
        cls.results = score_from_tables(cls.raw)
        cls.d = cls.results["scored"].set_index("sku")
        cls.cfg = load_formula()

    def test_examples(self):
        for sku, label in {
            "ARC105": "AggressivePriceDown",
            "ARC006": "FixSizeCurve",
            "ARC104": "CancelOrDelayInbound",
            "ARC003": "PriceChangePending",
            "ARC002": "AdjustPrice",
            "ARC001": "ProtectDemand",
            "ARC039": "BoostAds",
        }.items():
            self.assertEqual(self.d.at[sku, "primary_action"], label)
        self.assertIn("CancelOrDelayInbound", self.d.at["ARC105", "action_flags"])
        self.assertAlmostEqual(self.d.at["ARC105", "pricing_score"], -0.6896, places=4)

    def test_score_reconciles(self):
        weights = self.cfg.normalized_weights()
        total = sum(self.d[k + "_signal"].fillna(0) * v for k, v in weights.items())
        self.assertLess((total - self.d.pricing_score).abs().max(), 0.00011)
        self.assertEqual(self.results["action_summary"]["count"].sum(), 120)

    def test_missing_data(self):
        self.assertEqual(self.d.at["ARC095", "ST_signal"], 0)
        self.assertTrue(pd.isna(self.d.at["ARC095", "sell_through"]))
        self.assertEqual(self.d.at["ARC039", "competitor_signal"], 0)
        self.assertEqual(self.d.at["ARC017", "CTR_signal"], 0)

    def test_log_cannot_change_score(self):
        no_log = dict(self.raw, price_changes=self.raw["price_changes"].iloc[:0])
        base = score_from_tables(no_log)["scored"].set_index("sku")
        pd.testing.assert_series_equal(base.pricing_score, self.d.pricing_score)
        self.assertNotEqual(base.at["ARC003", "primary_action"], "PriceChangePending")

    def test_before_after(self):
        r = self.d.loc["ARC002"]
        self.assertEqual((r.qty_per_day_before, r.qty_per_day_after), (4, 1))
        self.assertEqual(
            (r.margin_per_day_before, r.margin_per_day_after), (133.24, 41.57)
        )
        self.assertEqual(r.price_chg_outcome, "demand_killed")

    def test_price_ladder(self):
        up = self.results["price_up"]
        self.assertTrue(len(up) > 0)
        self.assertTrue((up.target_sale_price <= up.rrp).all())
        self.assertTrue((up.target_sale_price > up.sale_price).all())

    def test_windows(self):
        for w in (14, 28):
            s = score_from_tables(self.raw, self.cfg.with_sales_window(w))["scored"]
            self.assertTrue(s.pricing_score.between(-1, 1).all())
            self.assertEqual(len(s), 120)

    def test_refresh_replaces_overlap(self):
        d = today_ts_amsterdam()
        cached = pd.DataFrame({"date": [d - pd.Timedelta(days=5), d], "units": [1, 2]})
        fresh = pd.DataFrame({"date": [d], "units": [8]})
        out = merge_incremental(
            cached, fresh, (d - pd.Timedelta(days=3)).date(), d.date()
        )
        self.assertEqual(out.units.tolist(), [8])

    def test_parquet_round_trip(self):
        with (
            tempfile.TemporaryDirectory() as path,
            patch.dict(os.environ, PRODUCT_REVIEW_DEMO_DIR=path),
        ):
            main()
            loaded = load_dashboard_frames()["scored"].set_index("sku")
            self.assertEqual(
                loaded.primary_action.to_dict(), self.d.primary_action.to_dict()
            )
