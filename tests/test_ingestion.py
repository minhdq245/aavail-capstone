"""
Unit tests for scripts/ingestion.py.

These tests build a tiny synthetic dataset in a temp directory rather
than touching the real data/cs-train folder -- that keeps the test
suite fast and independent of the production data changing.
"""

import json
import tempfile
import shutil
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.ingestion import fetch_data, convert_to_ts, fetch_ts


class TestIngestion(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Isolated temp directory -- never touches data/cs-train or
        # data/cs-production, so this test can't corrupt production data.
        cls.tmp_dir = tempfile.mkdtemp(prefix="ingestion_test_")

        # File 1: 'standard' schema
        month1 = [
            {"country": "United Kingdom", "customer_id": 101.0, "invoice": "A1001",
             "price": 10.5, "stream_id": "s1", "times_viewed": 3,
             "year": "2019", "month": "01", "day": "01"},
            {"country": "France", "customer_id": 102.0, "invoice": "A1002",
             "price": 20.0, "stream_id": "s2", "times_viewed": 5,
             "year": "2019", "month": "01", "day": "01"},
        ]
        # File 2: alternate schema (StreamID/TimesViewed/total_price),
        # mirroring the real inconsistency in the raw data
        month2 = [
            {"country": "United Kingdom", "customer_id": 103.0, "invoice": "B2001x",
             "total_price": 15.0, "StreamID": "s3", "TimesViewed": 2,
             "year": "2019", "month": "02", "day": "01"},
            {"country": "United Kingdom", "customer_id": None, "invoice": "B2002",
             "total_price": -5.0, "StreamID": "s4", "TimesViewed": 1,
             "year": "2019", "month": "02", "day": "02"},  # negative price -> should be dropped
        ]

        with open(Path(cls.tmp_dir) / "invoices-2019-01.json", "w") as f:
            json.dump(month1, f)
        with open(Path(cls.tmp_dir) / "invoices-2019-02.json", "w") as f:
            json.dump(month2, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_fetch_data_missing_dir_raises(self):
        with self.assertRaises(FileNotFoundError):
            fetch_data("/no/such/directory")

    def test_fetch_data_returns_expected_columns(self):
        df = fetch_data(self.tmp_dir)
        expected = {"country", "customer_id", "invoice", "price",
                    "stream_id", "times_viewed", "invoice_date"}
        self.assertTrue(expected.issubset(set(df.columns)))

    def test_fetch_data_normalizes_alternate_schema(self):
        # month2 used 'StreamID'/'TimesViewed'/'total_price' -- confirm
        # they were correctly mapped to the canonical column names.
        df = fetch_data(self.tmp_dir)
        row = df[df["invoice"] == "2001"]  # 'B2001x' -> digits only -> '2001'
        self.assertEqual(len(row), 1)
        self.assertEqual(row.iloc[0]["price"], 15.0)
        self.assertEqual(row.iloc[0]["stream_id"], "s3")

    def test_fetch_data_drops_negative_price(self):
        df = fetch_data(self.tmp_dir)
        self.assertTrue((df["price"] >= 0).all())
        self.assertNotIn("2002", df["invoice"].values)

    def test_fetch_data_cleans_invoice_letters(self):
        df = fetch_data(self.tmp_dir)
        # invoice ids should contain digits only after cleaning
        self.assertTrue(df["invoice"].str.match(r"^\d+$").all())

    def test_convert_to_ts_all_countries(self):
        df = fetch_data(self.tmp_dir)
        ts = convert_to_ts(df)
        self.assertIn("revenue", ts.columns)
        # 2019-01-01 revenue = 10.5 + 20.0 = 30.5
        self.assertAlmostEqual(ts.loc["2019-01-01", "revenue"], 30.5)

    def test_convert_to_ts_single_country(self):
        df = fetch_data(self.tmp_dir)
        ts_uk = convert_to_ts(df, country="United Kingdom")
        self.assertAlmostEqual(ts_uk.loc["2019-01-01", "revenue"], 10.5)
        # France shouldn't appear in the UK-filtered dates that have no UK activity
        self.assertNotIn("France", ts_uk.columns)

    def test_convert_to_ts_unknown_country_raises(self):
        df = fetch_data(self.tmp_dir)
        with self.assertRaises(ValueError):
            convert_to_ts(df, country="Atlantis")

    def test_convert_to_ts_fills_missing_days(self):
        df = fetch_data(self.tmp_dir)
        ts = convert_to_ts(df)
        # date range spans 2019-01-01 to 2019-02-02 -- every day in
        # between should be present, even ones with zero activity
        self.assertEqual(len(ts), (ts.index.max() - ts.index.min()).days + 1)

    def test_fetch_ts_convenience_wrapper(self):
        ts = fetch_ts(self.tmp_dir, country="France")
        self.assertAlmostEqual(ts.loc["2019-01-01", "revenue"], 20.0)


if __name__ == "__main__":
    unittest.main()
