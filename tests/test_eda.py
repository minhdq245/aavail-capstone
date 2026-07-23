"""
Unit tests for scripts/eda.py.

The tests use a tiny synthetic invoice dataset and write artifacts to a temp
directory, keeping EDA validation isolated from production data and reports.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.eda import build_summary_tables, create_eda_plots, run_eda
from scripts.ingestion import fetch_data


class TestEda(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = Path(tempfile.mkdtemp(prefix="eda_test_"))
        cls.data_dir = cls.tmp_dir / "data"
        cls.output_dir = cls.tmp_dir / "reports"
        cls.data_dir.mkdir()

        rows = [
            {
                "country": "United Kingdom",
                "customer_id": 1,
                "invoice": "A100",
                "price": 10.0,
                "stream_id": "s1",
                "times_viewed": 4,
                "year": "2019",
                "month": "01",
                "day": "01",
            },
            {
                "country": "United Kingdom",
                "customer_id": 2,
                "invoice": "A101",
                "price": 20.0,
                "stream_id": "s2",
                "times_viewed": 5,
                "year": "2019",
                "month": "01",
                "day": "02",
            },
            {
                "country": "France",
                "customer_id": 3,
                "invoice": "A102",
                "price": 30.0,
                "stream_id": "s3",
                "times_viewed": 6,
                "year": "2019",
                "month": "01",
                "day": "03",
            },
            {
                "country": "Germany",
                "customer_id": 4,
                "invoice": "A103",
                "price": 15.0,
                "stream_id": "s4",
                "times_viewed": 7,
                "year": "2019",
                "month": "01",
                "day": "04",
            },
        ]
        with open(cls.data_dir / "invoices-2019-01.json", "w") as f:
            json.dump(rows, f)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp_dir, ignore_errors=True)

    def test_build_summary_tables_writes_expected_csvs(self):
        df = fetch_data(str(self.data_dir))
        artifacts = build_summary_tables(df, str(self.output_dir))

        self.assertIn("country_summary", artifacts)
        self.assertIn("monthly_summary", artifacts)
        for path in artifacts.values():
            self.assertTrue(Path(path).exists())

        country_summary = pd.read_csv(artifacts["country_summary"])
        self.assertEqual(country_summary.iloc[0]["country"], "France")

    def test_create_eda_plots_writes_pngs(self):
        df = fetch_data(str(self.data_dir))
        artifacts = create_eda_plots(df, str(self.output_dir), top_n=3)

        self.assertGreaterEqual(len(artifacts), 4)
        for path in artifacts.values():
            artifact = Path(path)
            self.assertTrue(artifact.exists())
            self.assertEqual(artifact.suffix, ".png")
            self.assertGreater(artifact.stat().st_size, 0)

    def test_run_eda_returns_csv_and_png_artifacts(self):
        artifacts = run_eda(str(self.data_dir), str(self.output_dir), top_n=3)
        suffixes = {Path(path).suffix for path in artifacts.values()}

        self.assertIn(".csv", suffixes)
        self.assertIn(".png", suffixes)


if __name__ == "__main__":
    unittest.main()
