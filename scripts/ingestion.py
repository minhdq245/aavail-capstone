"""
ingestion.py

Data ingestion for the AAVAIL revenue-prediction project.

The raw data lives as monthly JSON files (data/cs-train/*.json,
data/cs-production/*.json). Each file is a list of invoice-line
records. The files are NOT uniformly formatted — some use
'stream_id'/'times_viewed'/'price', others use
'StreamID'/'TimesViewed'/'total_price'. This module normalizes
that, builds a clean invoice-level DataFrame, then aggregates it
into a daily time series per country (the form needed for
forecasting revenue).
"""

import os
import re
import json
import glob
from datetime import datetime

import numpy as np
import pandas as pd

# Canonical column names we want no matter what the raw file used
COLUMN_ALIASES = {
    "streamid": "stream_id",
    "stream_id": "stream_id",
    "timesviewed": "times_viewed",
    "times_viewed": "times_viewed",
    "total_price": "price",
    "price": "price",
    "country": "country",
    "customer_id": "customer_id",
    "invoice": "invoice",
    "year": "year",
    "month": "month",
    "day": "day",
}

REQUIRED_COLUMNS = [
    "country", "customer_id", "invoice", "price",
    "stream_id", "times_viewed", "year", "month", "day",
]


def _normalize_record_keys(record: dict) -> dict:
    """Map whatever casing/spelling a record uses onto our canonical names."""
    normalized = {}
    for key, value in record.items():
        canon = COLUMN_ALIASES.get(key.lower())
        if canon is not None:
            normalized[canon] = value
    return normalized


def _load_one_file(filepath: str) -> pd.DataFrame:
    """Load a single monthly JSON file into a normalized DataFrame."""
    with open(filepath, "r") as f:
        raw = json.load(f)

    records = [_normalize_record_keys(r) for r in raw]
    df = pd.DataFrame(records)

    # Some files may still be missing a column entirely (e.g. no
    # times_viewed at all) -- add it as NaN so every DataFrame has
    # the same shape before we concatenate them.
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan

    return df[REQUIRED_COLUMNS]


def _clean_invoice_id(invoice) -> str:
    """Strip leading letters from invoice ids so they match consistently
    (per the data hint: some invoice ids have letters mixed in)."""
    return re.sub(r"[^0-9]", "", str(invoice))


def fetch_data(data_dir: str) -> pd.DataFrame:
    """
    Read every *.json file under data_dir and return one clean,
    invoice-level DataFrame.

    Parameters
    ----------
    data_dir : str
        Directory containing the monthly invoice JSON files
        (e.g. 'data/cs-train' or 'data/cs-production').

    Returns
    -------
    pd.DataFrame with columns:
        country, customer_id, invoice, price, stream_id,
        times_viewed, invoice_date, year, month, day
    """
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"No such data directory: {data_dir}")

    filepaths = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    if not filepaths:
        raise FileNotFoundError(f"No JSON files found in {data_dir}")

    frames = []
    for fp in filepaths:
        try:
            frames.append(_load_one_file(fp))
        except (json.JSONDecodeError, ValueError) as e:
            # Don't let one corrupt monthly file kill the whole ingest --
            # log-worthy in a real system; here we surface it clearly.
            raise ValueError(f"Could not parse {fp}: {e}") from e

    df = pd.concat(frames, ignore_index=True)

    # --- cleaning ---
    df["invoice"] = df["invoice"].apply(_clean_invoice_id)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["times_viewed"] = pd.to_numeric(df["times_viewed"], errors="coerce")

    # Drop rows with no usable price or country -- they can't
    # contribute to revenue-by-country aggregation.
    df = df.dropna(subset=["price", "country"])
    df = df[df["price"] >= 0]

    # Build a proper datetime column from year/month/day
    df["invoice_date"] = pd.to_datetime(
        dict(year=df["year"].astype(int),
             month=df["month"].astype(int),
             day=df["day"].astype(int)),
        errors="coerce",
    )
    df = df.dropna(subset=["invoice_date"])

    return df.reset_index(drop=True)


def convert_to_ts(df: pd.DataFrame, country: str = None) -> pd.DataFrame:
    """
    Aggregate invoice-level data into a daily time series of revenue
    and related engagement metrics, optionally filtered to one country.

    Parameters
    ----------
    df : pd.DataFrame
        Output of fetch_data().
    country : str, optional
        If given, restrict to that country. If None, aggregate across
        all countries combined.

    Returns
    -------
    pd.DataFrame indexed by date with columns:
        revenue, purchases, unique_invoices, unique_streams, total_views
    """
    working = df if country is None else df[df["country"] == country]

    if working.empty:
        raise ValueError(f"No data found for country={country!r}")

    daily = working.groupby(working["invoice_date"].dt.date).agg(
        revenue=("price", "sum"),
        purchases=("price", "count"),
        unique_invoices=("invoice", "nunique"),
        unique_streams=("stream_id", "nunique"),
        total_views=("times_viewed", "sum"),
    )

    daily.index = pd.to_datetime(daily.index)
    daily = daily.sort_index()

    # Fill in any missing calendar days with zero activity so the
    # series is continuous -- important for time-series modeling.
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_range, fill_value=0)
    daily.index.name = "date"

    return daily


def fetch_ts(data_dir: str, country: str = None) -> pd.DataFrame:
    """Convenience wrapper: fetch_data() + convert_to_ts() in one call."""
    return convert_to_ts(fetch_data(data_dir), country=country)


if __name__ == "__main__":
    # Quick manual sanity check when run directly
    here = os.path.dirname(os.path.abspath(__file__))
    train_dir = os.path.join(here, "..", "data", "cs-train")
    df = fetch_data(train_dir)
    print(f"Loaded {len(df):,} invoice-line records")
    print(f"Countries: {df['country'].nunique()}")
    print(f"Date range: {df['invoice_date'].min()} -> {df['invoice_date'].max()}")
    ts_all = convert_to_ts(df)
    print("\nAll-countries daily series (head):")
    print(ts_all.head())
