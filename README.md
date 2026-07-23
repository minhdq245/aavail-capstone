# AAVAIL Revenue Prediction - AI Enterprise Workflow Capstone

Predicts AAVAIL's 30-day revenue, both per-country and all countries
combined, from raw invoice-level transaction logs. The project is organized
around the capstone peer-review criteria: ingestion, EDA visualizations,
model comparison against a baseline, Flask API, isolated tests, logging,
monitoring, and Docker packaging.

## Project Layout

```text
aavail-capstone/
|-- data/
|   |-- cs-train/          # raw training invoice JSON files
|   |-- cs-production/     # raw new data simulating production traffic
|   `-- models/            # trained model artifacts
|-- reports/
|   `-- eda/               # generated CSV summaries and visualization PNGs
|-- scripts/
|   |-- ingestion.py       # [DONE] raw JSON -> clean invoice df -> daily time series
|   |-- eda.py             # [DONE] reproducible EDA summaries + visualizations
|   |-- features.py        # [TODO] time-series feature engineering
|   |-- model.py           # [TODO] train/load/predict and model comparison
|   |-- logger.py          # [TODO] structured train + predict logging
|   `-- monitor.py         # [TODO] post-production performance monitoring
|-- notebooks/
|   `-- eda.ipynb          # [TODO] optional narrative notebook
|-- tests/
|   |-- test_ingestion.py  # [DONE] isolated ingestion tests
|   |-- test_eda.py        # [DONE] isolated EDA artifact tests
|   |-- test_model.py      # [TODO]
|   |-- test_api.py        # [TODO]
|   `-- test_logger.py     # [TODO]
|-- app.py                 # [TODO] Flask API: /train, /predict, /logs
|-- run_tests.py           # [DONE] single entrypoint to run current test suite
|-- Dockerfile             # [TODO]
`-- requirements.txt
```

## Completed

### Data ingestion

`scripts/ingestion.py` reads every monthly JSON file, normalizes inconsistent
column names across raw files, cleans invoice ids and invalid rows, and
aggregates invoice lines into a continuous daily revenue time series.

The ingestion functions support both required prediction scopes:

- all countries combined
- one specific country

Verified against the real public AAVAIL training data:

- 815,008 invoice-line records
- 43 countries
- date range from 2017-11-28 to 2019-07-31

Run:

```bash
python scripts/ingestion.py
```

### EDA

`scripts/eda.py` creates reproducible EDA artifacts:

- `reports/eda/country_summary.csv`
- `reports/eda/monthly_summary.csv`
- `reports/eda/daily_revenue_all.png`
- `reports/eda/rolling_revenue_all.png`
- `reports/eda/top_countries_by_revenue.png`
- `reports/eda/weekday_revenue_distribution.png`
- `reports/eda/top_country_revenue_trends.png`

Run:

```bash
python scripts/eda.py
```

## Tests

The current tests are isolated from production data. They build tiny temporary
datasets and temporary report folders, then clean them up after the run.

Run with the single-script entrypoint:

```bash
python run_tests.py
```

If pytest is installed, this also works:

```bash
python -m pytest
```

## Remaining Work

- Feature engineering
- Multiple model comparison against a baseline
- Model unit tests
- Flask API for train/predict/log inspection
- API and logging unit tests
- Single `run_tests.py` entrypoint
- Performance monitoring mechanism
- Docker image
