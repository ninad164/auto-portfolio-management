# Indian Equity Portfolio Backtester

A Python backtesting project for building and testing a monthly rebalanced Indian equity portfolio based on momentum, quality, and liquidity rules.

This project is for research and historical simulation only.

- No live trading
- No broker integration
- No real orders

## What It Does

- Builds a portfolio from a Nifty 500-style universe
- Rebalances monthly
- Adds a fixed monthly contribution
- Applies liquidity and quality filters
- Ranks stocks using a composite score
- Compares results against Nifty 50 and Nifty 500 benchmarks
- Exports holdings, trades, performance tables, charts, and a Markdown report

## Strategy Summary

- Universe: stocks in `data/processed/universe.csv`
- Rebalance: first trading day of each month
- Contribution: added before each rebalance
- Signals: computed using information available through the previous trading day
- Execution model: rebalance-day open
- Portfolio: top 15 names, equal weight, with stock and sector caps
- Costs: configurable transaction cost, default `0.20%`

## Project Structure

```text
data/
  raw/
  processed/
src/
tests/
reports/
outputs/
README.md
requirements.txt
LICENSE
```

## Quick Start

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Regenerate the demo dataset:

```bash
python -m src.demo_data
```

Validate the input files:

```bash
python -m src.validate_data --start-date 2020-01-01 --end-date 2025-12-31 --no-download
```

Run the demo backtest:

```bash
python -m src.backtester --start-date 2020-01-01 --end-date 2025-12-31 --initial-capital 500000 --monthly-contribution 20000 --output-name demo_backtest --no-download-prices
```

## Input Files

The backtester uses three main CSV files in `data/processed/`:

- `universe.csv`
  Contains symbols, sectors, and membership dates
- `fundamentals_pti.csv`
  Contains point-in-time fundamentals such as ROE, debt/equity, growth, and cash flow
- `prices.csv`
  Contains daily OHLCV price history for stocks and benchmarks

## Main Commands

Generate demo data:

```bash
python -m src.demo_data
```

Validate local CSV data:

```bash
python -m src.validate_data --start-date 2020-01-01 --end-date 2025-12-31 --no-download
```

Download price history:

```bash
python -m src.download_prices --start-date 2014-01-01 --end-date 2025-12-31
```

Run a backtest:

```bash
python -m src.backtester --start-date 2020-01-01 --end-date 2025-12-31 --initial-capital 500000 --monthly-contribution 20000 --no-download-prices
```

## Outputs

Each run writes a folder under `outputs/` with files such as:

- `daily_equity_curve.csv`
- `monthly_holdings.csv`
- `monthly_performance.csv`
- `trades.csv`
- `summary.csv`
- `report.md`
- performance plots

A demo run is also available in `reports/demo_backtest/`.

## Bias And Limitations

- A static universe can create survivorship bias
- Fundamentals must be point-in-time to avoid look-ahead bias
- Free price data can contain mapping or corporate action issues
- The included demo dataset is synthetic and only meant to verify the pipeline

## Tests

Run the tests with:

```bash
python -m pytest
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
