from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


class ValidationError(ValueError):
    """Raised when an input dataset fails schema or coverage checks."""


UNIVERSE_REQUIRED_COLUMNS = ["symbol", "sector", "start_date", "end_date"]
FUNDAMENTAL_REQUIRED_COLUMNS = [
    "effective_date",
    "symbol",
    "market_cap",
    "roe",
    "debt_to_equity",
    "revenue_growth_yoy",
    "eps_growth_yoy",
    "operating_cash_flow",
]
PRICE_REQUIRED_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]


def _missing_columns(frame: pd.DataFrame, required_columns: Iterable[str]) -> List[str]:
    return [column for column in required_columns if column not in frame.columns]


def validate_universe_frame(universe: pd.DataFrame) -> None:
    missing = _missing_columns(universe, UNIVERSE_REQUIRED_COLUMNS)
    if missing:
        raise ValidationError(f"Universe data is missing required columns: {missing}")
    if universe.empty:
        raise ValidationError("Universe data is empty. Add at least one equity symbol.")
    if universe["symbol"].isna().any() or (universe["symbol"].astype(str).str.strip() == "").any():
        raise ValidationError("Universe contains blank symbols.")
    if universe[["symbol", "start_date", "end_date"]].duplicated().any():
        raise ValidationError("Universe contains duplicate symbol/start_date/end_date rows.")
    if (pd.to_datetime(universe["start_date"]) > pd.to_datetime(universe["end_date"])).any():
        raise ValidationError("Universe contains rows where start_date is after end_date.")


def validate_fundamentals_frame(fundamentals: pd.DataFrame) -> None:
    missing = _missing_columns(fundamentals, FUNDAMENTAL_REQUIRED_COLUMNS)
    if missing:
        raise ValidationError(f"Fundamentals data is missing required columns: {missing}")
    if fundamentals.empty:
        raise ValidationError("Fundamentals data is empty. Point-in-time fundamentals are required for the quality filter.")
    if fundamentals[["effective_date", "symbol"]].duplicated().any():
        raise ValidationError("Fundamentals contain duplicate effective_date/symbol rows.")
    for column in FUNDAMENTAL_REQUIRED_COLUMNS[2:]:
        if pd.to_numeric(fundamentals[column], errors="coerce").isna().any():
            raise ValidationError(f"Fundamentals column '{column}' contains missing or non-numeric values.")


def validate_prices_frame(prices: pd.DataFrame) -> None:
    missing = _missing_columns(prices, PRICE_REQUIRED_COLUMNS)
    if missing:
        raise ValidationError(f"Price data is missing required columns: {missing}")
    if prices.empty:
        raise ValidationError("Price data is empty.")
    if prices[["date", "symbol"]].duplicated().any():
        raise ValidationError("Price data contains duplicate date/symbol rows.")
    numeric_columns = ["open", "high", "low", "close", "adj_close", "volume"]
    for column in numeric_columns:
        if pd.to_numeric(prices[column], errors="coerce").isna().any():
            raise ValidationError(f"Price column '{column}' contains missing or non-numeric values.")
    if (pd.to_numeric(prices["volume"], errors="coerce") < 0).any():
        raise ValidationError("Price data contains negative volume.")


def validate_backtest_inputs(
    universe: pd.DataFrame,
    fundamentals: pd.DataFrame,
    prices: pd.DataFrame,
    start_date: str,
    end_date: str,
    benchmark_symbols: Dict[str, str],
) -> List[str]:
    validate_universe_frame(universe)
    validate_fundamentals_frame(fundamentals)
    validate_prices_frame(prices)

    warnings: List[str] = []
    backtest_start = pd.Timestamp(start_date)
    backtest_end = pd.Timestamp(end_date)
    warmup_start = backtest_start - pd.Timedelta(days=400)

    price_dates = pd.to_datetime(prices["date"])
    if price_dates.min() > warmup_start:
        warnings.append(
            f"Price history starts at {price_dates.min().date()}, which may be too late to compute a full 12-month momentum signal by {backtest_start.date()}."
        )
    if price_dates.max() < backtest_end:
        raise ValidationError(
            f"Price history ends at {price_dates.max().date()}, before requested end date {backtest_end.date()}."
        )

    universe_window = universe[(pd.to_datetime(universe["start_date"]) <= backtest_end) & (pd.to_datetime(universe["end_date"]) >= backtest_start)]
    if universe_window.empty:
        raise ValidationError("Universe has no symbols active in the requested backtest window.")

    price_symbols = set(prices["symbol"].astype(str).unique())
    missing_benchmarks = [symbol for symbol in benchmark_symbols.values() if symbol not in price_symbols]
    if missing_benchmarks:
        raise ValidationError(
            f"Benchmark price history is missing for symbols: {missing_benchmarks}. Include benchmark rows in prices.csv or download them."
        )

    universe_symbols = set(universe_window["symbol"].astype(str).unique())
    fundamentals_symbols = set(fundamentals["symbol"].astype(str).unique())
    uncovered_fundamentals = sorted(universe_symbols - fundamentals_symbols)
    if uncovered_fundamentals:
        preview = uncovered_fundamentals[:10]
        warnings.append(
            f"{len(uncovered_fundamentals)} universe symbols have no fundamentals coverage and will fail quality filters. Example: {preview}"
        )

    uncovered_prices = sorted(universe_symbols - price_symbols)
    if uncovered_prices:
        preview = uncovered_prices[:10]
        warnings.append(
            f"{len(uncovered_prices)} universe symbols have no price history and will be skipped. Example: {preview}"
        )

    static_membership = (
        universe["start_date"].nunique() == 1
        and universe["end_date"].nunique() == 1
        and pd.to_datetime(universe["start_date"].iloc[0]) <= pd.Timestamp("1900-01-01")
        and pd.to_datetime(universe["end_date"].iloc[0]) >= pd.Timestamp("2099-01-01")
    )
    if static_membership:
        warnings.append(
            "Universe appears static across all dates, which introduces survivorship bias unless it represents a true point-in-time historical membership file."
        )
    return warnings


def read_csv_checked(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {path}")
    return pd.read_csv(path)
