import pandas as pd
import pytest

from src.backtester import simulate_benchmark
from src.validation import ValidationError, validate_prices_frame


def test_validate_prices_rejects_duplicate_symbol_dates():
    prices = pd.DataFrame(
        {
            "date": ["2024-01-01", "2024-01-01"],
            "symbol": ["AAA.NS", "AAA.NS"],
            "open": [100, 100],
            "high": [101, 101],
            "low": [99, 99],
            "close": [100, 100],
            "adj_close": [100, 100],
            "volume": [1000, 1000],
        }
    )
    with pytest.raises(ValidationError):
        validate_prices_frame(prices)


def test_simulate_benchmark_does_not_double_count_initial_capital():
    dates = pd.bdate_range("2024-01-01", periods=5)
    benchmark_prices = pd.Series([100, 101, 102, 103, 104], index=dates)
    values = simulate_benchmark(benchmark_prices, [dates[0], dates[3]], 1000, 100)
    assert values.iloc[0] == 1000
