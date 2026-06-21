from __future__ import annotations

import argparse
from pathlib import Path

from .config import PathConfig, StrategyConfig
from .data_loader import load_fundamentals, load_price_frame, load_universe
from .validation import validate_backtest_inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate backtest input CSV schemas and date coverage")
    parser.add_argument("--start-date", required=True)
    parser.add_argument("--end-date", required=True)
    parser.add_argument("--prices-file", default=None)
    parser.add_argument("--no-download", action="store_true", help="Validate only local CSV data without fetching missing prices.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    paths = PathConfig.from_project_root(project_root)
    strategy = StrategyConfig()

    universe = load_universe(paths.universe_file)
    fundamentals = load_fundamentals(paths.fundamentals_file)
    prices = load_price_frame(
        paths=paths,
        symbols=universe["symbol"].tolist() + list(strategy.benchmark_symbols.values()),
        start_date=args.start_date,
        end_date=args.end_date,
        prices_file=args.prices_file,
        download_missing=not args.no_download,
    )
    warnings = validate_backtest_inputs(
        universe=universe,
        fundamentals=fundamentals,
        prices=prices,
        start_date=args.start_date,
        end_date=args.end_date,
        benchmark_symbols=strategy.benchmark_symbols,
    )
    print("Validation passed.")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
