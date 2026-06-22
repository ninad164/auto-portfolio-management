from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd

from .config import PathConfig
from .dataset_metadata import load_dataset_metadata, write_dataset_metadata
from .universe_history import load_universe_history


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build point-in-time universe intervals from dated NIFTY 500 snapshot CSV files.")
    parser.add_argument("--snapshots-dir", default=None)
    parser.add_argument("--output-file", default=None)
    parser.add_argument("--metadata-file", default=None)
    return parser.parse_args()


def infer_snapshot_frequency(snapshot_dates: List[pd.Timestamp]) -> str:
    if len(snapshot_dates) < 2:
        return "current_snapshot_only"
    day_deltas = sorted((snapshot_dates[idx] - snapshot_dates[idx - 1]).days for idx in range(1, len(snapshot_dates)))
    median_delta = day_deltas[len(day_deltas) // 2]
    if median_delta <= 35:
        return "monthly_snapshots"
    if median_delta <= 110:
        return "quarterly_snapshots"
    if median_delta <= 400:
        return "annual_snapshots"
    return "historical_snapshots"


def build_universe_history_from_snapshots(snapshots_dir: Path) -> tuple[pd.DataFrame, Dict[str, object]]:
    snapshot_files = sorted(snapshots_dir.glob("nifty500_*.csv"))
    if not snapshot_files:
        raise FileNotFoundError(
            f"No snapshot files found in {snapshots_dir}. Add dated files like nifty500_2016-01-01.csv before building historical universe intervals."
        )

    snapshots: List[tuple[pd.Timestamp, pd.DataFrame, Path]] = []
    for snapshot_file in snapshot_files:
        date_text = snapshot_file.stem.replace("nifty500_", "")
        snapshot_date = pd.Timestamp(date_text)
        frame = pd.read_csv(snapshot_file, keep_default_na=False).copy()
        missing = [column for column in ["ticker", "company_name"] if column not in frame.columns]
        if missing:
            raise ValueError(f"Snapshot file {snapshot_file} is missing required columns: {missing}")
        frame["ticker"] = frame["ticker"].astype(str).str.strip()
        frame["company_name"] = frame["company_name"].astype(str).str.strip()
        frame = frame.loc[frame["ticker"] != ""].drop_duplicates(subset=["ticker"]).reset_index(drop=True)
        snapshots.append((snapshot_date, frame, snapshot_file))

    interval_map: Dict[str, Dict[str, object]] = {}
    rows: List[Dict[str, object]] = []
    snapshot_dates = [item[0] for item in snapshots]
    next_dates = snapshot_dates[1:] + [None]

    for (snapshot_date, frame, snapshot_file), next_snapshot_date in zip(snapshots, next_dates):
        current_tickers = set(frame["ticker"].tolist())
        for _, record in frame.iterrows():
            ticker = record["ticker"]
            if ticker not in interval_map:
                interval_map[ticker] = {
                    "company_name": record["company_name"],
                    "start_date": snapshot_date,
                    "last_seen": snapshot_date,
                    "source": snapshot_file.name,
                }
            else:
                interval_map[ticker]["last_seen"] = snapshot_date

        closed_tickers = []
        for ticker, interval in interval_map.items():
            if ticker in current_tickers:
                continue
            end_date = snapshot_date - pd.Timedelta(days=1)
            rows.append(
                {
                    "ticker": ticker,
                    "company_name": interval["company_name"],
                    "start_date": interval["start_date"].date().isoformat(),
                    "end_date": end_date.date().isoformat(),
                    "source": interval["source"],
                    "notes": f"Inferred from dated snapshots through {interval['last_seen'].date().isoformat()}",
                }
            )
            closed_tickers.append(ticker)
        for ticker in closed_tickers:
            interval_map.pop(ticker, None)

        if next_snapshot_date is None:
            for ticker, interval in interval_map.items():
                rows.append(
                    {
                        "ticker": ticker,
                        "company_name": interval["company_name"],
                        "start_date": interval["start_date"].date().isoformat(),
                        "end_date": "",
                        "source": interval["source"],
                        "notes": f"Open interval inferred from final snapshot dated {snapshot_date.date().isoformat()}",
                    }
                )

    universe = pd.DataFrame(rows).sort_values(["ticker", "start_date", "end_date"]).reset_index(drop=True)
    mode = infer_snapshot_frequency(snapshot_dates)
    metadata_fields = {
        "universe_mode": mode,
        "universe_snapshot_count": len(snapshot_files),
        "universe_snapshot_frequency": mode,
        "survivorship_bias_status": "medium" if mode == "annual_snapshots" else ("low" if mode in {"quarterly_snapshots", "monthly_snapshots", "exact_point_in_time"} else "unknown"),
        "universe_start_date": snapshot_dates[0].date().isoformat(),
        "universe_end_date": snapshot_dates[-1].date().isoformat(),
    }
    return universe, metadata_fields


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    paths = PathConfig.from_project_root(project_root)
    snapshots_dir = Path(args.snapshots_dir) if args.snapshots_dir else paths.universe_snapshots_dir
    output_file = Path(args.output_file) if args.output_file else paths.universe_file
    metadata_file = Path(args.metadata_file) if args.metadata_file else paths.dataset_metadata_file

    universe, metadata_fields = build_universe_history_from_snapshots(snapshots_dir)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    universe.to_csv(output_file, index=False)
    load_universe_history(output_file)

    metadata = load_dataset_metadata(metadata_file, fallback_symbols=universe["ticker"].tolist())
    updated_metadata = type(metadata)(**{**metadata.__dict__, **metadata_fields})
    write_dataset_metadata(metadata_file, updated_metadata)
    print(f"Saved historical universe to {output_file}")
    print(f"Updated dataset metadata at {metadata_file}")


if __name__ == "__main__":
    main()
