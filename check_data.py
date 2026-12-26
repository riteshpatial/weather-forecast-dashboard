"""
Inspect the Parquet files written by weather_etl.py.

    python check_data.py                 # latest run of every model/station
    python check_data.py --all           # list every stored file
    python check_data.py path/to/forecast.parquet   # print one file
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "weather_data"


def find_files():
    """{(model, station, run): path} for every stored forecast."""
    files = {}
    for path in DATA_DIR.glob("*/*/*/forecast.parquet"):
        run_dir = path.parent
        files[(run_dir.parent.parent.name, run_dir.parent.name, run_dir.name)] = path
    return files


def latest_per_station(files):
    latest = {}
    for (model, station, run), path in sorted(files.items()):
        latest[(model, station)] = (run, path)  # sorted -> last run wins
    return latest


def summarize(df):
    return pd.Series({
        "rows": len(df),
        "from": df["valid_time"].min().strftime("%Y-%m-%d %HZ"),
        "to": df["valid_time"].max().strftime("%Y-%m-%d %HZ"),
        "temp_min_c": df["temperature_c"].min(),
        "temp_max_c": df["temperature_c"].max(),
        "wind_max_ms": df["wind_speed_ms"].max(),
        "precip_total_mm": df["precipitation_mm"].sum(),
        "missing_values": int(df[["temperature_c", "wind_speed_ms"]].isna().sum().sum()),
    })


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", nargs="?", help="a single forecast.parquet to print")
    p.add_argument("--all", action="store_true", help="list every stored file")
    args = p.parse_args(argv)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    if args.file:
        df = pd.read_parquet(args.file)
        print(df.to_string(index=False))
        return 0

    files = find_files()
    if not files:
        print(f"No forecasts found under {DATA_DIR}. Run weather_etl.py first.")
        return 1

    if args.all:
        for (model, station, run), path in sorted(files.items()):
            print(f"{model:5} {station:8} {run}  {path.stat().st_size:>7,} B")
        return 0

    latest = latest_per_station(files)
    frames, summary = [], {}
    for (model, station), (run, path) in sorted(latest.items()):
        df = pd.read_parquet(path)
        frames.append(df)
        summary[(model, station, run)] = summarize(df)

    print("Latest run per model / station")
    print(pd.DataFrame(summary).T.rename_axis(["model", "station", "run"]).to_string())

    # Side-by-side GFS vs ICON for the times both models cover
    both = pd.concat(frames, ignore_index=True)
    if both["model"].nunique() > 1:
        wide = both.pivot_table(index=["station_id", "valid_time"], columns="model",
                                values=["temperature_c", "wind_speed_ms",
                                        "precipitation_mm"])
        wide = wide.dropna()
        if not wide.empty:
            wide.columns = [f"{v}_{m}" for v, m in wide.columns]
            print("\nGFS vs ICON (common valid times)")
            for station, part in wide.groupby(level="station_id"):
                print(f"\n{station}")
                print(part.droplevel("station_id").round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
