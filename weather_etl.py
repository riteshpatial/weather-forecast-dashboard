"""
Weather forecast ETL.

Extracts point forecasts (2 m temperature, 10 m wind speed and gusts,
precipitation, total cloud cover, 2 m relative humidity)
for every station in stations.json from two global NWP models and stores
them as Parquet:

    weather_data/<MODEL>/<STATION_ID>/<YYYYMMDD_HHZ>/forecast.parquet

Sources
    GFS  - NOAA GFS 0.25 deg GRIB2, downloaded with Herbie (byte-range subsets)
    ICON - DWD ICON global, via the free Open-Meteo API (Herbie has no ICON)

Both models are written on the same 6-hourly time axis with the same columns,
so they can be compared directly.

Usage
    python weather_etl.py                      # latest runs, all models
    python weather_etl.py --models GFS         # one model
    python weather_etl.py --run "2025-10-17 06:00"   # a specific GFS run
    python weather_etl.py --force              # overwrite existing files
"""

import argparse
import json
import logging
import shutil
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

# ---------------------------------------------------------------- config ----
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "weather_data"
STATIONS_FILE = BASE_DIR / "stations.json"

MODELS = ["GFS", "ICON"]
MAX_STATIONS = None            # None = all stations in stations.json
MAX_DAYS = {"GFS": 7, "ICON": 5}  # ICON 06/18Z runs only reach +120 h
STEP_HOURS = 6                 # output time step
GFS_WORKERS = 4                # parallel GRIB downloads
HTTP_TIMEOUT = 60

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
ICON_META_URL = "https://api.open-meteo.com/data/dwd_icon/static/meta.json"

COLUMNS = [
    "model", "station_id", "run_time", "valid_time", "lead_hours", "lead_day",
    "temperature_c", "wind_speed_ms", "wind_gust_ms", "precipitation_mm",
    "cloud_cover_pct", "humidity_pct", "grid_lat", "grid_lon",
]
VALUE_COLUMNS = ["temperature_c", "wind_speed_ms", "wind_gust_ms", "precipitation_mm",
                 "cloud_cover_pct", "humidity_pct"]

log = logging.getLogger("weather_etl")


# -------------------------------------------------------------- stations ----
def load_stations(path=STATIONS_FILE, limit=MAX_STATIONS):
    """Read and validate the station list."""
    with open(path, "r", encoding="utf-8") as f:
        stations = json.load(f)
    if not isinstance(stations, list) or not stations:
        raise ValueError(f"{path} must contain a non-empty JSON list")

    for i, s in enumerate(stations):
        missing = {"station_id", "lat", "lon"} - set(s)
        if missing:
            raise ValueError(f"Station #{i} is missing {sorted(missing)}")
        if not -90 <= float(s["lat"]) <= 90 or not -180 <= float(s["lon"]) <= 360:
            raise ValueError(f"Station {s['station_id']} has invalid lat/lon")

    ids = [s["station_id"] for s in stations]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate station_id in stations.json")
    return stations[:limit] if limit else stations


# ------------------------------------------------------------------- GFS ----
GFS_KW = dict(model="gfs", product="pgrb2.0p25",
              priority=["aws", "google", "nomads"], verbose=False)


def latest_gfs_run(max_days, lookback_runs=6):
    """Most recent GFS cycle whose last needed forecast hour is published."""
    from herbie import Herbie

    last_fxx = max_days * 24
    cycle = pd.Timestamp.now(tz="UTC").floor("6h").tz_localize(None)
    for _ in range(lookback_runs):
        H = Herbie(cycle, fxx=last_fxx, **GFS_KW)
        if H.grib is not None and H.idx is not None:
            return cycle
        cycle -= pd.Timedelta(hours=6)
    raise RuntimeError("No complete GFS run found in the last "
                       f"{lookback_runs * 6} hours")


def _gfs_search(fxx):
    search = (":(?:TMP:2 m above ground|UGRD:10 m above ground|VGRD:10 m above ground"
              "|RH:2 m above ground|GUST:surface"
              # instantaneous total cloud (not the "N-M hour ave" field)
              "|TCDC:entire atmosphere:(?:anl|[0-9]+ hour fcst)")
    if fxx > 0:  # precip bucket accumulated over the previous STEP_HOURS
        search += f"|APCP:surface:{fxx - STEP_HOURS}-{fxx} hour acc"
    return search + ")"


def _gfs_download(run, fxx):
    """Download the GRIB subset for one forecast hour (thread-safe)."""
    from herbie import Herbie

    H = Herbie(run, fxx=fxx, **GFS_KW)
    if H.grib is None:
        raise RuntimeError(f"GFS F{fxx:03d} not available for {run:%Y-%m-%d %HZ}")
    # overwrite: never trust a subset left behind by an interrupted run
    H.download(_gfs_search(fxx), overwrite=True)
    return H


def _gfs_extract(H, lats, lons):
    """Sample one downloaded forecast hour at all stations.

    ecCodes is NOT thread-safe, so this must run in a single thread.
    """
    search = _gfs_search(H.fxx)
    local = Path(H.get_localFilePath(search))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            datasets = H.xarray(search, remove_grib=False)
        if isinstance(datasets, xr.Dataset):
            datasets = [datasets]

        # GFS longitudes run 0..360; station longitudes may be -180..180
        pts = dict(
            latitude=xr.DataArray(lats, dims="station"),
            longitude=xr.DataArray(np.mod(lons, 360.0), dims="station"),
            method="nearest",
        )
        out = {"fxx": H.fxx}
        for ds in datasets:
            p = ds.sel(**pts).load()
            out["valid_time"] = pd.Timestamp(p["valid_time"].values)
            out["grid_lat"] = p["latitude"].values
            out["grid_lon"] = ((p["longitude"].values + 180) % 360) - 180
            if "t2m" in p:
                out["temperature_c"] = p["t2m"].values - 273.15
            if "u10" in p and "v10" in p:
                out["wind_speed_ms"] = np.hypot(p["u10"].values, p["v10"].values)
            if "tp" in p:
                out["precipitation_mm"] = p["tp"].values  # kg m-2 == mm
            if "gust" in p:
                out["wind_gust_ms"] = p["gust"].values
            if "tcc" in p:
                out["cloud_cover_pct"] = p["tcc"].values
            if "r2" in p:
                out["humidity_pct"] = p["r2"].values
            ds.close()
        return out
    finally:
        # GRIB subsets and the local index copy are temporary
        local.unlink(missing_ok=True)
        Path(f"{H.get_localFilePath()}.idx").unlink(missing_ok=True)


def resolve_gfs_run(run, max_days):
    if run is None:
        return latest_gfs_run(max_days)
    run = pd.Timestamp(run)
    if run.tzinfo is not None:
        run = run.tz_convert("UTC").tz_localize(None)
    if run.hour % 6 or run.minute:
        raise ValueError("GFS runs are at 00, 06, 12 and 18 UTC")
    return run


def fetch_gfs(stations, max_days, run, workers=GFS_WORKERS):
    lats = np.array([s["lat"] for s in stations], dtype=float)
    lons = np.array([s["lon"] for s in stations], dtype=float)
    hours = list(range(0, max_days * 24 + 1, STEP_HOURS))
    log.info("GFS run %s: %d forecast hours x %d stations",
             f"{run:%Y-%m-%d %HZ}", len(hours), len(stations))

    # Download in parallel, decode sequentially (ecCodes is not thread-safe)
    steps = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for H in pool.map(lambda f: _gfs_download(run, f), hours):
            steps.append(_gfs_extract(H, lats, lons))
            log.debug("GFS F%03d done", H.fxx)

    n = len(stations)
    rows = []
    for st in steps:
        for i, s in enumerate(stations):
            row = {"station_id": s["station_id"], "valid_time": st["valid_time"],
                   "lead_hours": st["fxx"], "grid_lat": st["grid_lat"][i],
                   "grid_lon": st["grid_lon"][i]}
            for c in VALUE_COLUMNS:
                row[c] = st.get(c, np.full(n, np.nan))[i]
            rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ ICON ----
def latest_icon_run():
    meta = requests.get(ICON_META_URL, timeout=HTTP_TIMEOUT)
    meta.raise_for_status()
    ts = meta.json()["last_run_initialisation_time"]
    return pd.Timestamp(ts, unit="s")


def fetch_icon(stations, max_days, run):
    """ICON global from Open-Meteo, aggregated to the GFS 6-hourly layout."""
    log.info("ICON run %s: %d stations", f"{run:%Y-%m-%d %HZ}", len(stations))

    params = {
        "latitude": ",".join(str(s["lat"]) for s in stations),
        "longitude": ",".join(str(s["lon"]) for s in stations),
        "hourly": ("temperature_2m,precipitation,wind_speed_10m,wind_gusts_10m,"
                   "cloud_cover,relative_humidity_2m"),
        "models": "icon_global",
        "wind_speed_unit": "ms",
        "timezone": "UTC",
        "forecast_days": min(16, max_days + 2),
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=HTTP_TIMEOUT)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):  # single station -> single object
        payload = [payload]

    targets = pd.date_range(run, run + pd.Timedelta(days=max_days),
                            freq=f"{STEP_HOURS}h")
    frames = []
    for s, loc in zip(stations, payload):
        h = pd.DataFrame(loc["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h.set_index("time").sort_index()
        # Open-Meteo precipitation at hour t is the sum over (t-1h, t]
        precip = h["precipitation"].rolling(STEP_HOURS, min_periods=STEP_HOURS).sum()

        df = pd.DataFrame({
            "station_id": s["station_id"],
            "valid_time": targets,
            "lead_hours": ((targets - run) / pd.Timedelta(hours=1)).astype(int),
            "temperature_c": h["temperature_2m"].reindex(targets).values,
            "wind_speed_ms": h["wind_speed_10m"].reindex(targets).values,
            "precipitation_mm": precip.reindex(targets).values,
            "wind_gust_ms": h["wind_gusts_10m"].reindex(targets).values,
            "cloud_cover_pct": h["cloud_cover"].reindex(targets).values,
            "humidity_pct": h["relative_humidity_2m"].reindex(targets).values,
            "grid_lat": loc["latitude"],
            "grid_lon": loc["longitude"],
        })
        df.loc[df["lead_hours"] == 0, "precipitation_mm"] = np.nan  # match GFS
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["temperature_c", "wind_speed_ms"], how="all")
    return df


MODEL_NAMES = ["GFS", "ICON"]


# ----------------------------------------------------------------- load -----
def finalize(df, model, run, max_days):
    df = df.copy()
    df["model"] = model
    df["run_time"] = pd.Timestamp(run).tz_localize("UTC")
    df["valid_time"] = pd.to_datetime(df["valid_time"]).dt.tz_localize("UTC")
    for c in ["run_time", "valid_time"]:
        df[c] = df[c].astype("datetime64[us, UTC]")
    df = df[df["lead_hours"].between(0, max_days * 24)]
    df["lead_day"] = df["lead_hours"] // 24
    for c in VALUE_COLUMNS:
        df[c] = df[c].astype(float).round(2)
    return df[COLUMNS].sort_values(["station_id", "valid_time"]).reset_index(drop=True)


def output_path(model, station_id, run):
    return DATA_DIR / model / station_id / f"{run:%Y%m%d_%H}Z" / "forecast.parquet"


def save(df, model, run, force=False):
    written = []
    for station_id, part in df.groupby("station_id", sort=True):
        path = output_path(model, station_id, run)
        if path.exists() and not force:
            log.info("  exists, skipped: %s", path.relative_to(BASE_DIR))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        part.to_parquet(path, index=False)
        written.append(path)
        log.info("  saved %3d rows -> %s", len(part), path.relative_to(BASE_DIR))
    return written


def prune_runs(keep):
    """Keep only the newest `keep` runs per model/station folder."""
    removed = 0
    for station_dir in DATA_DIR.glob("*/*"):
        if not station_dir.is_dir():
            continue
        runs = sorted((d for d in station_dir.iterdir()
                       if d.is_dir() and (d / "forecast.parquet").exists()),
                      key=lambda d: d.name, reverse=True)
        for old in runs[keep:]:
            shutil.rmtree(old)
            removed += 1
            log.info("  pruned %s", old.relative_to(BASE_DIR))
    return removed


def run_model(model, stations, force=False, gfs_run=None, workers=GFS_WORKERS):
    max_days = MAX_DAYS[model]
    run = resolve_gfs_run(gfs_run, max_days) if model == "GFS" else latest_icon_run()

    if not force and all(output_path(model, s["station_id"], run).exists()
                         for s in stations):
        log.info("%s run %s already stored for all stations",
                 model, f"{run:%Y-%m-%d %HZ}")
        return []

    if model == "GFS":
        raw = fetch_gfs(stations, max_days, run, workers=workers)
    else:
        raw = fetch_icon(stations, max_days, run)
    df = finalize(raw, model, run, max_days)
    if df.empty:
        raise RuntimeError(f"{model}: no data returned")
    gaps = df[["temperature_c", "wind_speed_ms"]].isna().sum().sum()
    if gaps:
        log.warning("%s: %d missing temperature/wind values", model, gaps)
    return save(df, model, run, force=force)


# ------------------------------------------------------------------ main ----
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=MODELS,
                   type=str.upper, choices=MODEL_NAMES)
    p.add_argument("--run", help='GFS run time, e.g. "2025-10-17 06:00" '
                                 "(default: latest complete run). ICON always "
                                 "uses the latest run.")
    p.add_argument("--max-stations", type=int, default=MAX_STATIONS)
    p.add_argument("--workers", type=int, default=GFS_WORKERS)
    p.add_argument("--force", action="store_true",
                   help="overwrite existing Parquet files")
    p.add_argument("--keep-runs", type=int, metavar="N",
                   help="after fetching, delete all but the newest N runs "
                        "per model and station")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")

    try:
        stations = load_stations(limit=args.max_stations)
    except (OSError, ValueError) as e:  # JSONDecodeError is a ValueError
        log.error("Cannot load stations: %s", e)
        return 2
    log.info("Stations: %s", ", ".join(s["station_id"] for s in stations))

    failed = []
    for model in args.models:
        try:
            run_model(model, stations, force=args.force,
                      gfs_run=args.run, workers=args.workers)
        except Exception as e:
            failed.append(model)
            log.exception("%s failed: %s", model, e)

    if args.keep_runs:
        prune_runs(max(1, args.keep_runs))

    if failed:
        log.error("Finished with errors: %s", ", ".join(failed))
        return 1
    log.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
