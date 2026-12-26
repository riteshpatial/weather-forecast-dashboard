# Weather forecast ETL + dashboard

**Live dashboard:** https://riteshpatial-weather.streamlit.app

Downloads point forecasts for the stations in `stations.json` from two global
weather models, stores them as Parquet, and shows them in a Streamlit
dashboard.

| Model | Source | Horizon | Step |
|-------|--------|---------|------|
| GFS (NOAA, 0.25°) | GRIB2 subsets from AWS via [Herbie](https://herbie.readthedocs.io) | 7 days | 6 h |
| ICON (DWD, global) | [Open-Meteo](https://open-meteo.com) API (Herbie has no ICON) | 5 days | 6 h |

Variables: 2 m temperature, 10 m wind speed and gusts, precipitation (mm over
the 6 h before `valid_time`; empty at lead 0), total cloud cover, and 2 m
relative humidity. There are 8 cities: New York, New Delhi, Mumbai, London,
Dubai, Singapore, Tokyo and Sydney.

```
weather_etl.py ──► weather_data/<MODEL>/<STATION>/<YYYYMMDD_HHZ>/forecast.parquet ──► dashboard.py
      ▲
GitHub Actions, every 6 h (.github/workflows/update-forecasts.yml)
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-etl.txt
```

`requirements.txt` holds only what the dashboard needs, which is what
Streamlit Community Cloud installs. `requirements-etl.txt` adds the GRIB stack.
Do not install the deprecated `eccodes-python` package alongside `eccodes`:
both write to the same folder, and the mix fails with
`failed to set key 'missingValue'`.

## Run locally

```powershell
.venv\Scripts\streamlit run dashboard.py          # dashboard at http://localhost:8501
.venv\Scripts\python weather_etl.py               # fetch latest GFS + ICON runs
.venv\Scripts\python check_data.py                # terminal summary + GFS vs ICON
```

ETL options:

| option | effect |
|--------|--------|
| `--models GFS` | fetch only one model |
| `--run "2025-10-17 06:00"` | a past GFS run (ICON always uses the latest) |
| `--force` | overwrite runs that are already stored |
| `--keep-runs 8` | afterwards, delete all but the newest 8 runs per model/station |

A run that is already stored for every station is skipped. A GFS run takes
1.5–7 minutes, depending on the connection.

## Dashboard

- Location (shareable as `?station=STN004`), model, run and unit (°C/°F,
  m/s / km/h) controls in the sidebar
- Current conditions (with gusts and humidity), the next 24 h, and the
  GFS–ICON temperature spread
- 7-day outlook cards with an icon from rain, gusts and daytime cloud cover
- An "All locations" table
- Temperature, wind and gust, rain, and cloud and humidity charts with hover
  values, in the station's local time
- Data table with CSV download
- **Update data** runs the ETL. It is hidden on the hosted app, where GitHub
  Actions refreshes the data (or set `WEATHER_READONLY=1`).

## Deployment

1. Push the repository to GitHub. The **Update forecasts** workflow runs at
   05:15, 11:15, 17:15 and 23:15 UTC (or on demand from the Actions tab). It
   commits new runs and keeps the last 8.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the
   repo with `dashboard.py` as the main file. Each data commit redeploys the
   app with the new data.

## Output columns

| column | meaning |
|--------|---------|
| model, station_id | identifiers |
| run_time, valid_time | model start time and forecast time (UTC) |
| lead_hours, lead_day | hours / whole days after `run_time` |
| temperature_c, wind_speed_ms, wind_gust_ms, precipitation_mm, cloud_cover_pct, humidity_pct | forecast values |
| grid_lat, grid_lon | model grid point used (nearest to the station) |

## Adding a station

Add an entry to `stations.json`. `name` and `timezone` (an IANA name such as
`Europe/London`) are optional but make the dashboard nicer. Longitudes can be
in -180..180 or 0..360.
