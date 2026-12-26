"""
Weather forecast dashboard (Streamlit).

    .venv\\Scripts\\streamlit run dashboard.py

Reads the Parquet files written by weather_etl.py and shows them in each
station's local time. The sidebar can run the ETL to fetch new forecasts.
"""

import html
import json
import os
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "weather_data"
STATIONS_FILE = BASE_DIR / "stations.json"
ETL_SCRIPT = BASE_DIR / "weather_etl.py"

MODELS = ["GFS", "ICON"]  # fixed order: colour follows the model, never its rank
MODEL_INFO = {
    "GFS": "NOAA Global Forecast System · 0.25° grid · 7 days",
    "ICON": "DWD ICON global · ~13 km grid · 5 days",
}
STALE_AFTER_H = 12  # a new GFS/ICON run is published every 6 h
# On Streamlit Community Cloud the data is refreshed by GitHub Actions, so the
# in-app ETL is hidden there (apps run from /mount/src/<repo>).
READ_ONLY = (os.environ.get("WEATHER_READONLY") == "1"
             or BASE_DIR.as_posix().startswith("/mount/src/"))

# Categorical slots 1-2 of the validated reference palette (light / dark steps).
# Everything else is theme-neutral grey so the page reads in both themes.
SERIES = {"light": ["#257de0", "#f47230"], "dark": ["#338ced", "#e76624"]}
NEUTRAL = {"muted": "#8a8a8a", "grid": "rgba(128,128,128,0.18)",
           "axis": "rgba(128,128,128,0.35)"}

st.set_page_config(page_title="Weather forecasts", page_icon="🌦️", layout="wide")


# ------------------------------------------------------------------ data ----
@st.cache_data(ttl=300)
def load_forecasts():
    frames = [pd.read_parquet(p) for p in DATA_DIR.glob("*/*/*/forecast.parquet")]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["run"] = df["run_time"].dt.strftime("%Y-%m-%d %HZ")
    return df


@st.cache_data(ttl=300)
def load_stations():
    with open(STATIONS_FILE, encoding="utf-8") as f:
        return {s["station_id"]: s for s in json.load(f)}


def run_etl(force=False):
    """Run weather_etl.py in a subprocess and stream its log into the page."""
    cmd = [sys.executable, str(ETL_SCRIPT)] + (["--force"] if force else [])
    lines = []
    with st.status("Fetching forecasts… GFS takes 1–7 minutes", expanded=True) as status:
        box = st.empty()
        proc = subprocess.Popen(cmd, cwd=BASE_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")
        for line in proc.stdout:
            lines.append(line.rstrip())
            box.code("\n".join(lines[-12:]), language=None)
        proc.wait()
        if proc.returncode == 0:
            status.update(label="Forecasts updated", state="complete", expanded=False)
        else:
            status.update(label=f"Update failed (exit code {proc.returncode})",
                          state="error", expanded=True)
    load_forecasts.clear()


# ---------------------------------------------------------------- helpers ---
def wall_clock(ts, tz):
    """UTC timestamps -> naive wall-clock time in the station's zone."""
    return ts.dt.tz_convert(tz).dt.tz_localize(None)


def vega_time(naive):
    """Wall-clock time encoded as 'UTC' so Vega shows it unchanged in any browser."""
    return naive.dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def vl_datetime(ts):
    """Vega-Lite DateTime object (numeric domains break inside Streamlit)."""
    ts = pd.Timestamp(ts)
    return {"year": ts.year, "month": ts.month, "date": ts.day,
            "hours": ts.hour, "minutes": ts.minute, "utc": True}


def fmt_age(hours):
    if hours < 1:
        return "less than an hour ago"
    if hours < 48:
        return f"{hours:.0f} h ago"
    return f"{hours / 24:.0f} days ago"


def day_icon(rain, tmax, wind_max, wind_unit):
    windy = wind_max >= (10 if wind_unit == "m/s" else 36)
    if rain >= 1 and tmax <= (1 if TEMP_UNIT == "°C" else 34):
        return "🌨️", "Snow likely"
    if rain >= 10:
        return "🌧️", "Heavy rain"
    if rain >= 1:
        return "🌦️", "Showers"
    if windy:
        return "💨", "Windy"
    return "🌤️", "Dry"


# ---------------------------------------------------------------- charts ----
def x_enc(field, domain, t):
    return alt.X(f"{field}:T", title=None,
                 scale=alt.Scale(type="utc", domain=domain),
                 axis=alt.Axis(labelExpr="utcFormat(datum.value, '%a %d')",
                               tickCount="day", grid=True, gridColor=t["grid"],
                               labelColor=t["muted"], domainColor=t["axis"],
                               tickColor=t["axis"], labelPadding=6, labelFontSize=12))


def y_enc(field, unit, t, zero=False):
    return alt.Y(f"{field}:Q", title=unit,
                 scale=alt.Scale(zero=zero, nice=True),
                 axis=alt.Axis(grid=True, gridColor=t["grid"], domain=False, ticks=False,
                               labelColor=t["muted"], titleColor=t["muted"],
                               tickCount=5, labelFontSize=12, titleFontWeight="normal"))


def now_layer(now_str, t):
    if now_str is None:
        return []
    d = pd.DataFrame({"t": [now_str], "label": ["Now"]})
    rule = alt.Chart(d).mark_rule(color=t["muted"], strokeDash=[4, 4],
                                  strokeWidth=1).encode(x="t:T")
    text = alt.Chart(d).mark_text(align="left", dx=5, dy=2, baseline="top",
                                  color=t["muted"], fontSize=11).encode(
        x="t:T", y=alt.value(0), text="label:N")
    return [rule, text]


def line_chart(df, field, unit, models, colors, t, domain, now_str):
    data = df[["t", "t_label", "model", field]].dropna()
    hover = alt.selection_point(fields=["t"], nearest=True, on="pointerover",
                                clear="pointerout", empty=False)
    x = x_enc("t", domain, t)
    y = y_enc(field, unit, t)
    color = alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=colors), legend=None)

    base = alt.Chart(data).encode(x=x)
    lines = base.mark_line(strokeWidth=2, interpolate="monotone").encode(y=y, color=color)
    points = base.mark_point(size=80, filled=True, opacity=1).encode(
        y=y, color=color).transform_filter(hover)
    tooltip = [alt.Tooltip("t_label:N", title="Local time")]
    tooltip += [alt.Tooltip(f"{m}:Q", title=f"{m} ({unit})", format=".1f") for m in models]
    rule = (alt.Chart(data)
            .transform_pivot("model", value=field, groupby=["t", "t_label"])
            .mark_rule(color=t["muted"], strokeWidth=1)
            .encode(x="t:T", opacity=alt.condition(hover, alt.value(0.5), alt.value(0)),
                    tooltip=tooltip)
            .add_params(hover))
    return alt.layer(*now_layer(now_str, t), lines, points, rule).properties(height=300)


def rain_chart(df, models, colors, t, domain, now_str):
    """Each bar spans the 6 h window it accumulates over; models share the window."""
    data = df[["t_local", "model", "rain"]].dropna().copy()
    width = pd.Timedelta(hours=6) / len(models)
    gap = pd.Timedelta(minutes=12)  # visible gap between adjacent bars
    offset = data["model"].map({m: i for i, m in enumerate(models)}) * width
    start = data["t_local"] - pd.Timedelta(hours=6) + offset
    data["start"] = vega_time(start + gap / 2)
    data["end"] = vega_time(start + width - gap / 2)
    data["window"] = ((data["t_local"] - pd.Timedelta(hours=6)).dt.strftime("%a %d %b, %H:%M")
                      + " – " + data["t_local"].dt.strftime("%H:%M"))
    # rect + explicit y2: a bar with x/x2 would be drawn as a horizontal range bar
    bars = alt.Chart(data).mark_rect(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=x_enc("start", domain, t), x2="end:T",
        y=y_enc("rain", RAIN_UNIT, t, zero=True), y2=alt.datum(0),
        color=alt.Color("model:N", scale=alt.Scale(domain=MODELS, range=colors), legend=None),
        tooltip=[alt.Tooltip("model:N", title="Model"),
                 alt.Tooltip("window:N", title="Window"),
                 alt.Tooltip("rain:Q", title=f"Rain ({RAIN_UNIT})", format=".1f")],
    )
    return alt.layer(*now_layer(now_str, t), bars).properties(height=300)


def render(chart):
    st.altair_chart(chart.configure_view(stroke=None)
                    .configure(background="transparent", font="sans-serif",
                               padding={"left": 4, "right": 12, "top": 12, "bottom": 4}),
                    width="stretch")


def legend_html(models, color_of, runs, t):
    items = "".join(
        f"<span style='display:inline-flex;align-items:center;gap:6px;margin-right:18px'>"
        f"<span style='width:14px;height:3px;border-radius:2px;background:{color_of[m]}'></span>"
        f"<span style='font-weight:600'>{m}</span>"
        f"<span style='opacity:0.65;font-size:0.85rem'>run {runs[m]}</span></span>"
        for m in models)
    return f"<div style='margin:0.25rem 0 0.5rem'>{items}</div>"


# ------------------------------------------------------------ page setup ----
mode = "dark" if getattr(st.context.theme, "type", "light") == "dark" else "light"
t = NEUTRAL
color_of = dict(zip(MODELS, SERIES[mode]))
colors = [color_of[m] for m in MODELS]

st.markdown(f"""
<style>
  .block-container {{padding-top: 2.2rem; max-width: 1280px;}}
  h1 {{margin-bottom: 0 !important;}}
  .days {{display:flex; gap:10px; overflow-x:auto; padding-bottom:4px;}}
  .day {{flex:1 0 118px; background:rgba(128,128,128,0.07);
        border:1px solid rgba(128,128,128,0.22); border-radius:12px;
        padding:12px 12px 10px; text-align:center;}}
  .day.today {{border-color:rgba(13,148,136,0.7);}}
  .day .name {{font-weight:600; font-size:0.95rem;}}
  .day .date {{opacity:0.6; font-size:0.8rem; margin-bottom:4px;}}
  .day .icon {{font-size:1.9rem; line-height:2.4rem;}}
  .day .desc {{opacity:0.65; font-size:0.78rem; margin-bottom:6px;}}
  .day .temps {{font-size:1.05rem;}}
  .day .temps .lo {{opacity:0.6; margin-left:6px;}}
  .day .meta {{opacity:0.7; font-size:0.8rem; margin-top:6px; line-height:1.35;}}
  [data-testid="stMetricValue"] {{font-size: 1.9rem;}}
</style>""", unsafe_allow_html=True)

stations = load_stations()
df_all = load_forecasts()

# ---------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.markdown("## 🌦️ Forecasts")
    if df_all.empty:
        station_ids = list(stations)
    else:
        station_ids = sorted(set(df_all["station_id"]) & set(stations)) or \
            sorted(df_all["station_id"].unique())
    sid = st.radio("Station", station_ids,
                   format_func=lambda s: stations.get(s, {}).get("name", s))
    available = [m for m in MODELS if not df_all.empty and m in set(df_all["model"])]
    models = st.pills("Models", MODELS, selection_mode="multi", default=available or MODELS)
    runs = []
    if not df_all.empty:
        runs = sorted(df_all.loc[df_all["station_id"] == sid, "run"].unique(), reverse=True)
    run_choice = st.selectbox("Forecast run (UTC)", ["Latest"] + runs,
                              help="Latest = newest stored run of each model")
    c1, c2 = st.columns(2)
    TEMP_UNIT = c1.segmented_control("Temperature", ["°C", "°F"], default="°C") or "°C"
    WIND_UNIT = c2.segmented_control("Wind", ["m/s", "km/h"], default="km/h") or "km/h"
    RAIN_UNIT = "mm"

    st.divider()
    if READ_ONLY:
        st.caption("🔄 New model runs are added automatically every 6 hours.")
    else:
        with st.expander("Update data"):
            st.caption("Downloads the newest model runs (GFS takes 1–7 minutes).")
            force = st.checkbox("Re-download runs already stored")
            if st.button("Fetch latest forecasts", type="primary", width="stretch"):
                run_etl(force=force)
                st.rerun()
    with st.expander("About the data"):
        st.markdown(
            "- **GFS** – " + MODEL_INFO["GFS"] + ", via [Herbie](https://herbie.readthedocs.io)\n"
            "- **ICON** – " + MODEL_INFO["ICON"] + ", via [Open-Meteo](https://open-meteo.com)\n"
            "- Values are from the model grid point nearest to the station.\n"
            "- Rain is the total over the 6 hours before each time.\n"
            "- Times are the station's local time.")

if df_all.empty:
    st.title("Weather forecasts")
    st.info("No forecasts stored yet." + ("" if READ_ONLY else
            " Open **Update data** in the sidebar and click **Fetch latest forecasts**."))
    st.stop()
if not models:
    st.warning("Select at least one model in the sidebar.")
    st.stop()

# ------------------------------------------------------- select the data ----
station = stations.get(sid, {"station_id": sid})
tz = station.get("timezone", "UTC")
df_st = df_all[(df_all["station_id"] == sid) & (df_all["model"].isin(models))]
parts, missing = [], []
for m in models:
    dm = df_st[df_st["model"] == m]
    if run_choice != "Latest":
        dm = dm[dm["run"] == run_choice]
    elif not dm.empty:
        dm = dm[dm["run_time"] == dm["run_time"].max()]
    if dm.empty:
        missing.append(m)
    else:
        parts.append(dm)
if not parts:
    st.title(station.get("name", sid))
    st.info(f"No {' / '.join(missing)} data for this station and run.")
    st.stop()

df = pd.concat(parts, ignore_index=True).sort_values(["model", "valid_time"]).copy()
shown = [m for m in MODELS if m in set(df["model"])]
runs_of = {m: df.loc[df["model"] == m, "run"].iloc[0] for m in shown}

# units
df["temp"] = df["temperature_c"] * 9 / 5 + 32 if TEMP_UNIT == "°F" else df["temperature_c"]
df["wind"] = df["wind_speed_ms"] * 3.6 if WIND_UNIT == "km/h" else df["wind_speed_ms"]
df["rain"] = df["precipitation_mm"]
df["t_local"] = wall_clock(df["valid_time"], tz)
df["t"] = vega_time(df["t_local"])
df["t_label"] = df["t_local"].dt.strftime("%a %d %b, %H:%M")

now_utc = pd.Timestamp.now(tz="UTC")
now_local = now_utc.tz_convert(tz).tz_localize(None)
in_range = df["valid_time"].min() <= now_utc <= df["valid_time"].max()
now_str = now_local.strftime("%Y-%m-%dT%H:%M:%SZ") if in_range else None
domain = [vl_datetime(df["t_local"].min() - pd.Timedelta(hours=6)),
          vl_datetime(df["t_local"].max())]
primary = shown[0]

# ----------------------------------------------------------------- header ---
newest_run = df["run_time"].max()
age_h = (now_utc - newest_run).total_seconds() / 3600
h1, h2 = st.columns([3, 1], vertical_alignment="bottom")
with h1:
    st.title(station.get("name", sid))
    lat, lon = station.get("lat"), station.get("lon")
    loc = (f"{abs(lat):.2f}°{'N' if lat >= 0 else 'S'}, {abs(lon):.2f}°{'E' if lon >= 0 else 'W'}"
           if lat is not None else sid)
    st.caption(f"{loc} · local time {now_local:%a %d %b, %H:%M} ({tz})")
with h2:
    if age_h <= STALE_AFTER_H:
        st.badge(f"Model run {fmt_age(age_h)}", icon=":material/check_circle:",
                 color="green")
    else:
        st.badge(f"Model run is {fmt_age(age_h).replace(' ago', '')} old",
                 icon=":material/schedule:", color="orange")
if missing:
    st.info(f"No {' / '.join(missing)} data for this run – showing {', '.join(shown)} only.")


# ------------------------------------------------------------- hero cards ---
def series(model, col):
    d = df[df["model"] == model].dropna(subset=[col])
    return d["valid_time"], d[col].to_numpy()


def at_time(model, col, when):
    times, vals = series(model, col)
    if times.empty or not (times.min() <= when <= times.max()):
        return None
    # compare in one unit: Parquet gives microseconds, Timestamp.value is ns
    x = times.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    return float(np.interp(pd.Timestamp(when).as_unit("ns").value, x, vals))


ref = now_utc if in_range else df["valid_time"].min()
ref_label = "Now" if in_range else f"At run start ({ref.tz_convert(tz):%a %d %b %H:%M})"
win = df[(df["model"] == primary) & (df["valid_time"] > ref)
         & (df["valid_time"] <= ref + pd.Timedelta(hours=24))]
win_rain = df[(df["model"] == primary) & (df["valid_time"] > ref)
              & (df["valid_time"] - pd.Timedelta(hours=6) < ref + pd.Timedelta(hours=24))]

c1, c2, c3 = st.columns(3)
with c1.container(border=True):
    temp_now = at_time(primary, "temp", ref)
    wind_now = at_time(primary, "wind", ref)
    st.metric(f"{ref_label} · {primary}",
              f"{temp_now:.1f} {TEMP_UNIT}" if temp_now is not None else "–",
              help="Interpolated between the 6-hourly forecast steps")
    st.caption(f"Wind {wind_now:.0f} {WIND_UNIT}" if wind_now is not None else " ")
with c2.container(border=True):
    if not win.empty:
        st.metric(f"Next 24 hours · {primary}",
                  f"{win['temp'].min():.0f} – {win['temp'].max():.0f} {TEMP_UNIT}")
        st.caption(f"Rain {win_rain['rain'].sum():.1f} mm · "
                   f"max wind {win['wind'].max():.0f} {WIND_UNIT}")
    else:
        st.metric("Next 24 hours", "–")
        st.caption("Forecast does not cover the next 24 hours")
with c3.container(border=True):
    if len(shown) == 2:
        both = df.pivot_table(index="valid_time", columns="model", values="temp").dropna()
        diff = (both["GFS"] - both["ICON"]).abs()
        st.metric("Model spread · temperature", f"± {diff.mean():.1f} {TEMP_UNIT}",
                  help="Mean absolute difference between GFS and ICON at the same times")
        st.caption(f"Largest gap {diff.max():.1f} {TEMP_UNIT} "
                   f"on {both.index[diff.argmax()].tz_convert(tz):%a %d, %H:%M}")
    else:
        st.metric("Model spread", "–")
        st.caption("Select both GFS and ICON to compare")

# ------------------------------------------------------------ daily cards ---
d1, d2 = st.columns([3, 1], vertical_alignment="bottom")
d1.subheader("Daily outlook")
outlook_model = d2.segmented_control("Outlook model", shown, default=primary,
                                     label_visibility="collapsed") or primary
dm = df[df["model"] == outlook_model].copy()
dm["day"] = dm["t_local"].dt.normalize()
dm["rain_day"] = (dm["t_local"] - pd.Timedelta(minutes=1)).dt.normalize()  # window end
daily = dm.groupby("day").agg(tmin=("temp", "min"), tmax=("temp", "max"),
                              wind=("wind", "max"), n=("temp", "count"))
daily["rain"] = dm.groupby("rain_day")["rain"].sum(min_count=1).reindex(daily.index)
daily = daily[daily["n"] >= 2]
today = now_local.normalize()
cards = []
for day, r in daily.iterrows():
    rain = 0.0 if pd.isna(r["rain"]) else r["rain"]
    icon, desc = day_icon(rain, r["tmax"], r["wind"], WIND_UNIT)
    name = "Today" if day == today else ("Tomorrow" if day == today + pd.Timedelta(days=1)
                                         else day.strftime("%a"))
    cards.append(
        f"<div class='day{' today' if day == today else ''}' title='{html.escape(desc)}'>"
        f"<div class='name'>{name}</div><div class='date'>{day:%d %b}</div>"
        f"<div class='icon'>{icon}</div><div class='desc'>{desc}</div>"
        f"<div class='temps'><b>{r['tmax']:.0f}°</b><span class='lo'>{r['tmin']:.0f}°</span></div>"
        f"<div class='meta'>💧 {rain:.1f} mm<br>💨 {r['wind']:.0f} {WIND_UNIT}</div></div>")
st.markdown(f"<div class='days'>{''.join(cards)}</div>", unsafe_allow_html=True)
st.caption(f"From {outlook_model} 6-hourly steps in local time: high/low of the steps, "
           "rain summed per day, strongest wind.")

# ----------------------------------------------------------------- charts ---
st.subheader("Hourly detail")
st.markdown(legend_html(shown, color_of, runs_of, t), unsafe_allow_html=True)
tab_t, tab_w, tab_r = st.tabs(["🌡️ Temperature", "💨 Wind", "💧 Rain"])
with tab_t:
    render(line_chart(df, "temp", TEMP_UNIT, shown, colors, t, domain, now_str))
with tab_w:
    render(line_chart(df, "wind", WIND_UNIT, shown, colors, t, domain, now_str))
with tab_r:
    render(rain_chart(df, shown, colors, t, domain, now_str))
    st.caption("Each bar is the rain total of the 6 hours before its right edge.")

with st.expander("Data table"):
    table = pd.DataFrame({
        "Local time": df["t_local"], "Model": df["model"], "Run (UTC)": df["run"],
        "Lead (h)": df["lead_hours"], f"Temp ({TEMP_UNIT})": df["temp"].round(1),
        f"Wind ({WIND_UNIT})": df["wind"].round(1), "Rain 6 h (mm)": df["rain"].round(1),
    }).sort_values(["Local time", "Model"])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Local time": st.column_config.DatetimeColumn(format="ddd D MMM, HH:mm")})
    st.download_button("Download CSV", table.to_csv(index=False).encode(),
                       file_name=f"forecast_{sid}.csv", mime="text/csv",
                       icon=":material/download:")
