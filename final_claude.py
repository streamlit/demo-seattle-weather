import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import re
from datetime import timedelta
from pathlib import Path


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          DATA FILE PATHS                                    ║
# ║                                                                             ║
# ║  Paths are relative to the repo root (where wind_dashboard.py lives).       ║
# ║  Put your .txt files in a /data subfolder, or change the paths below.       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

LIDAR_FILE = Path("/workspaces/WRA-Dashboard-Trial-/Filtered_Dumaguete_Exported_LiDAR.txt")
MET_FILE   = Path("/workspaces/WRA-Dashboard-Trial-/wind_data_mast_6months.txt")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        HEIGHT CONFIGURATION                                 ║
# ║                                                                             ║
# ║  These lists are populated AUTOMATICALLY by the data loader below.          ║
# ║  They reflect only directly measured sensor heights — no extrapolation.     ║
# ║                                                                             ║
# ║  KPI heights are auto-selected by picking the closest standard hub height   ║
# ║  that actually exists in the data (preference order shown in _pick_kpi).    ║
# ║                                                                             ║
# ║  Column naming convention in the DataFrame:                                 ║
# ║        ws_<H>m   — wind speed (m/s) at height H                            ║
# ║        wd_<H>m   — wind direction (°) at height H                          ║
# ║        temp_<H>m — temperature (°C) at height H                            ║
# ║        pres_<H>m — pressure (hPa) at height H                              ║
# ║                                                                             ║
# ║  Measured heights in the current data files:                                ║
# ║                                                                             ║
# ║  LiDAR                                                                      ║
# ║    WS / WD  : 59, 79, 99, 109, 115, 119, 122, 129, 135, 139,               ║
# ║               149, 159, 169, 179, 189, 199, 209, 219, 229, 239 m           ║
# ║    Temp     : 10 m                                                          ║
# ║    Pressure : 10 m                                                          ║
# ║                                                                             ║
# ║  Met Mast                                                                   ║
# ║    WS       : 59, 79, 99, 120 m  (combined channels)                       ║
# ║    WD       : 95, 115 m                                                     ║
# ║    Temp     : 12, 114 m                                                     ║
# ║    Pressure : none (sensor NaN in current dataset)                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Populated by load_all_data() — do not edit manually
LIDAR_WS_HEIGHTS      = []
LIDAR_WS_KPI_HEIGHT   = None
LIDAR_WD_HEIGHTS      = []
LIDAR_WD_KPI_HEIGHT   = None
LIDAR_TEMP_HEIGHTS    = []
LIDAR_TEMP_KPI_HEIGHT = None
LIDAR_PRES_HEIGHTS    = []
LIDAR_PRES_KPI_HEIGHT = None

MET_WS_HEIGHTS        = []
MET_WS_KPI_HEIGHT     = None
MET_WD_HEIGHTS        = []
MET_WD_KPI_HEIGHT     = None
MET_TEMP_HEIGHTS      = []
MET_TEMP_KPI_HEIGHT   = None
MET_PRES_HEIGHTS      = []
MET_PRES_KPI_HEIGHT   = None


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     DATA AVAILABILITY  (manual input)                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

DA_THIS_WEEK     = 92.0
DA_LAST_WEEK     = 88.5
DA_YTD_THIS_WEEK = 95.3
DA_YTD_LAST_WEEK = 95.1


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        COLOUR PALETTE                                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

HEIGHT_COLORS = [
    "#0284c7", "#7c3aed", "#16a34a", "#d97706",
    "#dc2626", "#0891b2", "#9333ea", "#059669",
]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     PREPROCESSING HELPERS                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def _read_windographer(filepath: Path) -> pd.DataFrame:
    """Read a Windographer .txt export, skipping the metadata header block."""
    if not filepath.exists():
        raise FileNotFoundError(
            f"Data file not found: {filepath}\n"
            f"Make sure it is committed to the repo under: {filepath}"
        )
    with open(filepath, "r", encoding="utf-8-sig") as fh:
        lines = fh.readlines()
    header_idx = next(
        (i for i, ln in enumerate(lines) if ln.strip().startswith("Timestamp")),
        None,
    )
    if header_idx is None:
        raise ValueError(f"Could not locate 'Timestamp' header in {filepath}")
    df = pd.read_csv(
        filepath, sep="\t", skiprows=header_idx,
        na_values=["", " "], low_memory=False,
    )
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    return df.dropna(subset=["Timestamp"]).sort_values("Timestamp").reset_index(drop=True)


def _parse_height(col: str):
    m = re.search(r"(\d+)m", col)
    return int(m.group(1)) if m else None


def _resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """
    Resample sub-hourly data to hourly means.
    Wind direction columns use circular averaging to avoid the 359°/1° wrap issue.
    """
    df = df.set_index("datetime")
    wd_cols = [c for c in df.columns if c.startswith("wd_")]
    other   = [c for c in df.columns if c != "year" and c not in wd_cols]
    hourly  = df[other].resample("h").mean()
    for col in wd_cols:
        rad        = np.deg2rad(df[col])
        sin_h      = np.sin(rad).resample("h").mean()
        cos_h      = np.cos(rad).resample("h").mean()
        hourly[col] = np.rad2deg(np.arctan2(sin_h, cos_h)) % 360
    hourly["year"] = hourly.index.year
    return hourly.reset_index().rename(columns={"index": "datetime"})


def _pick_kpi(heights: list, preferred: list):
    """Return first preferred height that exists in heights, else pick the median."""
    for h in preferred:
        if h in heights:
            return h
    return heights[len(heights) // 2] if heights else None


def _process_lidar(filepath: Path) -> tuple[pd.DataFrame, dict]:
    """Parse LiDAR export. Maps only directly measured sensor channels."""
    raw     = _read_windographer(filepath)
    out     = pd.DataFrame()
    out["datetime"] = raw["Timestamp"]
    out["year"]     = raw["Timestamp"].dt.year
    heights = {"ws": [], "wd": [], "temp": [], "pres": []}

    for col in raw.columns:
        if re.fullmatch(r"Spd \d+m \[m/s\]", col):
            h = _parse_height(col)
            out[f"ws_{h}m"] = pd.to_numeric(raw[col], errors="coerce")
            heights["ws"].append(h)
        elif re.fullmatch(r"Dir \d+m \[°\]", col):
            h = _parse_height(col)
            out[f"wd_{h}m"] = pd.to_numeric(raw[col], errors="coerce") % 360
            heights["wd"].append(h)
        elif re.fullmatch(r"Tmp \d+m \[°C\]", col):
            h = _parse_height(col)
            out[f"temp_{h}m"] = pd.to_numeric(raw[col], errors="coerce")
            heights["temp"].append(h)
        elif re.fullmatch(r"Pres \d+m \[hPa\]", col):
            h      = _parse_height(col)
            series = pd.to_numeric(raw[col], errors="coerce")
            out[f"pres_{h}m"] = series
            heights["pres"].append(h)

    for k in heights:
        heights[k] = sorted(set(heights[k]))

    out = _resample_hourly(out)
    return out, heights


def _process_met(filepath: Path) -> tuple[pd.DataFrame, dict]:
    """Parse Met Mast export. Maps only directly measured sensor channels."""
    raw     = _read_windographer(filepath)
    out     = pd.DataFrame()
    out["datetime"] = raw["Timestamp"]
    out["year"]     = raw["Timestamp"].dt.year
    heights = {"ws": [], "wd": [], "temp": [], "pres": []}

    # Wind speed — prefer 'cmb' over 'N' at same height
    ws_candidates = {}
    for col in raw.columns:
        if not ("[m/s]" in col and "SD" not in col and "Max" not in col):
            continue
        if not re.match(r"Spd \d+m", col):
            continue
        h      = _parse_height(col)
        is_cmb = "cmb" in col.lower()
        if h is None:
            continue
        if h not in ws_candidates or (is_cmb and not ws_candidates[h][1]):
            ws_candidates[h] = (col, is_cmb)
    for h, (col, _) in sorted(ws_candidates.items()):
        out[f"ws_{h}m"] = pd.to_numeric(raw[col], errors="coerce")
        heights["ws"].append(h)

    # Wind direction
    for col in raw.columns:
        if re.match(r"Dir \d+m", col) and "[°]" in col and "SD" not in col:
            h = _parse_height(col)
            if h is None:
                continue
            out[f"wd_{h}m"] = pd.to_numeric(raw[col], errors="coerce") % 360
            heights["wd"].append(h)

    # Temperature
    for col in raw.columns:
        if re.fullmatch(r"Tmp \d+m \[°C\]", col):
            h = _parse_height(col)
            out[f"temp_{h}m"] = pd.to_numeric(raw[col], errors="coerce")
            heights["temp"].append(h)

    # Pressure — skip fully-NaN columns
    for col in raw.columns:
        if re.fullmatch(r"Pres \d+m \[hPa\]", col):
            h      = _parse_height(col)
            series = pd.to_numeric(raw[col], errors="coerce")
            if series.notna().sum() == 0:
                continue
            out[f"pres_{h}m"] = series
            heights["pres"].append(h)

    for k in heights:
        heights[k] = sorted(set(heights[k]))

    out = _resample_hourly(out)
    return out, heights


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          DATA LOADER                                        ║
# ║                                                                             ║
# ║  @st.cache_data means this function runs ONCE per cold start, then the      ║
# ║  result is held in memory for the lifetime of the Streamlit session.        ║
# ║  Every UI interaction reuses the cached DataFrames — files are not re-read. ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@st.cache_data
def load_all_data():
    """
    Read and preprocess both source files.
    Returns (all_data dict, lidar_heights dict, met_heights dict).
    """
    lidar_df, lidar_h = _process_lidar(LIDAR_FILE)
    met_df,   met_h   = _process_met(MET_FILE)
    return {"lidar": lidar_df, "met": met_df}, lidar_h, met_h


# ── Load data and populate HEIGHT CONFIGURATION globals ───────────────────────
ALL_DATA, _lidar_h, _met_h = load_all_data()

LIDAR_WS_HEIGHTS      = _lidar_h["ws"]
LIDAR_WS_KPI_HEIGHT   = _pick_kpi(_lidar_h["ws"],   [122])
LIDAR_WD_HEIGHTS      = _lidar_h["wd"]
LIDAR_WD_KPI_HEIGHT   = _pick_kpi(_lidar_h["wd"],   [122])
LIDAR_TEMP_HEIGHTS    = _lidar_h["temp"]
LIDAR_TEMP_KPI_HEIGHT = _pick_kpi(_lidar_h["temp"], [10, 2])
LIDAR_PRES_HEIGHTS    = _lidar_h["pres"]
LIDAR_PRES_KPI_HEIGHT = _pick_kpi(_lidar_h["pres"], [10, 2])

MET_WS_HEIGHTS        = _met_h["ws"]
MET_WS_KPI_HEIGHT     = _pick_kpi(_met_h["ws"],   [120])
MET_WD_HEIGHTS        = _met_h["wd"]
MET_WD_KPI_HEIGHT     = _pick_kpi(_met_h["wd"],   [115])
MET_TEMP_HEIGHTS      = _met_h["temp"]
MET_TEMP_KPI_HEIGHT   = _pick_kpi(_met_h["temp"], [114])
MET_PRES_HEIGHTS      = _met_h["pres"]
MET_PRES_KPI_HEIGHT   = _pick_kpi(_met_h["pres"], [114, 10, 2])


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               DYNAMIC REFERENCE WEEK (Mon–Sun)                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_monday_of(dt: pd.Timestamp) -> pd.Timestamp:
    return (dt - timedelta(days=dt.weekday())).normalize()


def derive_ref_week(df: pd.DataFrame) -> dict:
    if df.empty:
        monday = get_monday_of(pd.Timestamp.now())
        sunday = monday + timedelta(days=6, hours=23, minutes=59, seconds=59)
        pm     = monday - timedelta(days=7)
        ps     = pm    + timedelta(days=6, hours=23, minutes=59, seconds=59)
        return dict(wk_start=monday, wk_end=sunday, pwk_start=pm, pwk_end=ps,
                    latest_dt=monday, is_partial=False,
                    wk_label=f"{monday.strftime('%a %d %b')} – {sunday.strftime('%a %d %b %Y')}",
                    pwk_label=f"{pm.strftime('%d %b')} – {ps.strftime('%d %b')}")
    latest_dt = df["datetime"].max()
    wk_start  = get_monday_of(latest_dt)
    wk_end    = wk_start + timedelta(days=6, hours=23, minutes=59, seconds=59)
    pwk_start = wk_start - timedelta(days=7)
    pwk_end   = wk_start - timedelta(seconds=1)
    days_present = df[(df["datetime"] >= wk_start) &
                      (df["datetime"] <= wk_end)]["datetime"].dt.date.nunique()
    return dict(
        wk_start=wk_start, wk_end=wk_end,
        pwk_start=pwk_start, pwk_end=pwk_end,
        latest_dt=latest_dt, is_partial=(days_present < 7),
        wk_label=f"{wk_start.strftime('%a %d %b')} – {wk_end.strftime('%a %d %b %Y')}",
        pwk_label=f"{pwk_start.strftime('%d %b')} – {pwk_end.strftime('%d %b')}",
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       PAGE CONFIG & CSS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.set_page_config(page_title="Tanjay Measurement Devices Dashboard", page_icon="🌬️", layout="wide")

st.markdown("""
<style>
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background-color: #f1f5f9 !important; }
  [data-testid="stSidebar"] {
      background-color: #ffffff !important; border-right: 1px solid #e2e8f0; }
  h1, h2, h3, h4 { color: #0f172a !important; }

  .kpi-card {
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
      padding: 20px 22px 16px; position: relative; overflow: hidden;
      box-shadow: 0 1px 4px rgba(0,0,0,.06); }
  .kpi-top-bar { position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 14px 14px 0 0; }

  .kpi-badge {
      display: inline-block; font-size: 9px; font-weight: 700; letter-spacing: .6px;
      text-transform: uppercase; padding: 2px 7px; border-radius: 4px;
      margin-bottom: 5px; margin-right: 3px; }
  .badge-week    { background: rgba(2,132,199,.1);   color: #0284c7; }
  .badge-scope   { background: rgba(124,58,237,.1);  color: #7c3aed; }
  .badge-height  { background: rgba(22,163,74,.1);   color: #16a34a; }
  .badge-partial { background: rgba(217,119,6,.12);  color: #d97706; }

  .kpi-label { font-size: 11px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: #64748b; margin-bottom: 8px; }
  .kpi-value { font-size: 34px; font-weight: 800; color: #0f172a; letter-spacing: -1px; }
  .kpi-unit  { font-size: 14px; color: #94a3b8; font-weight: 500; margin-left: 4px; }
  .kpi-delta-pos { color: #16a34a; font-size: 13px; font-weight: 700; background: rgba(22,163,74,.1);  padding: 3px 8px; border-radius: 6px; }
  .kpi-delta-neg { color: #dc2626; font-size: 13px; font-weight: 700; background: rgba(220,38,38,.1);  padding: 3px 8px; border-radius: 6px; }
  .kpi-sub   { font-size: 11px; color: #94a3b8; margin-top: 5px; }

  .kpi-minmax { display: flex; gap: 8px; margin-top: 10px; padding-top: 10px; border-top: 1px solid #e2e8f0; }
  .kpi-stat   { flex: 1; text-align: center; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 6px 4px; }
  .kpi-stat-lbl { font-size: 9px; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; margin-bottom: 2px; }
  .kpi-stat-max { font-size: 14px; font-weight: 700; color: #dc2626; }
  .kpi-stat-min { font-size: 14px; font-weight: 700; color: #16a34a; }

  .stMultiSelect [data-baseweb="tag"] { background-color: #0284c7 !important; color: white !important; border-radius: 20px !important; }
  .section-header { font-size: 15px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }

  .avail-section { margin-top: 10px; padding-top: 10px; border-top: 1px solid #e2e8f0; }
  .avail-row {
      display: flex; align-items: center; justify-content: space-between;
      padding: 6px 0; border-bottom: 1px solid #f1f5f9; }
  .avail-row:last-child { border-bottom: none; }
  .avail-label { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: .8px; color: #94a3b8; }
  .avail-right { display: flex; align-items: center; gap: 8px; }
  .avail-pct { font-size: 20px; font-weight: 800; color: #0f172a; letter-spacing: -0.5px; font-family: inherit; }
  .avail-bar-wrap { width: 80px; height: 6px; background: #e2e8f0; border-radius: 3px; overflow: hidden; margin-top: 3px; }
  .avail-bar-fill { height: 100%; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              SIDEBAR                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    data_source = st.radio("**Data Source**", ["LiDAR", "Met Mast"], index=0)
    src_key     = "lidar" if data_source == "LiDAR" else "met"

    if src_key == "lidar":
        ws_heights   = LIDAR_WS_HEIGHTS;   ws_kpi_h   = LIDAR_WS_KPI_HEIGHT
        wd_heights   = LIDAR_WD_HEIGHTS;   wd_kpi_h   = LIDAR_WD_KPI_HEIGHT
        temp_heights = LIDAR_TEMP_HEIGHTS; temp_kpi_h = LIDAR_TEMP_KPI_HEIGHT
        pres_heights = LIDAR_PRES_HEIGHTS; pres_kpi_h = LIDAR_PRES_KPI_HEIGHT
    else:
        ws_heights   = MET_WS_HEIGHTS;   ws_kpi_h   = MET_WS_KPI_HEIGHT
        wd_heights   = MET_WD_HEIGHTS;   wd_kpi_h   = MET_WD_KPI_HEIGHT
        temp_heights = MET_TEMP_HEIGHTS; temp_kpi_h = MET_TEMP_KPI_HEIGHT
        pres_heights = MET_PRES_HEIGHTS; pres_kpi_h = MET_PRES_KPI_HEIGHT

    ws_kpi_col   = f"ws_{ws_kpi_h}m"
    wd_kpi_col   = f"wd_{wd_kpi_h}m"
    temp_kpi_col = f"temp_{temp_kpi_h}m"
    pres_kpi_col = f"pres_{pres_kpi_h}m" if pres_kpi_h is not None else None

    st.markdown("---")

    st.markdown("**Year Filter**")
    st.caption("Affects YTD Wind Speed, Temp & Pressure KPIs · Time Series · Wind Rose.")
    year_options   = sorted(ALL_DATA[src_key]["year"].dropna().unique().astype(int).tolist())
    selected_years = st.multiselect(
        "Select years (empty = All Years)",
        options=year_options, default=[], placeholder="All Years",
    )
    active_years = selected_years if selected_years else year_options
    scope_label  = "All Years" if not selected_years else " & ".join(str(y) for y in sorted(selected_years))
    st.info(f"📅 Scope: **{scope_label}**")

    st.markdown("---")

    st.markdown("**KPI Reference Heights**")
    st.caption(f"Wind Speed:      **{ws_kpi_h} m**")
    st.caption(f"Wind Direction:  **{wd_kpi_h} m** (wind rose)")
    st.caption(f"Temperature:     **{temp_kpi_h} m**")
    st.caption(f"Pressure:        **{pres_kpi_h} m**" if pres_kpi_h else "Pressure:        **N/A** (no sensor data)")
    st.markdown("**Time Series Heights (Wind Speed)**")
    st.caption(", ".join(f"{h} m" for h in ws_heights))

    st.markdown("---")
    st.caption(
        "ℹ️ *This Week* KPI is derived from the **latest data timestamp** "
        "and always spans **Monday → Sunday**."
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         DATA SLICING                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

full_df = ALL_DATA[src_key]
filt_df = full_df[full_df["year"].isin(active_years)].copy()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               DYNAMIC REFERENCE WEEK                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

ref        = derive_ref_week(full_df)
wk_start   = ref["wk_start"];  wk_end    = ref["wk_end"]
pwk_start  = ref["pwk_start"]; pwk_end   = ref["pwk_end"]
is_partial = ref["is_partial"]
wk_label   = ref["wk_label"];  pwk_label = ref["pwk_label"]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              HEADER                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

partial_note = " · ⚠ Partial week" if is_partial else ""
st.markdown(f"""
<h1 style='margin-bottom:4px;'>🌬️ Tanjay Wind Measurement Device Dashboard</h1>
<p style='color:#64748b; margin-bottom:24px; font-size:14px;'>
  Source: <b style='color:#0284c7'>{data_source}</b>
  &nbsp;·&nbsp; Scope: <b style='color:#7c3aed'>{scope_label}</b>
  &nbsp;·&nbsp; This week: <b style='color:#0284c7'>{wk_label}{partial_note}</b>
</p>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        KPI HELPERS                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def pct_diff(a, b):
    return (a - b) / b * 100 if b != 0 else 0.0

def delta_html(val):
    arrow = "▲" if val >= 0 else "▼"
    cls   = "kpi-delta-pos" if val >= 0 else "kpi-delta-neg"
    return f'<span class="{cls}">{arrow} {abs(val):.1f}%</span>'

def avail_card_html(cur_week_pct, last_week_pct, ytd_pct, ytd_last_week_pct, wk_label, pwk_label):
    def row_delta_html(current, previous):
        diff  = current - previous
        arrow = "▲" if diff >= 0 else "▼"
        cls   = "kpi-delta-pos" if diff >= 0 else "kpi-delta-neg"
        return f'<span class="{cls}" style="font-size:11px;padding:2px 6px;">{arrow} {abs(diff):.1f} pp</span>'
    def bar_color(pct):
        if pct >= 90: return "#16a34a"
        if pct >= 70: return "#d97706"
        return "#dc2626"
    cw_delta  = row_delta_html(cur_week_pct, last_week_pct)
    ytd_delta = row_delta_html(ytd_pct, ytd_last_week_pct)
    cw_color  = bar_color(cur_week_pct)
    ytd_color = bar_color(ytd_pct)
    return (
        '<div class="kpi-card">'
        '<div class="kpi-top-bar" style="background:linear-gradient(90deg,#06b6d4,#10b981)"></div>'
        '<span class="kpi-badge badge-week">Manual Input</span>'
        '<div class="kpi-label">Data Availability</div>'
        '<div class="avail-section">'
        '<div class="avail-row">'
          '<div>'
            '<div class="avail-label">This Week</div>'
            f'<div style="font-size:9px;color:#94a3b8;margin-top:1px">{wk_label}</div>'
            '<div class="avail-bar-wrap" style="margin-top:5px">'
              f'<div class="avail-bar-fill" style="width:{cur_week_pct}%;background:{cw_color}"></div>'
            '</div>'
          '</div>'
          '<div class="avail-right">'
            '<div style="text-align:right">'
              f'<span class="avail-pct" style="color:{cw_color}">{cur_week_pct:.1f}'
              '<span style="font-size:14px;color:#94a3b8;font-weight:500">%</span></span>'
              f'<div style="margin-top:3px">{cw_delta}</div>'
              f'<div style="font-size:9px;color:#94a3b8;margin-top:2px">vs last week ({last_week_pct:.1f}%)</div>'
            '</div>'
          '</div>'
        '</div>'
        '<div class="avail-row" style="margin-top:6px">'
          '<div>'
            '<div class="avail-label">YTD</div>'
            '<div style="font-size:9px;color:#94a3b8;margin-top:1px">Year-to-date</div>'
            '<div class="avail-bar-wrap" style="margin-top:5px">'
              f'<div class="avail-bar-fill" style="width:{ytd_pct}%;background:{ytd_color}"></div>'
            '</div>'
          '</div>'
          '<div class="avail-right">'
            '<div style="text-align:right">'
              f'<span class="avail-pct" style="color:{ytd_color}">{ytd_pct:.1f}'
              '<span style="font-size:14px;color:#94a3b8;font-weight:500">%</span></span>'
              f'<div style="margin-top:3px">{ytd_delta}</div>'
              f'<div style="font-size:9px;color:#94a3b8;margin-top:2px">vs last week YTD ({ytd_last_week_pct:.1f}%)</div>'
            '</div>'
          '</div>'
        '</div>'
        '</div>'
        '</div>'
    )

def kpi_card_html(top_color, badges, label, value, unit, delta_val, sub, max_val, min_val):
    badge_html = " ".join(f'<span class="kpi-badge {c}">{t}</span>' for t, c in badges)
    return f"""
    <div class="kpi-card">
      <div class="kpi-top-bar" style="background:{top_color}"></div>
      {badge_html}
      <div class="kpi-label">{label}</div>
      <div style="margin-bottom:8px">
        <span class="kpi-value">{value}</span><span class="kpi-unit">{unit}</span>
      </div>
      {delta_html(delta_val)}
      <div class="kpi-sub">{sub}</div>
      <div class="kpi-minmax">
        <div class="kpi-stat">
          <div class="kpi-stat-lbl">▲ Max</div>
          <div class="kpi-stat-max">{max_val} <span style="font-size:10px;color:#94a3b8">{unit}</span></div>
        </div>
        <div class="kpi-stat">
          <div class="kpi-stat-lbl">▼ Min</div>
          <div class="kpi-stat-min">{min_val} <span style="font-size:10px;color:#94a3b8">{unit}</span></div>
        </div>
      </div>
    </div>"""


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        KPI COMPUTATIONS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

cur_week  = full_df[(full_df["datetime"] >= wk_start) & (full_df["datetime"] <= wk_end)]
prev_week = full_df[(full_df["datetime"] >= pwk_start) & (full_df["datetime"] <= pwk_end)]
wk_ws     = cur_week[ws_kpi_col]
pwk_ws    = prev_week[ws_kpi_col]

filt_prev    = filt_df[filt_df["datetime"] <= pwk_end]
ytd_ws       = filt_df[ws_kpi_col];   ytd_ws_prev  = filt_prev[ws_kpi_col]
scope_temp   = filt_df[temp_kpi_col]; scope_temp_p = filt_prev[temp_kpi_col]
scope_pres   = filt_df[pres_kpi_col]   if pres_kpi_col else pd.Series(dtype=float)
scope_pres_p = filt_prev[pres_kpi_col] if pres_kpi_col else pd.Series(dtype=float)

card1_badges = [
    (f"{wk_start.strftime('%d %b')}–{wk_end.strftime('%d %b')}", "badge-week"),
    (f"{ws_kpi_h} m", "badge-height"),
]
if is_partial:
    card1_badges.append(("⚠ Partial Week", "badge-partial"))

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#38bdf8,#6366f1)",
        badges=card1_badges,
        label="This Week's Avg Wind Speed",
        value=f"{wk_ws.mean():.2f}" if len(wk_ws) else "—", unit="m/s",
        delta_val=pct_diff(wk_ws.mean(), pwk_ws.mean()) if len(pwk_ws) else 0,
        sub=f"vs prev week ({pwk_label}) · {ws_kpi_h} m",
        max_val=f"{wk_ws.max():.2f}" if len(wk_ws) else "—",
        min_val=f"{wk_ws.min():.2f}" if len(wk_ws) else "—",
    ), unsafe_allow_html=True)

with c2:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#4ade80,#0ea5e9)",
        badges=[(scope_label, "badge-scope"), (f"{ws_kpi_h} m", "badge-height")],
        label="YTD Avg Wind Speed",
        value=f"{ytd_ws.mean():.2f}", unit="m/s",
        delta_val=pct_diff(ytd_ws.mean(), ytd_ws_prev.mean()) if len(ytd_ws_prev) else 0,
        sub=f"all measurements in scope · {ws_kpi_h} m",
        max_val=f"{ytd_ws.max():.2f}", min_val=f"{ytd_ws.min():.2f}",
    ), unsafe_allow_html=True)

with c3:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#fbbf24,#f97316)",
        badges=[(scope_label, "badge-scope"), (f"{temp_kpi_h} m", "badge-height")],
        label="Avg Temperature",
        value=f"{scope_temp.mean():.1f}", unit="°C",
        delta_val=pct_diff(scope_temp.mean(), scope_temp_p.mean()) if len(scope_temp_p) else 0,
        sub=f"all measurements in scope · {temp_kpi_h} m",
        max_val=f"{scope_temp.max():.1f}", min_val=f"{scope_temp.min():.1f}",
    ), unsafe_allow_html=True)

with c4:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#a78bfa,#ec4899)",
        badges=[(scope_label, "badge-scope"), (f"{pres_kpi_h} m", "badge-height")] if pres_kpi_h else [(scope_label, "badge-scope"), ("No sensor", "badge-partial")],
        label="Avg Pressure",
        value=f"{scope_pres.mean():.1f}" if len(scope_pres) and scope_pres.notna().any() else "N/A", unit="hPa",
        delta_val=pct_diff(scope_pres.mean(), scope_pres_p.mean()) if len(scope_pres_p) and scope_pres_p.notna().any() else 0,
        sub=f"all measurements in scope · {pres_kpi_h} m" if pres_kpi_h else "No pressure sensor data available",
        max_val=f"{scope_pres.max():.1f}" if len(scope_pres) and scope_pres.notna().any() else "—",
        min_val=f"{scope_pres.min():.1f}" if len(scope_pres) and scope_pres.notna().any() else "—",
    ), unsafe_allow_html=True)

with c5:
    st.markdown(avail_card_html(
        cur_week_pct      = DA_THIS_WEEK,
        last_week_pct     = DA_LAST_WEEK,
        ytd_pct           = DA_YTD_THIS_WEEK,
        ytd_last_week_pct = DA_YTD_LAST_WEEK,
        wk_label          = wk_label,
        pwk_label         = pwk_label,
    ), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("---")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║          WIND SPEED TIME SERIES — MULTI-HEIGHT                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown(
    f'<div class="section-header">📈 Wind Speed Time Series — 7-Day Rolling Average'
    f' &nbsp;<span style="font-size:12px;color:#7c3aed;background:rgba(124,58,237,.08);'
    f'border:1px solid rgba(124,58,237,.2);padding:3px 10px;border-radius:6px">'
    f'{scope_label}</span></div>',
    unsafe_allow_html=True,
)

fig_ts = go.Figure()
for i, h in enumerate(ws_heights):
    col_name = f"ws_{h}m"
    color    = HEIGHT_COLORS[i % len(HEIGHT_COLORS)]
    is_kpi   = (h == ws_kpi_h)
    daily = (
        filt_df.set_index("datetime")[col_name]
        .resample("D").mean()
        .reset_index()
        .rename(columns={"datetime": "date", col_name: "ws"})
    )
    # Require at least 4 of the 7 days to have valid data before drawing a point.
    # This prevents flat lines across long NaN gaps (e.g. offline sensors).
    daily["rolling7"] = daily["ws"].rolling(7, min_periods=4).mean()
    fig_ts.add_trace(go.Scatter(
        x=daily["date"], y=daily["rolling7"].round(2),
        mode="lines", name=f"{h} m",
        line=dict(color=color, width=2.5 if is_kpi else 1.5),
        opacity=1.0 if is_kpi else 0.65,
        connectgaps=False,
        legendgroup=f"h{h}", showlegend=True,
    ))

fig_ts.add_annotation(
    text=f"▲ KPI height: {ws_kpi_h} m  ·  7-day rolling average",
    xref="paper", yref="paper", x=0.01, y=0.97, showarrow=False,
    font=dict(size=11, color="#16a34a"),
    bgcolor="rgba(22,163,74,.08)", bordercolor="#16a34a", borderwidth=1, borderpad=4,
)
fig_ts.update_layout(
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff", font=dict(color="#64748b"),
    xaxis=dict(showgrid=True, gridcolor="#e2e8f0", title="Date", title_font_color="#94a3b8"),
    yaxis=dict(showgrid=True, gridcolor="#e2e8f0", title="Wind Speed (m/s)", title_font_color="#94a3b8"),
    legend=dict(bgcolor="rgba(255,255,255,.95)", bordercolor="#e2e8f0", borderwidth=1,
                font=dict(color="#64748b", size=11), tracegroupgap=2),
    margin=dict(l=40, r=20, t=40, b=40), height=420, hovermode="x unified",
)
st.plotly_chart(fig_ts, use_container_width=True)
st.markdown("---")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║          WIND ROSE                                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown(
    f'<div class="section-header">🌹 Wind Rose'
    f' — WD @ {wd_kpi_h} m · WS @ {ws_kpi_h} m'
    f' &nbsp;<span style="font-size:12px;color:#7c3aed;background:rgba(124,58,237,.08);'
    f'border:1px solid rgba(124,58,237,.2);padding:3px 10px;border-radius:6px">'
    f'{scope_label}</span></div>',
    unsafe_allow_html=True,
)

wr_df = filt_df[[wd_kpi_col, ws_kpi_col]].copy()
wr_df.columns = ["wd", "ws"]

bins_dir   = np.arange(0, 361, 22.5)
labels_dir = [f"{int(b)}°" for b in bins_dir[:-1]]
wr_df["dir_bin"] = pd.cut(wr_df["wd"], bins=bins_dir, labels=labels_dir, right=False)

speed_bins   = [0, 3, 6, 9, 12, 50]
speed_labels = ["0–3 m/s", "3–6 m/s", "6–9 m/s", "9–12 m/s", ">12 m/s"]
wr_df["spd_bin"] = pd.cut(wr_df["ws"], bins=speed_bins, labels=speed_labels)

rose_colors = ["#93c5fd", "#3b82f6", "#fbbf24", "#f97316", "#ef4444"]

fig_wr = go.Figure()
for spd_label, color in zip(speed_labels, rose_colors):
    subset = wr_df[wr_df["spd_bin"] == spd_label]
    freq   = subset.groupby("dir_bin", observed=True).size().reset_index(name="count")
    freq["pct"] = freq["count"] / max(len(wr_df), 1) * 100
    freq = pd.DataFrame({"dir_bin": labels_dir}).merge(freq, on="dir_bin", how="left").fillna(0)
    fig_wr.add_trace(go.Barpolar(
        r=freq["pct"], theta=freq["dir_bin"],
        name=spd_label, marker_color=color, opacity=0.88,
    ))

fig_wr.update_layout(
    paper_bgcolor="#ffffff",
    polar=dict(
        bgcolor="#f8fafc",
        radialaxis=dict(showticklabels=True, ticksuffix="%",
                        gridcolor="#e2e8f0", tickfont=dict(color="#94a3b8", size=10)),
        angularaxis=dict(direction="clockwise", tickfont=dict(color="#0f172a", size=11),
                         gridcolor="#e2e8f0"),
    ),
    legend=dict(bgcolor="rgba(255,255,255,.9)", font=dict(color="#64748b")),
    margin=dict(l=60, r=60, t=50, b=60), height=500,
    title=dict(
        text=f"Wind Rose — {data_source} · WD @ {wd_kpi_h} m · WS @ {ws_kpi_h} m · {scope_label}",
        font=dict(color="#0f172a", size=14), x=0.5,
    ),
)
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    st.plotly_chart(fig_wr, use_container_width=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              FOOTER                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown("""
<hr style='border-color:#e2e8f0; margin-top:32px;'>
<p style='color:#94a3b8; text-align:center; font-size:12px;'>
  Wind Resource Assessment Dashboard · Dumaguete LiDAR & Met Mast Data
</p>
""", unsafe_allow_html=True)