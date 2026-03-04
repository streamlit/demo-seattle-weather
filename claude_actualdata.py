import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        HEIGHT CONFIGURATION                                 ║
# ║                                                                             ║
# ║  Each measured variable (wind speed, wind direction, temperature, pressure) ║
# ║  has its own list of measurement heights AND its own KPI reference height.  ║
# ║                                                                             ║
# ║  ► Heights are in metres (m) above ground level.                            ║
# ║  ► KPI height must be one of the values in the corresponding heights list.  ║
# ║  ► Column naming convention in the DataFrame:                               ║
# ║        ws_<H>m   e.g. ws_80m    — wind speed at height H                   ║
# ║        wd_<H>m   e.g. wd_60m    — wind direction at height H               ║
# ║        temp_<H>m e.g. temp_10m  — temperature at height H                  ║
# ║        pres_<H>m e.g. pres_2m   — pressure at height H                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ┌─────────────────────────────────────────────────────────────────────────────┐
# │  LiDAR                                                                      │
# └─────────────────────────────────────────────────────────────────────────────┘

# Wind speed heights — LiDAR scans multiple vertical levels
LIDAR_WS_HEIGHTS     = [40, 60, 80, 100, 120, 140]   # ← EDIT: LiDAR wind speed heights (m)
LIDAR_WS_KPI_HEIGHT  = 100                            # ← EDIT: which height drives the WS KPI cards

# Wind direction heights — LiDAR also measures wind direction at each level
LIDAR_WD_HEIGHTS     = [40, 60, 80, 100, 120, 140]   # ← EDIT: LiDAR wind direction heights (m)
LIDAR_WD_KPI_HEIGHT  = 100                            # ← EDIT: which height drives the wind rose

# Temperature heights — some LiDARs carry onboard thermometers (fewer levels)
LIDAR_TEMP_HEIGHTS    = [10, 40, 80]                  # ← EDIT: LiDAR temperature sensor heights (m)
LIDAR_TEMP_KPI_HEIGHT = 10                            # ← EDIT: which height drives the Temp KPI card

# Pressure heights — typically one or two barometers on the LiDAR unit
LIDAR_PRES_HEIGHTS    = [2, 10]                       # ← EDIT: LiDAR pressure sensor heights (m)
LIDAR_PRES_KPI_HEIGHT = 2                             # ← EDIT: which height drives the Pressure KPI card

# ┌─────────────────────────────────────────────────────────────────────────────┐
# │  Met Mast                                                                   │
# └─────────────────────────────────────────────────────────────────────────────┘

# Wind speed heights — anemometer boom levels
MET_WS_HEIGHTS       = [30, 50, 60, 80]              # ← EDIT: Met Mast wind speed heights (m)
MET_WS_KPI_HEIGHT    = 60                            # ← EDIT: which height drives the WS KPI cards

# Wind direction heights — wind vane levels (often fewer than anemometers)
MET_WD_HEIGHTS       = [40, 60, 80]                  # ← EDIT: Met Mast wind vane heights (m)
MET_WD_KPI_HEIGHT    = 60                            # ← EDIT: which height drives the wind rose

# Temperature heights — thermometer levels on the mast
MET_TEMP_HEIGHTS      = [2, 30, 60]                  # ← EDIT: Met Mast temperature sensor heights (m)
MET_TEMP_KPI_HEIGHT   = 2                            # ← EDIT: which height drives the Temp KPI card

# Pressure heights — barometer levels (usually at base or mid-mast)
MET_PRES_HEIGHTS      = [2]                          # ← EDIT: Met Mast pressure sensor heights (m)
MET_PRES_KPI_HEIGHT   = 2                            # ← EDIT: which height drives the Pressure KPI card

# ┌─────────────────────────────────────────────────────────────────────────────┐
# │  Wind shear (used to scale wind speed across heights)                       │
# └─────────────────────────────────────────────────────────────────────────────┘

# Power-law exponent α: ws(h) = ws_ref × (h / SHEAR_REF_HEIGHT)^α
SHEAR_ALPHA      = 0.143   # ← EDIT: 0.10 offshore → 0.20 complex terrain
SHEAR_REF_HEIGHT = 80      # ← EDIT: base height (m) for power-law wind speed scaling

# ┌─────────────────────────────────────────────────────────────────────────────┐
# │  Colour palette for multi-height time series                                │
# └─────────────────────────────────────────────────────────────────────────────┘
# One colour per height index. Cycles if more heights than colours.
HEIGHT_COLORS = [
    "#0284c7",   # index 0
    "#7c3aed",   # index 1
    "#16a34a",   # index 2
    "#d97706",   # index 3
    "#dc2626",   # index 4
    "#0891b2",   # index 5
    "#9333ea",   # index 6+
    "#059669",
]  # ← EDIT: change colours to match your preferred palette


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     DATA AVAILABILITY                                       ║
# ║                                                                             ║
# ║  Enter the four availability percentages (0.0 – 100.0) below.              ║
# ║  These are displayed in the Data Availability KPI card.                     ║
# ║                                                                             ║
# ║  Delta logic:                                                               ║
# ║    This Week  arrow = DA_THIS_WEEK      vs DA_LAST_WEEK                     ║
# ║    YTD        arrow = DA_YTD_THIS_WEEK  vs DA_YTD_LAST_WEEK                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

DA_THIS_WEEK     = 92.0   # ← EDIT: data availability for this Mon–Sun week (%)
DA_LAST_WEEK     = 88.5   # ← EDIT: data availability for last Mon–Sun week (%) — basis for This Week delta
DA_YTD_THIS_WEEK = 95.3   # ← EDIT: YTD availability up to and including this week (%)
DA_YTD_LAST_WEEK = 95.1   # ← EDIT: YTD availability up to and including last week (%) — basis for YTD delta


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               DYNAMIC REFERENCE WEEK (Mon–Sun)                              ║
# ║                                                                             ║
# ║  The "This Week's Avg Wind Speed" KPI is derived automatically from the    ║
# ║  latest timestamp in the dataset. NOT a hardcoded date.                     ║
# ║                                                                             ║
# ║  Rules:                                                                     ║
# ║  1. Find the latest datetime in the full (unfiltered) source dataset.       ║
# ║  2. Walk back to Monday 00:00:00 of that ISO week.                          ║
# ║  3. Current week  = Monday 00:00 → Sunday 23:59:59.                        ║
# ║  4. Previous week = the Mon–Sun block immediately before.                   ║
# ║  5. If < 7 days of data exist in the window → is_partial = True             ║
# ║     and a "⚠ Partial Week" badge is shown on the KPI card.                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_monday_of(dt: pd.Timestamp) -> pd.Timestamp:
    """Return Monday 00:00:00 of the ISO week containing `dt`."""
    return (dt - timedelta(days=dt.weekday())).normalize()


def derive_ref_week(df: pd.DataFrame) -> dict:
    """
    Derive Mon–Sun reference week boundaries from the latest timestamp in `df`.
    df must have a 'datetime' column of pandas Timestamps.
    """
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
# ║                     DATA GENERATION (SYNTHETIC)                             ║
# ║                                                                             ║
# ║  Replace generate_all_data() with your real data loader in production.      ║
# ║                                                                             ║
# ║  Expected DataFrame columns:                                                ║
# ║    datetime      — pandas Timestamp (hourly)                                ║
# ║    year          — int                                                      ║
# ║    ws_<H>m       — wind speed (m/s) at each height H in WS_HEIGHTS          ║
# ║    wd_<H>m       — wind direction (°) at each height H in WD_HEIGHTS        ║
# ║    temp_<H>m     — temperature (°C) at each height H in TEMP_HEIGHTS        ║
# ║    pres_<H>m     — pressure (hPa) at each height H in PRES_HEIGHTS          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@st.cache_data
def generate_all_data():
    """
    Synthetic hourly data 2024–2026 for LiDAR and Met Mast.

    Wind speed  — power-law shear profile per height:
                  ws(h) = ws_ref × (h / SHEAR_REF_HEIGHT)^SHEAR_ALPHA
    Wind direction — slight backing/veering with height (realistic):
                  wd(h) = wd_ref + veer_rate × log(h / WD_REF_HEIGHT)
    Temperature — lapse rate with height:
                  temp(h) = temp_ref − LAPSE_RATE × (h − TEMP_REF_HEIGHT)
    Pressure    — barometric decrease with height (hypsometric):
                  pres(h) ≈ pres_ref × exp(−h / PRESSURE_SCALE_HEIGHT)
    """
    # Physical constants used for height extrapolation
    WD_REF_HEIGHT         = 10     # reference height (m) for wind direction veer
    VEER_RATE             = 5.0    # degrees of clockwise veer per ln-height unit
    LAPSE_RATE            = 0.0065 # °C per metre (dry adiabatic ~0.0098, env ~0.0065)
    TEMP_REF_HEIGHT       = 2      # reference height (m) for temperature
    PRESSURE_SCALE_HEIGHT = 8500   # metres — typical tropospheric scale height

    results = {}

    source_configs = [
        ("lidar", 42,
         LIDAR_WS_HEIGHTS, LIDAR_WD_HEIGHTS, LIDAR_TEMP_HEIGHTS, LIDAR_PRES_HEIGHTS),
        ("met",   99,
         MET_WS_HEIGHTS,   MET_WD_HEIGHTS,   MET_TEMP_HEIGHTS,   MET_PRES_HEIGHTS),
    ]

    for src, seed, ws_hgts, wd_hgts, temp_hgts, pres_hgts in source_configs:
        frames = []
        for year in [2024, 2025, 2026]:
            rng = np.random.default_rng(seed + year * 31)
            is_leap     = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
            total_hours = (366 if is_leap else 365) * 24
            dates       = pd.date_range(f"{year}-01-01", periods=total_hours, freq="h")
            doy         = np.array([d.timetuple().tm_yday for d in dates])
            hr          = np.array([d.hour for d in dates])

            yr_factor   = 1 + (year - 2024) * 0.04

            # ── Base signals at reference heights ──────────────────────────────
            # Wind speed base at SHEAR_REF_HEIGHT — seasonal + diurnal pattern
            ws_base_ref = (
                (7 + 3 * np.sin(2 * np.pi * (doy - 60) / 365))    # seasonal
                * yr_factor
                + 0.5 * np.sin(2 * np.pi * hr / 24)               # diurnal nudge
            )

            # Wind direction base at WD_REF_HEIGHT — prevailing SW (225°) ± variability
            wd_base_ref = ((rng.standard_normal(total_hours) * 40 + 225) % 360 + 360) % 360

            # Temperature base at TEMP_REF_HEIGHT — seasonal sinusoid
            temp_base_ref = (
                20 + 15 * np.sin(2 * np.pi * (doy - 172) / 365)
                + (year - 2024) * 0.3
                - 5 * np.sin(2 * np.pi * hr / 24)                 # cooler at night
            )

            # Pressure base at surface — seasonal variation
            pres_base_ref = 1013 + 5 * np.sin(2 * np.pi * doy / 365)

            row = {"datetime": dates, "year": year}

            # ── Wind speed at each WS height (power-law shear) ─────────────────
            # ws(h) = ws_ref × (h / SHEAR_REF_HEIGHT) ^ SHEAR_ALPHA
            # ► Column: ws_<H>m
            for i, h in enumerate(ws_hgts):
                shear   = (h / SHEAR_REF_HEIGHT) ** SHEAR_ALPHA
                noise   = rng.standard_normal(total_hours) * (2.0 + 0.5 * i / max(len(ws_hgts)-1, 1))
                row[f"ws_{h}m"] = np.clip(ws_base_ref * shear + noise, 0, 45)

            # ── Wind direction at each WD height (logarithmic veer with height) ─
            # wd(h) = wd_ref + VEER_RATE × ln(h / WD_REF_HEIGHT)
            # Higher levels veer clockwise (Northern Hemisphere convention).
            # ► Column: wd_<H>m
            for h in wd_hgts:
                veer  = VEER_RATE * np.log(max(h, 1) / WD_REF_HEIGHT)
                noise = rng.standard_normal(total_hours) * 8   # instrument scatter
                row[f"wd_{h}m"] = (wd_base_ref + veer + noise) % 360

            # ── Temperature at each TEMP height (environmental lapse rate) ──────
            # temp(h) = temp_ref − LAPSE_RATE × (h − TEMP_REF_HEIGHT)
            # Temperature decreases with altitude at ~0.65 °C per 100 m.
            # ► Column: temp_<H>m
            for h in temp_hgts:
                lapse = LAPSE_RATE * (h - TEMP_REF_HEIGHT)
                noise = rng.standard_normal(total_hours) * 0.5
                row[f"temp_{h}m"] = temp_base_ref - lapse + noise

            # ── Pressure at each PRES height (barometric/hypsometric decrease) ──
            # pres(h) ≈ pres_ref × exp(−h / PRESSURE_SCALE_HEIGHT)
            # Pressure decreases exponentially with height (~1.2 hPa per 10 m).
            # ► Column: pres_<H>m
            for h in pres_hgts:
                baro  = pres_base_ref * np.exp(-h / PRESSURE_SCALE_HEIGHT)
                noise = rng.standard_normal(total_hours) * 1.0
                row[f"pres_{h}m"] = baro + noise

            frames.append(pd.DataFrame(row))

        results[src] = pd.concat(frames, ignore_index=True)

    return results


ALL_DATA = generate_all_data()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       PAGE CONFIG & CSS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.set_page_config(page_title="WindPulse Dashboard", page_icon="🌬️", layout="wide")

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

  /* ── Data Availability card sub-section ── */
  .avail-section {
      margin-top: 10px; padding-top: 10px; border-top: 1px solid #e2e8f0;
  }
  .avail-row {
      display: flex; align-items: center; justify-content: space-between;
      padding: 6px 0; border-bottom: 1px solid #f1f5f9;
  }
  .avail-row:last-child { border-bottom: none; }
  .avail-label {
      font-size: 10px; font-weight: 700; text-transform: uppercase;
      letter-spacing: .8px; color: #94a3b8;
  }
  .avail-right { display: flex; align-items: center; gap: 8px; }
  .avail-pct {
      font-size: 20px; font-weight: 800; color: #0f172a;
      letter-spacing: -0.5px; font-family: inherit;
  }
  .avail-bar-wrap {
      width: 80px; height: 6px; background: #e2e8f0;
      border-radius: 3px; overflow: hidden; margin-top: 3px;
  }
  .avail-bar-fill { height: 100%; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              SIDEBAR                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

with st.sidebar:
    st.markdown("## ⚙️ Controls")

    # ── Data source ────────────────────────────────────────────────────────────
    data_source = st.radio("**Data Source**", ["LiDAR", "Met Mast"], index=0)
    src_key     = "lidar" if data_source == "LiDAR" else "met"

    # Resolve active heights and KPI heights per variable based on chosen source
    # ▼▼ These pull directly from the HEIGHT CONFIGURATION block at the top ▼▼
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

    # KPI column names derived from above
    ws_kpi_col   = f"ws_{ws_kpi_h}m"
    wd_kpi_col   = f"wd_{wd_kpi_h}m"
    temp_kpi_col = f"temp_{temp_kpi_h}m"
    pres_kpi_col = f"pres_{pres_kpi_h}m"

    st.markdown("---")

    # ── Year filter ────────────────────────────────────────────────────────────
    st.markdown("**Year Filter**")
    st.caption("Affects YTD Wind Speed, Temp & Pressure KPIs · Time Series · Wind Rose.")
    year_options   = [2024, 2025, 2026]
    selected_years = st.multiselect(
        "Select years (empty = All Years)",
        options=year_options, default=[], placeholder="All Years",
    )
    active_years = selected_years if selected_years else year_options
    scope_label  = "All Years" if not selected_years else " & ".join(str(y) for y in sorted(selected_years))
    st.info(f"📅 Scope: **{scope_label}**")

    st.markdown("---")

    # ── Height summary panel ───────────────────────────────────────────────────
    st.markdown("**KPI Reference Heights**")
    st.caption(f"Wind Speed:      **{ws_kpi_h} m**")
    st.caption(f"Wind Direction:  **{wd_kpi_h} m** (wind rose)")
    st.caption(f"Temperature:     **{temp_kpi_h} m**")
    st.caption(f"Pressure:        **{pres_kpi_h} m**")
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
# ║  Uses FULL (unfiltered) dataset — Card 1 is independent of year filter.     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

ref        = derive_ref_week(full_df)
wk_start   = ref["wk_start"];  wk_end   = ref["wk_end"]
pwk_start  = ref["pwk_start"]; pwk_end  = ref["pwk_end"]
is_partial = ref["is_partial"]
wk_label   = ref["wk_label"];  pwk_label = ref["pwk_label"]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              HEADER                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

partial_note = " · ⚠ Partial week" if is_partial else ""
st.markdown(f"""
<h1 style='margin-bottom:4px;'>🌬️ WindPulse Dashboard</h1>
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
    """
    Render the Data Availability KPI card.

    Layout inside the card:
      • Top gradient bar (teal/green)
      • "DATA AVAILABILITY" label
      • Two stacked rows — Current Week and YTD — each showing:
          - Row label
          - Percentage value (large)
          - Progress bar
          - Delta arrow vs comparison period

    Delta logic:
      Current Week delta = cur_week_pct vs last_week_pct
      YTD delta          = ytd_pct      vs ytd_last_week_pct  (this week's YTD vs last week's YTD)
    """
    def row_delta_html(current, previous):
        """Small inline delta badge for each availability row."""
        diff = current - previous
        arrow = "▲" if diff >= 0 else "▼"
        cls   = "kpi-delta-pos" if diff >= 0 else "kpi-delta-neg"
        return f'<span class="{cls}" style="font-size:11px;padding:2px 6px;">{arrow} {abs(diff):.1f} pp</span>'

    def bar_color(pct):
        """Green ≥ 90%, amber 70–89%, red < 70%."""
        if pct >= 90:   return "#16a34a"
        if pct >= 70:   return "#d97706"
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

        # ── This Week row ──────────────────────────────────────────────────────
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

        # ── YTD row ────────────────────────────────────────────────────────────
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

        '</div>'  # avail-section
        '</div>'  # kpi-card
    )


def kpi_card_html(top_color, badges, label, value, unit, delta_val, sub, max_val, min_val):
    """
    Render one wind-data KPI card.
    badges: list of (text, css_class) tuples shown as pills above the label.
    """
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
# ║                                                                             ║
# ║  Card 1 — This Week's Avg Wind Speed                                        ║
# ║    • Dynamic Mon–Sun window · full dataset · ws_kpi_col                     ║
# ║    • NOT affected by year filter                                             ║
# ║                                                                             ║
# ║  Card 2 — YTD Avg Wind Speed                                                ║
# ║    • Year-filtered · all measurements · ws_kpi_col                          ║
# ║                                                                             ║
# ║  Card 3 — Avg Temperature                                                   ║
# ║    • Year-filtered · all measurements · temp_kpi_col (temp_kpi_h)           ║
# ║                                                                             ║
# ║  Card 4 — Avg Pressure                                                      ║
# ║    • Year-filtered · all measurements · pres_kpi_col (pres_kpi_h)           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# Card 1 — dynamic reference week, full unfiltered dataset
cur_week  = full_df[(full_df["datetime"] >= wk_start) & (full_df["datetime"] <= wk_end)]
prev_week = full_df[(full_df["datetime"] >= pwk_start) & (full_df["datetime"] <= pwk_end)]
wk_ws     = cur_week[ws_kpi_col]
pwk_ws    = prev_week[ws_kpi_col]

# Cards 2–4 — year-filtered scope
filt_prev    = filt_df[filt_df["datetime"] <= pwk_end]

ytd_ws       = filt_df[ws_kpi_col];       ytd_ws_prev   = filt_prev[ws_kpi_col]
scope_temp   = filt_df[temp_kpi_col];     scope_temp_p  = filt_prev[temp_kpi_col]
scope_pres   = filt_df[pres_kpi_col];     scope_pres_p  = filt_prev[pres_kpi_col]

# Partial-week badge
card1_badges = [
    (f"{wk_start.strftime('%d %b')}–{wk_end.strftime('%d %b')}", "badge-week"),
    (f"{ws_kpi_h} m", "badge-height"),
]
if is_partial:
    card1_badges.append(("⚠ Partial Week", "badge-partial"))

# ── Render ─────────────────────────────────────────────────────────────────────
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
        badges=[(scope_label, "badge-scope"), (f"{pres_kpi_h} m", "badge-height")],
        label="Avg Pressure",
        value=f"{scope_pres.mean():.1f}", unit="hPa",
        delta_val=pct_diff(scope_pres.mean(), scope_pres_p.mean()) if len(scope_pres_p) else 0,
        sub=f"all measurements in scope · {pres_kpi_h} m",
        max_val=f"{scope_pres.max():.1f}", min_val=f"{scope_pres.min():.1f}",
    ), unsafe_allow_html=True)

with c5:
    # ── Data Availability card ────────────────────────────────────────────────
    # Values come from the manual number inputs in the sidebar.
    # Current Week delta  = cur_week_pct  vs last_week_pct
    # YTD delta           = ytd_pct       vs ytd_last_week_pct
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
# ║                                                                             ║
# ║  Solid line  = daily average per height                                     ║
# ║  Dashed line = 7-day rolling average per height                             ║
# ║  KPI reference height drawn thicker and fully opaque.                       ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown(
    f'<div class="section-header">📈 Wind Speed Time Series — All Heights'
    f' &nbsp;<span style="font-size:12px;color:#7c3aed;background:rgba(124,58,237,.08);'
    f'border:1px solid rgba(124,58,237,.2);padding:3px 10px;border-radius:6px">'
    f'{scope_label}</span></div>',
    unsafe_allow_html=True,
)

fig_ts = go.Figure()

for i, h in enumerate(ws_heights):
    col_name      = f"ws_{h}m"
    color         = HEIGHT_COLORS[i % len(HEIGHT_COLORS)]
    is_kpi        = (h == ws_kpi_h)

    daily = (
        filt_df.set_index("datetime")[col_name]
        .resample("D").mean()
        .reset_index()
        .rename(columns={"datetime": "date", col_name: "ws"})
        .dropna()
    )
    daily["rolling7"] = daily["ws"].rolling(7, min_periods=1).mean()

    # Solid: daily average
    fig_ts.add_trace(go.Scatter(
        x=daily["date"], y=daily["ws"].round(2),
        mode="lines", name=f"{h} m — Daily Avg",
        line=dict(color=color, width=2.0 if is_kpi else 1.0, dash="solid"),
        opacity=0.9 if is_kpi else 0.55,
        legendgroup=f"h{h}", showlegend=True,
    ))
    # Dashed: 7-day rolling
    fig_ts.add_trace(go.Scatter(
        x=daily["date"], y=daily["rolling7"].round(2),
        mode="lines", name=f"{h} m — 7-Day Avg",
        line=dict(color=color, width=3.0 if is_kpi else 1.8, dash="dot"),
        opacity=1.0 if is_kpi else 0.75,
        legendgroup=f"h{h}", showlegend=True,
    ))

fig_ts.add_annotation(
    text=f"▲ KPI height: {ws_kpi_h} m",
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
# ║  Uses wd_kpi_col (wind direction at wd_kpi_h) paired with                  ║
# ║  ws_kpi_col (wind speed at ws_kpi_h) for speed binning.                    ║
# ║  Both heights are shown in the section title.                               ║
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

# ► EDIT: adjust speed bin boundaries if needed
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
  WindPulse Dashboard · Synthetic LiDAR & Met Mast Data · 2024–2026
</p>
""", unsafe_allow_html=True)