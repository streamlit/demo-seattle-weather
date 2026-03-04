import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import timedelta

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        HEIGHT CONFIGURATION                                 ║
# ║  ► Edit the lists below to match your actual measurement heights.           ║
# ║  ► Heights are in metres (m) above ground level.                            ║
# ║  ► The KPI height is the single reference height shown in the KPI cards.   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── LiDAR measurement heights (m) ─────────────────────────────────────────────
# Typical LiDAR scans multiple vertical levels. Add or remove heights as needed.
LIDAR_HEIGHTS = [40, 60, 80, 100, 120, 140]   # ← EDIT: your LiDAR heights in metres

# ── LiDAR KPI reference height (m) ────────────────────────────────────────────
# This single height drives KPI Card 1 (This Week) and Card 2 (YTD Wind Speed).
# Must be one of the values in LIDAR_HEIGHTS above.
LIDAR_KPI_HEIGHT = 100   # ← EDIT: which LiDAR height to use for KPI cards

# ── Met Mast measurement heights (m) ──────────────────────────────────────────
# Met masts typically have 2–4 anemometer booms at fixed heights.
MET_HEIGHTS = [30, 50, 60, 80]   # ← EDIT: your Met Mast heights in metres

# ── Met Mast KPI reference height (m) ─────────────────────────────────────────
# Must be one of the values in MET_HEIGHTS above.
MET_KPI_HEIGHT = 60   # ← EDIT: which Met Mast height to use for KPI cards

# ── Wind shear exponent α (power-law profile) ──────────────────────────────────
# 0.143 = 1/7, standard neutral atmosphere.
# Increase for rough/forested terrain, decrease for flat/offshore.
SHEAR_ALPHA = 0.143   # ← EDIT: 0.10 offshore → 0.20 complex terrain

# ── Reference (base) height for shear extrapolation (m) ───────────────────────
# The base wind speed is generated at this height, then scaled to all other
# heights using the power-law profile above.
SHEAR_REF_HEIGHT = 80   # ← EDIT: base height for power-law scaling

# ── Colour palette for the multi-height time series ───────────────────────────
# One colour per height index. Cycles if more heights than colours.
HEIGHT_COLORS = [
    "#0284c7",   # index 0  (e.g. 40 m / 30 m)
    "#7c3aed",   # index 1  (e.g. 60 m / 50 m)
    "#16a34a",   # index 2  (e.g. 80 m / 60 m)
    "#d97706",   # index 3  (e.g. 100 m / 80 m)
    "#dc2626",   # index 4  (e.g. 120 m)
    "#0891b2",   # index 5  (e.g. 140 m)
    "#9333ea",   # index 6+
    "#059669",
]  # ← EDIT: change colours to match your preferred palette


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               DYNAMIC REFERENCE WEEK (Mon–Sun)                              ║
# ║                                                                             ║
# ║  The "This Week's Avg Wind Speed" KPI reference week is derived             ║
# ║  automatically from the latest timestamp in the full dataset.               ║
# ║  It is NOT a hardcoded date.                                                ║
# ║                                                                             ║
# ║  Rules:                                                                     ║
# ║  1. Find the latest datetime record in the dataset.                         ║
# ║  2. Walk back to the Monday of that ISO week (Mon=start, Sun=end).          ║
# ║  3. Current week  = that Monday 00:00 → that Sunday 23:59:59.              ║
# ║  4. Previous week = the Mon–Sun block immediately before it.                ║
# ║  5. If data is incomplete (week not yet over), the full Mon–Sun window       ║
# ║     is still used — only available readings are averaged. A                  ║
# ║     "⚠ Partial Week" badge is shown when < 7 days of data exist.            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def get_monday_of(dt: pd.Timestamp) -> pd.Timestamp:
    """
    Return the Monday 00:00:00 of the ISO week containing `dt`.
    Python weekday(): Mon=0, Tue=1 … Sun=6
    """
    days_since_monday = dt.weekday()          # 0 for Mon, 6 for Sun
    monday = dt - timedelta(days=days_since_monday)
    return monday.normalize()                 # set to 00:00:00


def derive_ref_week(df: pd.DataFrame):
    """
    Derive the Mon–Sun reference week from the latest timestamp in `df`.

    Parameters
    ----------
    df : DataFrame with a 'datetime' column (pandas Timestamps)

    Returns
    -------
    dict with keys:
        wk_start   : Monday 00:00:00 of the current week
        wk_end     : Sunday 23:59:59 of the current week
        pwk_start  : Monday 00:00:00 of the previous week
        pwk_end    : Sunday 23:59:59 of the previous week
        latest_dt  : the latest timestamp found in the data
        is_partial : True when < 7 distinct calendar days have data in this week
        wk_label   : human-readable string e.g. "Mon 23 Dec – Sun 29 Dec 2024"
        pwk_label  : human-readable string for previous week
    """
    if df.empty:
        # Fallback: no data — use current real-world week
        today     = pd.Timestamp.now().normalize()
        monday    = get_monday_of(today)
        sunday    = monday + timedelta(days=6, hours=23, minutes=59, seconds=59)
        pm        = monday - timedelta(days=7)
        ps        = pm + timedelta(days=6, hours=23, minutes=59, seconds=59)
        return dict(
            wk_start=monday, wk_end=sunday,
            pwk_start=pm,    pwk_end=ps,
            latest_dt=today, is_partial=False,
            wk_label=f"{monday.strftime('%a %d %b')} – {sunday.strftime('%a %d %b %Y')}",
            pwk_label=f"{pm.strftime('%d %b')} – {ps.strftime('%d %b')}",
        )

    # Step 1 — latest timestamp in the dataset
    latest_dt = df["datetime"].max()

    # Step 2 — Monday of that week
    wk_start = get_monday_of(latest_dt)

    # Step 3 — Sunday 23:59:59 of that week
    wk_end = wk_start + timedelta(days=6, hours=23, minutes=59, seconds=59)

    # Step 4 — previous week
    pwk_start = wk_start - timedelta(days=7)
    pwk_end   = wk_start - timedelta(seconds=1)   # 1 second before this Monday

    # Step 5 — partial-week detection
    days_with_data = df[
        (df["datetime"] >= wk_start) & (df["datetime"] <= wk_end)
    ]["datetime"].dt.date.nunique()
    is_partial = days_with_data < 7

    wk_label  = f"{wk_start.strftime('%a %d %b')} – {wk_end.strftime('%a %d %b %Y')}"
    pwk_label = f"{pwk_start.strftime('%d %b')} – {pwk_end.strftime('%d %b')}"

    return dict(
        wk_start=wk_start, wk_end=wk_end,
        pwk_start=pwk_start, pwk_end=pwk_end,
        latest_dt=latest_dt, is_partial=is_partial,
        wk_label=wk_label, pwk_label=pwk_label,
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                     DATA GENERATION (SYNTHETIC)                             ║
# ║  Replace generate_all_data() with your real data loader in production.      ║
# ║  The returned dict must have keys 'lidar' and 'met', each a DataFrame with: ║
# ║    datetime     : pandas Timestamp (hourly)                                 ║
# ║    year         : int                                                       ║
# ║    ws_<H>m      : float, wind speed (m/s) at height H                      ║
# ║    wd           : float, wind direction (degrees 0–360)                    ║
# ║    temperature  : float, air temperature (°C)                              ║
# ║    pressure     : float, atmospheric pressure (hPa)                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

@st.cache_data
def generate_all_data():
    """
    Generates synthetic hourly data for 2024–2026 for LiDAR and Met Mast.
    Wind speed at each height uses the power-law shear profile:
        ws(h) = ws_ref × (h / SHEAR_REF_HEIGHT) ^ SHEAR_ALPHA
    """
    results = {}
    source_configs = [
        ("lidar", 42, LIDAR_HEIGHTS),
        ("met",   99, MET_HEIGHTS),
    ]
    for source_name, seed_base, heights in source_configs:
        frames = []
        for year in [2024, 2025, 2026]:
            rng = np.random.default_rng(seed_base + year * 31)
            is_leap     = (year % 4 == 0 and (year % 100 != 0 or year % 400 == 0))
            total_hours = (366 if is_leap else 365) * 24
            dates       = pd.date_range(f"{year}-01-01", periods=total_hours, freq="h")
            doy         = np.array([d.timetuple().tm_yday for d in dates])

            yr_factor   = 1 + (year - 2024) * 0.04   # slight year-over-year drift
            ws_base_ref = (7 + 3 * np.sin(2 * np.pi * (doy - 60)  / 365)) * yr_factor
            temp_base   = 20 + 15 * np.sin(2 * np.pi * (doy - 172) / 365) + (year - 2024) * 0.3
            pres_base   = 1013 + 5 * np.sin(2 * np.pi * doy / 365)

            row = {
                "datetime":    dates,
                "year":        year,
                "wd":          ((rng.standard_normal(total_hours) * 40 + 225) % 360 + 360) % 360,
                "temperature": temp_base + rng.standard_normal(total_hours) * 3,
                "pressure":    pres_base + rng.standard_normal(total_hours) * 3,
            }

            # ── Wind speed at each measurement height (power-law shear) ────────
            for i, h in enumerate(heights):
                shear_factor = (h / SHEAR_REF_HEIGHT) ** SHEAR_ALPHA
                noise_amp    = 2.0 + 0.5 * (i / max(len(heights) - 1, 1))
                noise        = rng.standard_normal(total_hours) * noise_amp
                # Column naming: ws_<height>m  e.g. ws_80m, ws_100m
                row[f"ws_{h}m"] = np.clip(ws_base_ref * shear_factor + noise, 0, 45)

            frames.append(pd.DataFrame(row))

        results[source_name] = pd.concat(frames, ignore_index=True)

    return results


ALL_DATA = generate_all_data()


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                       PAGE CONFIG & CSS                                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.set_page_config(page_title="WindPulse Dashboard", page_icon="🌬️", layout="wide")

st.markdown("""
<style>
  html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
      background-color: #f1f5f9 !important;
  }
  [data-testid="stSidebar"] {
      background-color: #ffffff !important;
      border-right: 1px solid #e2e8f0;
  }
  h1, h2, h3, h4 { color: #0f172a !important; }

  /* ── KPI card ── */
  .kpi-card {
      background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px;
      padding: 20px 22px 16px; position: relative; overflow: hidden;
      box-shadow: 0 1px 4px rgba(0,0,0,.06);
  }
  .kpi-top-bar { position: absolute; top: 0; left: 0; right: 0; height: 3px; border-radius: 14px 14px 0 0; }

  /* ── Badges ── */
  .kpi-badge {
      display: inline-block; font-size: 9px; font-weight: 700;
      letter-spacing: .6px; text-transform: uppercase;
      padding: 2px 7px; border-radius: 4px; margin-bottom: 6px; margin-right: 3px;
  }
  .badge-week    { background: rgba(2,132,199,.1);   color: #0284c7; }
  .badge-scope   { background: rgba(124,58,237,.1);  color: #7c3aed; }
  .badge-height  { background: rgba(22,163,74,.1);   color: #16a34a; }
  .badge-partial { background: rgba(217,119,6,.12);  color: #d97706; }

  /* ── KPI typography ── */
  .kpi-label { font-size: 11px; font-weight: 700; letter-spacing: 1.2px; text-transform: uppercase; color: #64748b; margin-bottom: 8px; }
  .kpi-value { font-size: 34px; font-weight: 800; color: #0f172a; letter-spacing: -1px; }
  .kpi-unit  { font-size: 14px; color: #94a3b8; font-weight: 500; margin-left: 4px; }
  .kpi-delta-pos { color: #16a34a; font-size: 13px; font-weight: 700; background: rgba(22,163,74,.1);  padding: 3px 8px; border-radius: 6px; }
  .kpi-delta-neg { color: #dc2626; font-size: 13px; font-weight: 700; background: rgba(220,38,38,.1);  padding: 3px 8px; border-radius: 6px; }
  .kpi-sub   { font-size: 11px; color: #94a3b8; margin-top: 5px; }

  /* ── Min/Max row ── */
  .kpi-minmax { display: flex; gap: 8px; margin-top: 10px; padding-top: 10px; border-top: 1px solid #e2e8f0; }
  .kpi-stat   { flex: 1; text-align: center; background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 6px 4px; }
  .kpi-stat-lbl { font-size: 9px; text-transform: uppercase; letter-spacing: 1px; color: #94a3b8; margin-bottom: 2px; }
  .kpi-stat-max { font-size: 14px; font-weight: 700; color: #dc2626; }
  .kpi-stat-min { font-size: 14px; font-weight: 700; color: #16a34a; }

  /* ── Multiselect tags ── */
  .stMultiSelect [data-baseweb="tag"] { background-color: #0284c7 !important; color: white !important; border-radius: 20px !important; }

  .section-header { font-size: 15px; font-weight: 700; color: #0f172a; margin-bottom: 4px; }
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

    # Resolve heights and KPI height for chosen source
    active_heights = LIDAR_HEIGHTS    if src_key == "lidar" else MET_HEIGHTS
    kpi_height     = LIDAR_KPI_HEIGHT if src_key == "lidar" else MET_KPI_HEIGHT
    kpi_col        = f"ws_{kpi_height}m"   # column name for KPI wind speed

    st.markdown("---")

    # ── Year filter ────────────────────────────────────────────────────────────
    st.markdown("**Year Filter**")
    st.caption("Affects YTD Wind Speed, Temperature & Pressure KPIs, Time Series, and Wind Rose.")
    year_options   = [2024, 2025, 2026]
    selected_years = st.multiselect(
        "Select years (empty = All Years)",
        options=year_options,
        default=[],
        placeholder="All Years",
    )
    active_years = selected_years if selected_years else year_options
    scope_label  = "All Years" if not selected_years else " & ".join(str(y) for y in sorted(selected_years))
    st.info(f"📅 Scope: **{scope_label}**")

    st.markdown("---")

    # ── Height info ────────────────────────────────────────────────────────────
    st.markdown("**Measurement Heights**")
    st.caption(f"KPI reference height: **{kpi_height} m**")
    st.caption(f"Time series heights: **{', '.join(str(h)+' m' for h in active_heights)}**")

    st.markdown("---")
    st.caption(
        "ℹ️ *This Week* KPI is derived automatically from the **latest timestamp** "
        "in the dataset and always spans **Monday → Sunday**."
    )


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                         DATA SLICING                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

full_df = ALL_DATA[src_key]                                  # unfiltered source data
filt_df = full_df[full_df["year"].isin(active_years)].copy() # year-filtered data


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               DYNAMIC REFERENCE WEEK — derived from data                   ║
# ║  Uses the FULL (unfiltered) source dataset so Card 1 always reflects the   ║
# ║  most recent Mon–Sun window available in the data, independent of the       ║
# ║  year filter applied to the other KPI cards.                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

ref = derive_ref_week(full_df)
wk_start  = ref["wk_start"]
wk_end    = ref["wk_end"]
pwk_start = ref["pwk_start"]
pwk_end   = ref["pwk_end"]
is_partial = ref["is_partial"]
wk_label  = ref["wk_label"]
pwk_label = ref["pwk_label"]


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                              HEADER                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

partial_note = " · ⚠ Partial week" if is_partial else ""
st.markdown(f"""
<h1 style='margin-bottom:4px;'>🌬️ WindPulse Dashboard</h1>
<p style='color:#64748b; margin-bottom:24px; font-size:14px;'>
  Source: <b style='color:#0284c7'>{data_source}</b>
  &nbsp;·&nbsp; KPI height: <b style='color:#16a34a'>{kpi_height} m</b>
  &nbsp;·&nbsp; Scope: <b style='color:#7c3aed'>{scope_label}</b>
  &nbsp;·&nbsp; This week: <b style='color:#0284c7'>{wk_label}{partial_note}</b>
</p>
""", unsafe_allow_html=True)


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        KPI HELPER FUNCTIONS                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

def pct_diff(a, b):
    """Percentage change: (a − b) / b × 100. Returns 0.0 when b is zero."""
    return (a - b) / b * 100 if b != 0 else 0.0

def delta_html(val):
    arrow = "▲" if val >= 0 else "▼"
    cls   = "kpi-delta-pos" if val >= 0 else "kpi-delta-neg"
    return f'<span class="{cls}">{arrow} {abs(val):.1f}%</span>'

def kpi_card_html(top_color, badges, label, value, unit, delta_val, sub, max_val, min_val):
    """
    Render one KPI card as an HTML string.
    badges: list of (text, css_class) tuples displayed as pills above the label.
    """
    badge_html = " ".join(
        f'<span class="kpi-badge {cls}">{txt}</span>' for txt, cls in badges
    )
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
# ║  Card 1 — This Week's Wind Speed                                            ║
# ║    • Uses the dynamic Mon–Sun window derived above                          ║
# ║    • Uses FULL (unfiltered) dataset — year filter does NOT apply            ║
# ║    • Height: KPI reference height only                                      ║
# ║    • Max/Min: from the weekly hourly values at that height                  ║
# ║    • If week is incomplete, a ⚠ Partial Week badge is shown                ║
# ║                                                                             ║
# ║  Cards 2–4 — YTD Wind Speed, Temperature, Pressure                         ║
# ║    • Scoped to selected years (year filter DOES apply)                      ║
# ║    • Wind speed uses the KPI reference height column                        ║
# ║    • Temperature and Pressure are height-independent                        ║
# ║    • Max/Min: from ALL measurements in the selected scope                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ── Card 1: dynamic reference week, KPI height, full (unfiltered) dataset ─────
cur_week  = full_df[(full_df["datetime"] >= wk_start) & (full_df["datetime"] <= wk_end)]
prev_week = full_df[(full_df["datetime"] >= pwk_start) & (full_df["datetime"] <= pwk_end)]
wk_ws  = cur_week[kpi_col]
pwk_ws = prev_week[kpi_col]

# ── Cards 2–4: year-filtered scope, all measurements ──────────────────────────
filt_prev     = filt_df[filt_df["datetime"] <= pwk_end]

ytd_ws        = filt_df[kpi_col]
ytd_ws_prev   = filt_prev[kpi_col]

scope_temp    = filt_df["temperature"]
scope_temp_p  = filt_prev["temperature"]

scope_pres    = filt_df["pressure"]
scope_pres_p  = filt_prev["pressure"]


# ── Build badge list for Card 1 ───────────────────────────────────────────────
card1_badges = [
    (f"{wk_start.strftime('%d %b')}–{wk_end.strftime('%d %b')}", "badge-week"),
    (f"{kpi_height} m",                                           "badge-height"),
]
if is_partial:
    card1_badges.append(("⚠ Partial Week", "badge-partial"))


# ── Render KPI row ─────────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#38bdf8,#6366f1)",
        badges=card1_badges,
        label="This Week's Avg Wind Speed",
        value=f"{wk_ws.mean():.2f}" if len(wk_ws) else "—", unit="m/s",
        delta_val=pct_diff(wk_ws.mean(), pwk_ws.mean()) if len(pwk_ws) else 0,
        sub=f"vs prev week ({pwk_label}) · {kpi_height} m",
        max_val=f"{wk_ws.max():.2f}" if len(wk_ws) else "—",
        min_val=f"{wk_ws.min():.2f}" if len(wk_ws) else "—",
    ), unsafe_allow_html=True)

with c2:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#4ade80,#0ea5e9)",
        badges=[(scope_label, "badge-scope"), (f"{kpi_height} m", "badge-height")],
        label="YTD Avg Wind Speed",
        value=f"{ytd_ws.mean():.2f}", unit="m/s",
        delta_val=pct_diff(ytd_ws.mean(), ytd_ws_prev.mean()) if len(ytd_ws_prev) else 0,
        sub="all measurements in scope",
        max_val=f"{ytd_ws.max():.2f}", min_val=f"{ytd_ws.min():.2f}",
    ), unsafe_allow_html=True)

with c3:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#fbbf24,#f97316)",
        badges=[(scope_label, "badge-scope")],
        label="Avg Temperature",
        value=f"{scope_temp.mean():.1f}", unit="°C",
        delta_val=pct_diff(scope_temp.mean(), scope_temp_p.mean()) if len(scope_temp_p) else 0,
        sub="all measurements in scope",
        max_val=f"{scope_temp.max():.1f}", min_val=f"{scope_temp.min():.1f}",
    ), unsafe_allow_html=True)

with c4:
    st.markdown(kpi_card_html(
        top_color="linear-gradient(90deg,#a78bfa,#ec4899)",
        badges=[(scope_label, "badge-scope")],
        label="Avg Pressure",
        value=f"{scope_pres.mean():.1f}", unit="hPa",
        delta_val=pct_diff(scope_pres.mean(), scope_pres_p.mean()) if len(scope_pres_p) else 0,
        sub="all measurements in scope",
        max_val=f"{scope_pres.max():.1f}", min_val=f"{scope_pres.min():.1f}",
    ), unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("---")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║               WIND SPEED TIME SERIES — MULTI-HEIGHT                        ║
# ║                                                                             ║
# ║  One solid line  (daily avg)    per measurement height.                     ║
# ║  One dashed line (7-day rolling) per measurement height.                    ║
# ║  The KPI reference height is drawn thicker and more opaque.                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown(
    f'<div class="section-header">📈 Wind Speed Time Series — All Heights'
    f' &nbsp;<span style="font-size:12px;color:#7c3aed;background:rgba(124,58,237,.08);'
    f'border:1px solid rgba(124,58,237,.2);padding:3px 10px;border-radius:6px">'
    f'{scope_label}</span></div>',
    unsafe_allow_html=True,
)

fig_ts = go.Figure()

for i, h in enumerate(active_heights):
    col_name      = f"ws_{h}m"                         # column for this height
    color         = HEIGHT_COLORS[i % len(HEIGHT_COLORS)]
    is_kpi_height = (h == kpi_height)

    # Resample to daily mean for readability
    daily = (
        filt_df.set_index("datetime")[col_name]
        .resample("D").mean()
        .reset_index()
        .rename(columns={"datetime": "date", col_name: "ws"})
        .dropna()
    )
    daily["rolling7"] = daily["ws"].rolling(7, min_periods=1).mean()

    # ── Solid line: daily average ─────────────────────────────────────────────
    fig_ts.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["ws"].round(2),
        mode="lines",
        name=f"{h} m — Daily Avg",
        line=dict(color=color, width=2.0 if is_kpi_height else 1.0, dash="solid"),
        opacity=0.9 if is_kpi_height else 0.55,
        legendgroup=f"h{h}",
        showlegend=True,
    ))

    # ── Dashed line: 7-day rolling average ───────────────────────────────────
    fig_ts.add_trace(go.Scatter(
        x=daily["date"],
        y=daily["rolling7"].round(2),
        mode="lines",
        name=f"{h} m — 7-Day Avg",
        line=dict(color=color, width=3.0 if is_kpi_height else 1.8, dash="dot"),
        opacity=1.0 if is_kpi_height else 0.75,
        legendgroup=f"h{h}",
        showlegend=True,
    ))

# Annotation marking the KPI height
fig_ts.add_annotation(
    text=f"▲ KPI height: {kpi_height} m",
    xref="paper", yref="paper", x=0.01, y=0.97,
    showarrow=False,
    font=dict(size=11, color="#16a34a"),
    bgcolor="rgba(22,163,74,.08)",
    bordercolor="#16a34a", borderwidth=1, borderpad=4,
)

fig_ts.update_layout(
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    font=dict(color="#64748b"),
    xaxis=dict(showgrid=True, gridcolor="#e2e8f0", title="Date", title_font_color="#94a3b8"),
    yaxis=dict(
        showgrid=True, gridcolor="#e2e8f0",
        title="Wind Speed (m/s)", title_font_color="#94a3b8",
    ),
    legend=dict(
        bgcolor="rgba(255,255,255,.95)", bordercolor="#e2e8f0",
        borderwidth=1, font=dict(color="#64748b", size=11), tracegroupgap=2,
    ),
    margin=dict(l=40, r=20, t=40, b=40),
    height=420,
    hovermode="x unified",
)
st.plotly_chart(fig_ts, use_container_width=True)
st.markdown("---")


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                        WIND ROSE                                            ║
# ║  Uses wind direction + wind speed at the KPI reference height.              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

st.markdown(
    f'<div class="section-header">🌹 Wind Rose — {kpi_height} m'
    f' &nbsp;<span style="font-size:12px;color:#7c3aed;background:rgba(124,58,237,.08);'
    f'border:1px solid rgba(124,58,237,.2);padding:3px 10px;border-radius:6px">'
    f'{scope_label}</span></div>',
    unsafe_allow_html=True,
)

wr_df = filt_df[["wd", kpi_col]].copy()
wr_df.columns = ["wd", "ws"]

# Directional bins: 16 sectors of 22.5° each
bins_dir   = np.arange(0, 361, 22.5)
labels_dir = [f"{int(b)}°" for b in bins_dir[:-1]]
wr_df["dir_bin"] = pd.cut(wr_df["wd"], bins=bins_dir, labels=labels_dir, right=False)

# Wind speed bins (m/s)
# ► EDIT: adjust boundaries and labels if needed
speed_bins   = [0, 3, 6, 9, 12, 50]
speed_labels = ["0–3 m/s", "3–6 m/s", "6–9 m/s", "9–12 m/s", ">12 m/s"]
wr_df["spd_bin"] = pd.cut(wr_df["ws"], bins=speed_bins, labels=speed_labels)

rose_colors = ["#93c5fd", "#3b82f6", "#fbbf24", "#f97316", "#ef4444"]

fig_wr = go.Figure()
for spd_label, color in zip(speed_labels, rose_colors):
    subset = wr_df[wr_df["spd_bin"] == spd_label]
    freq   = subset.groupby("dir_bin", observed=True).size().reset_index(name="count")
    freq["pct"] = freq["count"] / max(len(wr_df), 1) * 100
    all_dirs = pd.DataFrame({"dir_bin": labels_dir})
    freq = all_dirs.merge(freq, on="dir_bin", how="left").fillna(0)
    fig_wr.add_trace(go.Barpolar(
        r=freq["pct"], theta=freq["dir_bin"],
        name=spd_label, marker_color=color, opacity=0.88,
    ))

fig_wr.update_layout(
    paper_bgcolor="#ffffff",
    polar=dict(
        bgcolor="#f8fafc",
        radialaxis=dict(
            showticklabels=True, ticksuffix="%",
            gridcolor="#e2e8f0", tickfont=dict(color="#94a3b8", size=10),
        ),
        angularaxis=dict(
            direction="clockwise",
            tickfont=dict(color="#0f172a", size=11),
            gridcolor="#e2e8f0",
        ),
    ),
    legend=dict(bgcolor="rgba(255,255,255,.9)", font=dict(color="#64748b")),
    margin=dict(l=60, r=60, t=50, b=60),
    height=500,
    title=dict(
        text=f"Wind Rose — {data_source} · {kpi_height} m · {scope_label}",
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