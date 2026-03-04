# -*- coding: utf-8 -*-
# Copyright 2024-2025 Streamlit Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from datetime import datetime, timedelta
import streamlit as st
from streamlit_gsheets import GSheetsConnection
import altair as alt
import pandas as pd

st.set_page_config(
    # Title and icon for the browser's tab bar:
    page_title="Tanjay WPP LiDAR",
    page_icon="🌦️",
    # Make the content take up the width of the page:
    layout="wide",
)

# 1. Initialize connection
conn = st.connection("gsheets", type=GSheetsConnection)

# 2. Read data (Replace with your actual sheet URL)
# Ensure your secrets.toml contains the proper credentials
full_df = conn.read(
    spreadsheet="https://docs.google.com/spreadsheets/d/1u1Jc_BRk86NN_nJwABG4jdefgPYbTdyOJQNoBqOYb5w/edit?usp=sharing",
    ttl="10m" # Caches data for 10 minutes to save API calls
)

# Convert Timestamp to datetime format (m/dd/yyyy HH:mm:ss)
full_df["Timestamp"] = pd.to_datetime(full_df["Timestamp"], format="%m/%d/%Y %H:%M:%S")

# First and last recorded dates in the dataset
first_recorded_date = full_df["Timestamp"].dt.date.min()
last_recorded_date = full_df["Timestamp"].dt.date.max()

"""
## Wind Monitoring Dashboard
### Tanjay Wind Power Project - LiDAR
"""

mean_temp_ytd = full_df["Tmp 10m _Â_C_"].mean()
mean_wind_ytd = full_df["Spd 120m _m_s_"].mean()


# Get current week and last week data based on the last date in the dataset
max_date = full_df["Timestamp"].dt.date.max()
today = pd.to_datetime(max_date)

# Current week (Monday-Sunday that contains the last date from data)
current_monday = today - timedelta(days=today.weekday())  # Get Monday of current week
current_sunday = current_monday + timedelta(days=6)  # Get Sunday of current week

# Last week (Monday-Sunday of the previous week)
last_monday = current_monday - timedelta(days=7)
last_sunday = current_monday - timedelta(days=1)

# Filter data for current week (Mon-Sun, even if incomplete)
current_week_df = full_df[(full_df["Timestamp"].dt.date >= current_monday.date()) & 
                          (full_df["Timestamp"].dt.date <= current_sunday.date())]

# Filter data for last week (complete Mon-Sun)
last_week_df = full_df[(full_df["Timestamp"].dt.date >= last_monday.date()) & 
                       (full_df["Timestamp"].dt.date <= last_sunday.date())]

# Calculate metrics for current week
if len(current_week_df) > 0:
    current_avg_wind = current_week_df["Spd 120m _m_s_"].mean()
    current_avg_temp = current_week_df["Tmp 10m _Â_C_"].mean()
else:
    current_avg_wind = 0
    current_avg_temp = 0

# Calculate metrics for last week
if len(last_week_df) > 0:
    last_avg_wind = last_week_df["Spd 120m _m_s_"].mean()
    last_avg_temp = last_week_df["Tmp 10m _Â_C_"].mean()
else:
    last_avg_wind = 0
    last_avg_temp = 0

# Calculate percentage difference for wind speed (current)
if last_avg_wind > 0:
    wind_pct_diff = ((current_avg_wind - last_avg_wind) / last_avg_wind) * 100
else:
    wind_pct_diff = 0

# Calculate percentage difference for wind speed YTD
if mean_wind_ytd > 0:
    wind_ytd_pct_diff = ((current_avg_wind - mean_wind_ytd) / mean_wind_ytd) * 100
else:
    wind_ytd_pct_diff = 0


# Bold section title with configurable font size
measurement_font_size = 14  # px — change this value to adjust size
st.markdown(
    f"<div style='font-weight:700; font-size:{measurement_font_size}px'>Year to Date: {first_recorded_date.strftime('%m/%d/%Y')} - {last_recorded_date.strftime('%m/%d/%Y')}</div>",
    unsafe_allow_html=True,
)

measurement_font_size = 14  # px — change this value to adjust size
st.markdown(
    f"<div style='font-weight:700; font-size:{measurement_font_size}px'>Measurement Period: Mon {current_monday.strftime('%m/%d/%Y')} - Sun {current_sunday.strftime('%m/%d/%Y')}</div>",
    unsafe_allow_html=True,
)

""
""
with st.container(border=False, horizontal=True, gap="medium"):

    cols = st.columns(2, gap="medium", width=450)

    with cols[0]:
        st.metric(
            "Current Week Wind Speed (120 m)",
            f"{current_avg_wind:0.2f} m/s",
            delta=f"{wind_pct_diff:0.2f}% from previous week",
            width="content",
        )

    with cols[1]:
        st.metric(
            "Year to Date Wind Speed (120 m)",
            f"{mean_wind_ytd:0.2f} m/s",
            delta=f"{wind_ytd_pct_diff:0.2f}% from previous week",
            width="content",
        )
    cols = st.columns(2, gap="medium", width=300)

    with cols[0]:
        st.metric(
            "Max temperature",
            f"{current_avg_temp:0.1f}C",
            delta=f"{max_prec_2015 - max_prec_2014:0.1f}C",
            width="content",
        )

    with cols[1]:
        st.metric(
            "Min precipitation",
            f"{min_prec_2015:0.1f}C",
            delta=f"{min_prec_2015 - min_prec_2014:0.1f}C",
            width="content",
        )