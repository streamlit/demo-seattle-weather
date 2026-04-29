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

from datetime import datetime, date
import streamlit as st
import altair as alt
import vega_datasets

full_df = vega_datasets.data("seattle_weather")

st.set_page_config(
    page_title="Seattle Weather",
    page_icon="🌦️",
    layout="wide",
)

WEATHER_ICONS = {
    "sun": "☀️",
    "snow": "☃️",
    "rain": "💧",
    "fog": "😶‍🌫️",
    "drizzle": "🌧️",
}

AVAILABLE_METRICS = {
    "Temperature": ["temp_max", "temp_min"],
    "Precipitation": ["precipitation"],
    "Wind": ["wind"],
}

min_date = full_df["date"].min().date()
max_date = full_df["date"].max().date()
all_weather_types = sorted(full_df["weather"].unique().tolist())

with st.sidebar:
    st.header("🔍 Filters")
    
    st.subheader("📅 Date Range")
    start_date = st.date_input(
        "Start Date",
        value=min_date,
        min_value=min_date,
        max_value=max_date,
    )
    end_date = st.date_input(
        "End Date",
        value=max_date,
        min_value=min_date,
        max_value=max_date,
    )
    
    st.subheader("🌤️ Weather Types")
    selected_weather = st.multiselect(
        "Select weather types to include",
        options=all_weather_types,
        default=all_weather_types,
        format_func=lambda x: f"{WEATHER_ICONS[x]} {x}",
    )
    
    st.subheader("📊 Metrics to Display")
    selected_metric_categories = st.multiselect(
        "Select metrics",
        options=list(AVAILABLE_METRICS.keys()),
        default=list(AVAILABLE_METRICS.keys()),
    )
    
    st.markdown("---")
    st.caption("Filters will update charts and summary automatically.")

start_dt = datetime.combine(start_date, datetime.min.time())
end_dt = datetime.combine(end_date, datetime.min.time())

filtered_df = full_df[
    (full_df["date"] >= start_dt) &
    (full_df["date"] <= end_dt)
]

# 如果没有选择任何天气类型，则显示空数据
if selected_weather:
    filtered_df = filtered_df[filtered_df["weather"].isin(selected_weather)]
else:
    filtered_df = filtered_df.head(0)  # 创建空 DataFrame

selected_metrics = []
for category in selected_metric_categories:
    selected_metrics.extend(AVAILABLE_METRICS[category])

"""
# Seattle Weather

Let's explore the [classic Seattle Weather
dataset](https://altair-viz.github.io/case_studies/exploring-weather.html)!
"""

""""""
""""""

"""
## 📋 Summary Statistics
"""

""""""

if filtered_df.empty:
    st.warning("No data available for the selected filters. Please adjust your selection.", icon=":material/warning:")
else:
    years = filtered_df["date"].dt.year.unique()
    
    with st.container(horizontal=True, gap="medium"):
        if "temp_max" in selected_metrics:
            cols = st.columns(2, gap="medium", width=300)
            
            max_temp = filtered_df["temp_max"].max()
            avg_max_temp = filtered_df["temp_max"].mean()
            
            with cols[0]:
                st.metric(
                    "Max Temperature",
                    f"{max_temp:0.1f}°C",
                    delta=f"Avg: {avg_max_temp:0.1f}°C",
                    delta_color="off",
                    width="content",
                )
            
            if "temp_min" in selected_metrics:
                min_temp = filtered_df["temp_min"].min()
                avg_min_temp = filtered_df["temp_min"].mean()
                
                with cols[1]:
                    st.metric(
                        "Min Temperature",
                        f"{min_temp:0.1f}°C",
                        delta=f"Avg: {avg_min_temp:0.1f}°C",
                        delta_color="off",
                        width="content",
                    )
        
        if "precipitation" in selected_metrics:
            cols = st.columns(2, gap="medium", width=300)
            
            max_prec = filtered_df["precipitation"].max()
            total_prec = filtered_df["precipitation"].sum()
            avg_prec = filtered_df["precipitation"].mean()
            
            with cols[0]:
                st.metric(
                    "Max Precipitation",
                    f"{max_prec:0.1f} mm",
                    delta=f"Avg: {avg_prec:0.1f} mm",
                    delta_color="off",
                    width="content",
                )
            
            with cols[1]:
                st.metric(
                    "Total Precipitation",
                    f"{total_prec:0.1f} mm",
                    delta=f"Over {len(filtered_df)} days",
                    delta_color="off",
                    width="content",
                )
        
        if "wind" in selected_metrics:
            cols = st.columns(2, gap="medium", width=300)
            
            max_wind = filtered_df["wind"].max()
            avg_wind = filtered_df["wind"].mean()
            min_wind = filtered_df["wind"].min()
            
            with cols[0]:
                st.metric(
                    "Max Wind",
                    f"{max_wind:0.1f} m/s",
                    delta=f"Avg: {avg_wind:0.1f} m/s",
                    delta_color="off",
                    width="content",
                )
            
            with cols[1]:
                st.metric(
                    "Min Wind",
                    f"{min_wind:0.1f} m/s",
                    delta=f"Range: {max_wind - min_wind:0.1f} m/s",
                    delta_color="off",
                    width="content",
                )
        
        if not filtered_df["weather"].empty:
            cols = st.columns(2, gap="medium", width=300)
            
            weather_counts = filtered_df["weather"].value_counts()
            
            if len(weather_counts) > 0:
                most_common = weather_counts.head(1).index[0]
                most_common_count = weather_counts.iloc[0]
                
                with cols[0]:
                    st.metric(
                        "Most Common Weather",
                        f"{WEATHER_ICONS[most_common]} {most_common.upper()}",
                        delta=f"{most_common_count} days",
                        delta_color="off",
                        width="content",
                    )
            
            if len(weather_counts) > 1:
                least_common = weather_counts.tail(1).index[0]
                least_common_count = weather_counts.iloc[-1]
                
                with cols[1]:
                    st.metric(
                        "Least Common Weather",
                        f"{WEATHER_ICONS[least_common]} {least_common.upper()}",
                        delta=f"{least_common_count} days",
                        delta_color="off",
                        width="content",
                    )

""""""
""""""

"""
## 📈 Visualizations
"""

YEARS = sorted(full_df["date"].dt.year.unique())
selected_years = st.pills(
    "Years to compare", YEARS, default=YEARS, selection_mode="multi"
)

if not selected_years:
    st.warning("You must select at least 1 year.", icon=":material/warning:")

viz_df = filtered_df[filtered_df["date"].dt.year.isin(selected_years)]

if not viz_df.empty:
    cols = st.columns([3, 1])
    
    if "Temperature" in selected_metric_categories:
        with cols[0].container(border=True, height="stretch"):
            "### 🌡️ Temperature Range"
            
            temp_chart = (
                alt.Chart(viz_df)
                .mark_bar(width=1)
                .encode(
                    alt.X("date", timeUnit="monthdate").title("Date"),
                    alt.Y("temp_max").title("Temperature Range (°C)"),
                    alt.Y2("temp_min"),
                    alt.Color("date:N", timeUnit="year").title("Year"),
                    alt.XOffset("date:N", timeUnit="year"),
                )
                .configure_legend(orient="bottom")
            )
            st.altair_chart(temp_chart)
        
        with cols[1].container(border=True, height="stretch"):
            "### 📊 Weather Distribution"
            
            weather_chart = (
                alt.Chart(viz_df)
                .mark_arc()
                .encode(
                    alt.Theta("count()"),
                    alt.Color("weather:N"),
                )
                .configure_legend(orient="bottom")
            )
            st.altair_chart(weather_chart)
    
    cols = st.columns(2)
    
    if "Wind" in selected_metric_categories:
        with cols[0].container(border=True, height="stretch"):
            "### 💨 Wind (14-Day Moving Avg)"
            
            wind_chart = (
                alt.Chart(viz_df)
                .transform_window(
                    avg_wind="mean(wind)",
                    std_wind="stdev(wind)",
                    frame=[0, 14],
                    groupby=["monthdate(date)"],
                )
                .mark_line(size=1)
                .encode(
                    alt.X("date", timeUnit="monthdate").title("Date"),
                    alt.Y("avg_wind:Q").title("Average Wind (m/s)"),
                    alt.Color("date:N", timeUnit="year").title("Year"),
                )
                .configure_legend(orient="bottom")
            )
            st.altair_chart(wind_chart)
    
    if "Precipitation" in selected_metric_categories:
        with cols[1].container(border=True, height="stretch"):
            "### 🌧️ Precipitation (Monthly Sum)"
            
            prec_chart = (
                alt.Chart(viz_df)
                .mark_bar()
                .encode(
                    alt.X("date:N", timeUnit="month").title("Month"),
                    alt.Y("precipitation:Q").aggregate("sum").title("Precipitation (mm)"),
                    alt.Color("date:N", timeUnit="year").title("Year"),
                )
                .configure_legend(orient="bottom")
            )
            st.altair_chart(prec_chart)
    
    cols = st.columns(2)
    
    with cols[0].container(border=True, height="stretch"):
        "### 📅 Monthly Weather Breakdown"
        """"""
        
        monthly_chart = (
            alt.Chart(viz_df)
            .mark_bar()
            .encode(
                alt.X("month(date):O", title="Month"),
                alt.Y("count():Q", title="Days").stack("normalize"),
                alt.Color("weather:N"),
            )
            .configure_legend(orient="bottom")
        )
        st.altair_chart(monthly_chart)
    
    with cols[1].container(border=True, height="stretch"):
        "### 📋 Raw Data"
        
        st.dataframe(
            viz_df[["date", "weather"] + selected_metrics]
            .sort_values("date", ascending=False)
            .head(100),
            hide_index=True,
        )
