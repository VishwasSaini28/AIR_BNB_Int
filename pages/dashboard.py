import streamlit as st
import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go


# ==================================================
# DASHBOARD PAGE
# ==================================================

def dashboard_page(df):

    st.title("🏠 Airbnb Intelligence Dashboard")

    st.markdown(
        """
        Executive overview of Airbnb demand,
        occupancy, tourism, and revenue performance.
        """
    )

    st.divider()



    # ==================================================
    # KPI SECTION
    # ==================================================

    total_listings = len(df)

    avg_revenue = (
        df["annual_revenue_inr"]
        .mean()
    )

    avg_occupancy = (
        df["occupancy_rate_pct"]
        .mean()
    )

    high_demand_pct = (
        df["high_demand"]
        .mean()
        * 100
    )

    avg_rating = (
        df["review_score"]
        .mean()
    )

    top_state = (
        df.groupby("state")
        ["annual_revenue_inr"]
        .mean()
        .idxmax()
    )

    col1, col2, col3 = st.columns(3)
    col4, col5, col6 = st.columns(3)

    col1.metric(
        "Listings",
        f"{total_listings:,}"
    )

    col2.metric(
        "Avg Revenue",
        f"₹{avg_revenue:,.0f}"
    )

    col3.metric(
        "Occupancy",
        f"{avg_occupancy:.1f}%"
    )

    col4.metric(
        "High Demand %",
        f"{high_demand_pct:.1f}%"
    )

    col5.metric(
        "Avg Rating",
        f"{avg_rating:.2f}"
    )

    col6.metric(
        "Top State",
        top_state
    )

    st.divider()

    # ==================================================
    # DOWNLOAD DATA
    # ==================================================

    st.download_button(
        label="📥 Download Dashboard Data",
        data=df.to_csv(index=False),
        file_name="dashboard_data.csv",
        mime="text/csv"
    )

    st.divider()

    # ==================================================
    # REVENUE GAUGE
    # ==================================================

    st.subheader("💰 Revenue Performance")

    max_revenue = (
        df["annual_revenue_inr"]
        .max()
    )

    gauge_fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=avg_revenue,
            title={
                "text": "Average Revenue (₹)"
            },
            gauge={
                "axis": {
                    "range": [
                        0,
                        max_revenue
                    ]
                },
                "bar": {
                    "color": "#A8C3A1"
                },
                "steps": [
                    {
                        "range": [
                            0,
                            max_revenue * 0.5
                        ],
                        "color": "#F5F5F5"
                    },
                    {
                        "range": [
                            max_revenue * 0.5,
                            max_revenue
                        ],
                        "color": "#E7F2E4"
                    }
                ]
            }
        )
    )

    st.plotly_chart(
        gauge_fig,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # REVENUE BY STATE
    # ==================================================

    state_rev = (
        df.groupby("state")
        ["annual_revenue_inr"]
        .mean()
        .reset_index()
        .sort_values(
            "annual_revenue_inr",
            ascending=False
        )
    )

    fig_state = px.bar(
        state_rev,
        x="state",
        y="annual_revenue_inr",
        title="Revenue by State",
        color_discrete_sequence=[
            "#A8C3A1"
        ]
    )

    st.plotly_chart(
        fig_state,
        width="stretch"
    )

    # ==================================================
    # TWO COLUMN SECTION
    # ==================================================

    left, right = st.columns(2)

    # ==================================================
    # TOP CITIES
    # ==================================================

    with left:

        city_rev = (
            df.groupby("city")
            ["annual_revenue_inr"]
            .mean()
            .reset_index()
            .sort_values(
                "annual_revenue_inr",
                ascending=False
            )
            .head(10)
        )

        fig_city = px.bar(
            city_rev,
            x="annual_revenue_inr",
            y="city",
            orientation="h",
            title="Top Revenue Cities",
            color_discrete_sequence=[
                "#FFD6BA"
            ]
        )

        st.plotly_chart(
            fig_city,
            width="stretch"
        )

    # ==================================================
    # OCCUPANCY
    # ==================================================

    with right:

        fig_occ = px.histogram(
            df,
            x="occupancy_rate_pct",
            nbins=30,
            title="Occupancy Distribution",
            color_discrete_sequence=[
                "#CFE8FF"
            ]
        )

        st.plotly_chart(
            fig_occ,
            width="stretch"
        )

    st.divider()

    # ==================================================
    # PROPERTY ANALYSIS
    # ==================================================

    property_occ = (
        df.groupby("property_type")
        ["occupancy_rate_pct"]
        .mean()
        .reset_index()
    )

    fig_property = px.bar(
        property_occ,
        x="property_type",
        y="occupancy_rate_pct",
        title="Property Type Occupancy",
        color_discrete_sequence=[
            "#C7B8EA"
        ]
    )

    st.plotly_chart(
        fig_property,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOURISM ANALYSIS
    # ==================================================

    tourism_df = (
        df.groupby("city")
        .agg(
            {
                "tourism_score": "mean",
                "annual_revenue_inr": "mean"
            }
        )
        .reset_index()
    )

    fig_tourism = px.scatter(
        tourism_df,
        x="tourism_score",
        y="annual_revenue_inr",
        size="annual_revenue_inr",
        hover_name="city",
        title="Tourism Score vs Revenue",
        color_discrete_sequence=[
            "#F6C1C7"
        ]
    )

    st.plotly_chart(
        fig_tourism,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # BUSINESS HUB ANALYSIS
    # ==================================================

    business_df = (
        df.groupby("business_hub")
        ["occupancy_rate_pct"]
        .mean()
        .reset_index()
    )

    fig_business = px.bar(
        business_df,
        x="business_hub",
        y="occupancy_rate_pct",
        title="Business Hub Occupancy",
        color_discrete_sequence=[
            "#B8E3D1"
        ]
    )

    st.plotly_chart(
        fig_business,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # CORRELATION HEATMAP
    # ==================================================

    st.subheader(
        "Feature Correlation"
    )

    numeric_df = (
        df.select_dtypes(
            include=np.number
        )
    )

    corr = numeric_df.corr()

    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale=[
            "#CFE8FF",
            "#FFFFFF",
            "#F6C1C7"
        ]
    )

    st.plotly_chart(
        fig_corr,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOP LOCATIONS
    # ==================================================

    st.subheader(
        "🏆 Top Locations"
    )

    leaderboard = (
        df[
            [
                "state",
                "district",
                "city",
                "annual_revenue_inr",
                "occupancy_rate_pct",
                "tourism_score"
            ]
        ]
        .sort_values(
            by="annual_revenue_inr",
            ascending=False
        )
        .head(20)
    )

    st.dataframe(
        leaderboard,
        width="stretch",
        hide_index=True
    )

    st.divider()

    # ==================================================
    # EXECUTIVE INSIGHTS
    # ==================================================

    st.subheader(
        "💡 Executive Insights"
    )

    top_city = (
        df.groupby("city")
        ["annual_revenue_inr"]
        .mean()
        .idxmax()
    )

    avg_tourism = (
        df["tourism_score"]
        .mean()
    )

    st.success(
        f"🏆 Top Revenue City: {top_city}"
    )

    st.info(
        f"🌍 Average Tourism Score: {avg_tourism:.2f}"
    )

    st.warning(
        f"🔥 High Demand Listings: {high_demand_pct:.1f}%"
    )

    if avg_occupancy > 75:
        st.success(
            "Strong occupancy levels indicate healthy booking demand."
        )

    if avg_tourism > 7:
        st.success(
            "Tourism activity is supporting revenue growth."
        )

    if avg_rating > 4.5:
        st.success(
            "Guest satisfaction is above market average."
        )

    if avg_occupancy < 60:
        st.warning(
            "Occupancy levels are below ideal. Pricing optimization may help."
        )

    if avg_tourism < 5:
        st.warning(
            "Tourism demand is relatively low in this area."
        )