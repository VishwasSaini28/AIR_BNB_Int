import streamlit as st
import pandas as pd
import plotly.express as px


# ==================================================
# LOCATION ANALYTICS PAGE
#
# NOTE: State / District / City filtering is done ONLY by the
# sidebar filters in the main app. The `df` passed in here is
# already filtered, so this page has no filters of its own.
# ==================================================

def location_analytics_page(df):

    st.title("🗺️ Location Analytics")

    st.markdown(
        """
        Analyze location-based performance,
        tourism impact, revenue, occupancy,
        and geographic trends.
        """
    )

    st.divider()

    # ==================================================
    # EMPTY CHECK (sidebar filters can return no rows)
    # ==================================================

    if df.empty:

        st.warning(
            "No data found for the selected sidebar filters."
        )

        st.stop()

    # One state selected -> compare districts instead of a single bar
    if df["state"].nunique() == 1:

        group_col = "district"
        group_label = "District"

    else:

        group_col = "state"
        group_label = "State"

    # ==================================================
    # KPI SECTION
    # ==================================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "States",
        df["state"].nunique()
    )

    col2.metric(
        "Districts",
        df["district"].nunique()
    )

    col3.metric(
        "Cities",
        df["city"].nunique()
    )

    col4.metric(
        "Avg Tourism Score",
        round(
            df["tourism_score"].mean(),
            2
        )
    )

    st.divider()

    # ==================================================
    # LISTINGS DISTRIBUTION
    # ==================================================

    st.subheader(
        f"📍 Listings by {group_label}"
    )

    group_counts = (
        df.groupby(group_col)
        .size()
        .reset_index(name="listings")
        .sort_values(
            "listings",
            ascending=False
        )
    )

    fig_dist = px.bar(
        group_counts,
        x=group_col,
        y="listings",
        color="listings",
        color_continuous_scale=[
            "#CFE8FF",
            "#B8E3D1",
            "#A8C3A1"
        ]
    )

    st.plotly_chart(
        fig_dist,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # REVENUE HIERARCHY
    # ==================================================

    st.subheader(
        "🌞 Revenue Hierarchy"
    )

    fig_sunburst = px.sunburst(
        df,
        path=[
            "state",
            "district",
            "city"
        ],
        values="annual_revenue_inr",
        color="annual_revenue_inr"
    )

    st.plotly_chart(
        fig_sunburst,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TREEMAP
    # ==================================================

    st.subheader(
        "🌳 Revenue Treemap"
    )

    fig_treemap = px.treemap(
        df,
        path=[
            "state",
            "district",
            "city"
        ],
        values="annual_revenue_inr",
        color="occupancy_rate_pct"
    )

    st.plotly_chart(
        fig_treemap,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # REVENUE / OCCUPANCY COMPARISON
    # ==================================================

    left, right = st.columns(2)

    with left:

        revenue_group = (
            df.groupby(group_col)
            ["annual_revenue_inr"]
            .mean()
            .reset_index()
            .sort_values(
                "annual_revenue_inr",
                ascending=False
            )
        )

        fig_rev = px.bar(
            revenue_group,
            x=group_col,
            y="annual_revenue_inr",
            title=f"Revenue by {group_label}",
            color_discrete_sequence=[
                "#A8C3A1"
            ]
        )

        st.plotly_chart(
            fig_rev,
            width="stretch"
        )

    with right:

        occupancy_group = (
            df.groupby(group_col)
            ["occupancy_rate_pct"]
            .mean()
            .reset_index()
            .sort_values(
                "occupancy_rate_pct",
                ascending=False
            )
        )

        fig_occ = px.bar(
            occupancy_group,
            x=group_col,
            y="occupancy_rate_pct",
            title=f"Occupancy by {group_label}",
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
    # TOURISM ANALYSIS
    # ==================================================

    st.subheader(
        "🏖 Tourism Impact Analysis"
    )

    tourism = (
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
        tourism,
        x="tourism_score",
        y="annual_revenue_inr",
        size="annual_revenue_inr",
        hover_name="city",
        color_discrete_sequence=[
            "#FFD6BA"
        ]
    )

    st.plotly_chart(
        fig_tourism,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # AIRPORT ANALYSIS
    # ==================================================

    st.subheader(
        "✈ Airport Distance Impact"
    )

    fig_airport = px.scatter(
        df,
        x="airport_distance_km",
        y="annual_revenue_inr",
        color="occupancy_rate_pct",
        hover_name="city"
    )

    st.plotly_chart(
        fig_airport,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOP REVENUE LOCATIONS
    # ==================================================

    st.subheader(
        "🏆 Top Revenue Locations"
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
            "annual_revenue_inr",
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
    # INSIGHTS
    # ==================================================

    st.subheader(
        "💡 Location Insights"
    )

    top_state = (
        df.groupby("state")
        ["annual_revenue_inr"]
        .mean()
        .idxmax()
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
        f"🏆 Highest Revenue State: {top_state}"
    )

    st.info(
        f"🌍 Highest Revenue City: {top_city}"
    )

    st.warning(
        f"📈 Average Tourism Score: {avg_tourism:.2f}"
    )