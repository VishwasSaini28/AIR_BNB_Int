import streamlit as st
import pandas as pd
import plotly.express as px


# ==================================================
# LEADERBOARD PAGE
# ==================================================

def leaderboard_page(df):

    st.title("🏆 Airbnb Leaderboard")

    st.markdown("""
    Discover the best-performing states, districts,
    cities, and listings based on revenue,
    occupancy, tourism, and demand.
    """)

    st.divider()

    # ==================================================
    # KPI CARDS
    # ==================================================

    total_states = df["state"].nunique()
    total_cities = df["city"].nunique()

    best_state = (
        df.groupby("state")["annual_revenue_inr"]
        .mean()
        .idxmax()
    )

    best_city = (
        df.groupby("city")["annual_revenue_inr"]
        .mean()
        .idxmax()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("States", total_states)
    col2.metric("Cities", total_cities)
    col3.metric("Top State", best_state)
    col4.metric("Top City", best_city)

    st.divider()

    # ==================================================
    # TOP REVENUE LISTINGS
    # ==================================================

    st.subheader("💰 Top Revenue Listings")

    revenue_df = (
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
        .reset_index(drop=True)
    )

    revenue_df.index += 1

    st.dataframe(
        revenue_df,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOP STATES
    # ==================================================

    st.subheader("🌎 Top Revenue States")

    top_states = (
        df.groupby("state")
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean")
        )
        .reset_index()
        .sort_values(
            "Revenue",
            ascending=False
        )
    )

    fig_states = px.bar(
        top_states.head(10),
        x="state",
        y="Revenue",
        title="Top States by Revenue",
        color_discrete_sequence=["#A8C3A1"]
    )

    st.plotly_chart(
        fig_states,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOP DISTRICTS
    # ==================================================

    st.subheader("🏘 Top Districts")

    top_districts = (
        df.groupby("district")
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean")
        )
        .reset_index()
        .sort_values(
            "Revenue",
            ascending=False
        )
        .head(15)
    )

    fig_districts = px.bar(
        top_districts,
        x="Revenue",
        y="district",
        orientation="h",
        title="Top District Revenue",
        color_discrete_sequence=["#FFD6BA"]
    )

    st.plotly_chart(
        fig_districts,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOP CITIES
    # ==================================================

    st.subheader("🏙 Top Cities")

    top_cities = (
        df.groupby("city")
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean")
        )
        .reset_index()
        .sort_values(
            "Revenue",
            ascending=False
        )
        .head(15)
    )

    fig_cities = px.bar(
        top_cities,
        x="Revenue",
        y="city",
        orientation="h",
        title="Top Revenue Cities",
        color_discrete_sequence=["#CFE8FF"]
    )

    st.plotly_chart(
        fig_cities,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # OCCUPANCY LEADERS
    # ==================================================

    st.subheader("🔥 Occupancy Champions")

    occupancy_df = (
        df[
            [
                "city",
                "state",
                "occupancy_rate_pct",
                "annual_revenue_inr"
            ]
        ]
        .sort_values(
            by="occupancy_rate_pct",
            ascending=False
        )
        .head(20)
    )

    occupancy_df.index += 1

    st.dataframe(
        occupancy_df,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # TOURISM LEADERS
    # ==================================================

    st.subheader("🏖 Tourism Leaders")

    tourism_df = (
        df.groupby("city")
        .agg(
            TourismScore=("tourism_score", "mean"),
            Revenue=("annual_revenue_inr", "mean")
        )
        .reset_index()
        .sort_values(
            "TourismScore",
            ascending=False
        )
    )

    fig_tourism = px.scatter(
        tourism_df,
        x="TourismScore",
        y="Revenue",
        hover_name="city",
        size="Revenue",
        color_discrete_sequence=["#F6C1C7"]
    )

    st.plotly_chart(
        fig_tourism,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # REVENUE VS OCCUPANCY
    # ==================================================

    st.subheader("📈 Revenue vs Occupancy Leaders")

    scatter = px.scatter(
        df,
        x="occupancy_rate_pct",
        y="annual_revenue_inr",
        color="tourism_score",
        hover_name="city",
        size="annual_revenue_inr",
        color_continuous_scale=[
            "#CFE8FF",
            "#FFD6BA",
            "#A8C3A1"
        ]
    )

    st.plotly_chart(
        scatter,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # STATE RANKING TABLE
    # ==================================================

    st.subheader("🥇 State Ranking")

    state_rank = (
        df.groupby("state")
        .agg(
            AvgRevenue=("annual_revenue_inr", "mean"),
            AvgOccupancy=("occupancy_rate_pct", "mean"),
            AvgTourism=("tourism_score", "mean")
        )
        .reset_index()
        .sort_values(
            "AvgRevenue",
            ascending=False
        )
    )

    state_rank.index += 1

    st.dataframe(
        state_rank,
        width="stretch"
    )

    # ==================================================
    # DOWNLOAD REPORT
    # ==================================================

    csv = state_rank.to_csv(index=False)

    st.download_button(
        label="📥 Download State Rankings CSV",
        data=csv,
        file_name="state_rankings.csv",
        mime="text/csv"
    )

    st.divider()

    # ==================================================
    # LOCATION COMPARISON
    # ==================================================

    st.subheader("⚖️ Location Comparison")

    city_stats = (
        df.groupby("city")
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean"),
            Tourism=("tourism_score", "mean")
        )
    )

    cities = sorted(city_stats.index.tolist())

    col1, col2 = st.columns(2)

    with col1:
        city1 = st.selectbox(
            "Select City 1",
            cities,
            key="city1"
        )

    with col2:
        city2 = st.selectbox(
            "Select City 2",
            cities,
            index=1 if len(cities) > 1 else 0,
            key="city2"
        )

    comparison = city_stats.loc[[city1, city2]]

    st.dataframe(
        comparison,
        width="stretch"
    )

    fig_compare = px.bar(
        comparison.reset_index(),
        x="city",
        y="Revenue",
        color="city",
        title="Revenue Comparison"
    )

    st.plotly_chart(
        fig_compare,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # INVESTMENT OPPORTUNITIES
    # ==================================================

    st.subheader("💡 Best Investment Opportunities")

    investment_df = (
        df.groupby(
            ["state", "district", "city"]
        )
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean"),
            Tourism=("tourism_score", "mean")
        )
        .reset_index()
    )

    investment_df["Investment Score"] = (
        (
            investment_df["Revenue"]
            / investment_df["Revenue"].max()
        ) * 0.4
        +
        (
            investment_df["Occupancy"]
            / investment_df["Occupancy"].max()
        ) * 0.3
        +
        (
            investment_df["Tourism"]
            / investment_df["Tourism"].max()
        ) * 0.3
    )

    investment_df = investment_df.sort_values(
        "Investment Score",
        ascending=False
    )

    st.dataframe(
        investment_df.head(10),
        width="stretch"
    )

    fig_invest = px.bar(
        investment_df.head(10),
        x="city",
        y="Investment Score",
        color="Investment Score",
        color_continuous_scale=[
            "#CFE8FF",
            "#FFD6BA",
            "#A8C3A1"
        ],
        title="Top 10 Investment Locations"
    )

    st.plotly_chart(
        fig_invest,
        width="stretch"
    )

    best_location = investment_df.iloc[0]

    st.success(
        f"""
🏆 Best Investment Opportunity

State: {best_location['state']}

District: {best_location['district']}

City: {best_location['city']}

Investment Score: {best_location['Investment Score']:.2f}
"""
    )

    st.divider()

    # ==================================================
    # INSIGHTS
    # ==================================================

    st.subheader("💡 Leaderboard Insights")

    highest_state = top_states.iloc[0]["state"]
    highest_city = top_cities.iloc[0]["city"]
    highest_district = top_districts.iloc[0]["district"]

    st.success(
        f"Highest Revenue State: {highest_state}"
    )

    st.info(
        f"Highest Revenue City: {highest_city}"
    )

    st.warning(
        f"Highest Revenue District: {highest_district}"
    )

    st.success(
        """
Top-performing locations generally combine:

✅ High tourism scores

✅ Strong review ratings

✅ Better accessibility

✅ Larger amenity counts

✅ Strong occupancy rates

✅ High investment potential
"""
    )