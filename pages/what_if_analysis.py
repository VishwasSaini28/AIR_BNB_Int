import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go


# ==================================================
# WHAT IF ANALYSIS PAGE
# ==================================================

def what_if_page(df):

    st.title("📈 What-If Analysis")

    st.markdown(
        """
        Simulate how changes in pricing,
        amenities, photos, reviews and host
        quality can impact revenue and demand.
        """
    )

    st.divider()

    # ==================================================
    # BASELINE VALUES
    # ==================================================

    col1, col2 = st.columns(2)

    with col1:

        current_price = st.slider(
            "Current Price per Night (₹)",
            1000,
            25000,
            5000,
            500
        )

        current_amenities = st.slider(
            "Amenities Count",
            5,
            50,
            20
        )

        current_photos = st.slider(
            "Photo Count",
            5,
            50,
            15
        )

    with col2:

        current_review = st.slider(
            "Review Score",
            1.0,
            5.0,
            4.3,
            0.1
        )

        current_response = st.slider(
            "Host Response Rate",
            0,
            100,
            90
        )

        current_superhost = st.selectbox(
            "Superhost",
            [0, 1]
        )

    st.divider()

    # ==================================================
    # WHAT IF CONTROLS
    # ==================================================

    st.subheader(
        "🔮 Scenario Simulation"
    )

    col1, col2 = st.columns(2)

    with col1:

        price_change = st.slider(
            "Price Adjustment %",
            -30,
            30,
            0
        )

        amenities_change = st.slider(
            "Additional Amenities",
            0,
            20,
            0
        )

    with col2:

        photos_change = st.slider(
            "Additional Photos",
            0,
            20,
            0
        )

        review_change = st.slider(
            "Review Score Improvement",
            0.0,
            1.0,
            0.0,
            0.1
        )

    st.divider()

    # ==================================================
    # CURRENT METRICS
    # ==================================================

    current_demand_score = (

        current_review * 20

        + current_amenities

        + current_photos * 0.5

        + current_response * 0.3

        + current_superhost * 15

    )

    current_revenue = (
        current_price
        * 365
        * 0.70
    )

    current_quality = (

        current_review * 25

        + current_amenities * 1.5

        + current_photos * 0.5

        + current_superhost * 15

    )

    # ==================================================
    # FUTURE SCENARIO
    # ==================================================

    future_price = (
        current_price
        *
        (
            1 +
            (price_change / 100)
        )
    )

    future_amenities = (
        current_amenities
        + amenities_change
    )

    future_photos = (
        current_photos
        + photos_change
    )

    future_review = min(
        5.0,
        current_review + review_change
    )

    future_revenue = (
        future_price
        * 365
        * 0.75
    )

    future_demand_score = (

        future_review * 20

        + future_amenities

        + future_photos * 0.5

        + current_response * 0.3

        + current_superhost * 15

    )

    future_quality = (

        future_review * 25

        + future_amenities * 1.5

        + future_photos * 0.5

        + current_superhost * 15

    )

    revenue_gain = (
        future_revenue
        - current_revenue
    )

    demand_gain = (
        future_demand_score
        - current_demand_score
    )

    quality_gain = (
        future_quality
        - current_quality
    )

    # ==================================================
    # COMPARISON KPI
    # ==================================================

    st.subheader(
        "📊 Before vs After"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Revenue",
        f"₹{future_revenue:,.0f}",
        f"₹{revenue_gain:,.0f}"
    )

    col2.metric(
        "Demand Score",
        round(future_demand_score),
        round(demand_gain)
    )

    col3.metric(
        "Quality Score",
        round(future_quality),
        round(quality_gain)
    )

    st.divider()

    # ==================================================
    # REVENUE COMPARISON
    # ==================================================

    st.subheader(
        "💰 Revenue Impact"
    )

    revenue_fig = go.Figure()

    revenue_fig.add_trace(
        go.Bar(
            x=["Current"],
            y=[current_revenue],
            marker_color="#CFE8FF"
        )
    )

    revenue_fig.add_trace(
        go.Bar(
            x=["Projected"],
            y=[future_revenue],
            marker_color="#A8C3A1"
        )
    )

    revenue_fig.update_layout(
        title="Current vs Projected Revenue"
    )

    st.plotly_chart(
        revenue_fig,
        width="stretch"
    )

    # ==================================================
    # DEMAND COMPARISON
    # ==================================================

    st.subheader(
        "🔥 Demand Impact"
    )

    demand_pct = min(
        future_demand_score / 200,
        1.0
    )

    st.progress(
        float(demand_pct)
    )

    st.info(
        f"Projected Demand Score: {future_demand_score:.1f}"
    )

    st.divider()

    # ==================================================
    # AI INSIGHTS
    # ==================================================

    st.subheader(
        "💡 AI Recommendations"
    )

    recommendations = []

    if amenities_change > 5:

        recommendations.append(
            "Additional amenities significantly improve guest appeal."
        )

    if photos_change > 5:

        recommendations.append(
            "More photos typically increase guest engagement."
        )

    if future_review > current_review:

        recommendations.append(
            "Review score improvements have a strong effect on demand."
        )

    if price_change < 0:

        recommendations.append(
            "Reducing price may increase occupancy and booking volume."
        )

    if current_superhost == 0:

        recommendations.append(
            "Becoming a Superhost can noticeably improve trust and demand."
        )

    if len(recommendations) == 0:

        recommendations.append(
            "Current listing already performs reasonably well."
        )

    for item in recommendations:

        st.success(item)

    st.divider()

    # ==================================================
    # SCENARIO SUMMARY
    # ==================================================

    st.subheader(
        "📋 Scenario Summary"
    )

    st.markdown(f"""
### Current Listing

- Revenue: **₹{current_revenue:,.0f}**
- Demand Score: **{current_demand_score:.1f}**
- Quality Score: **{current_quality:.1f}**

### Projected Listing

- Revenue: **₹{future_revenue:,.0f}**
- Demand Score: **{future_demand_score:.1f}**
- Quality Score: **{future_quality:.1f}**

### Expected Impact

- Revenue Change: **₹{revenue_gain:,.0f}**
- Demand Change: **{demand_gain:.1f}**
- Quality Change: **{quality_gain:.1f}**
""")