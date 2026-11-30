import streamlit as st
import pandas as pd


# ==================================================
# RECOMMENDATIONS PAGE
# ==================================================

def recommendations_page(df):

    st.title("💡 AI Recommendations")

    st.markdown("""
Receive actionable recommendations to improve
occupancy, demand, guest satisfaction, and
revenue performance.
""")

    st.divider()

    # ==================================================
    # KPI OVERVIEW
    # ==================================================

    avg_revenue = df["annual_revenue_inr"].mean()
    avg_rating = df["review_score"].mean()
    avg_occupancy = df["occupancy_rate_pct"].mean()
    avg_amenities = df["amenities_count"].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Avg Revenue",
        f"₹{avg_revenue:,.0f}"
    )

    col2.metric(
        "Avg Rating",
        f"{avg_rating:.2f}"
    )

    col3.metric(
        "Avg Occupancy",
        f"{avg_occupancy:.1f}%"
    )

    col4.metric(
        "Avg Amenities",
        f"{avg_amenities:.0f}"
    )

    st.divider()

    # ==================================================
    # AREA PERFORMANCE
    # ==================================================

    st.subheader("📍 Area Performance")

    city_revenue = (
        df.groupby("city")["annual_revenue_inr"]
        .mean()
        .sort_values(ascending=False)
    )

    best_city = city_revenue.index[0]

    st.success(
        f"Highest Revenue City: {best_city}"
    )

    top_state = (
        df.groupby("state")["annual_revenue_inr"]
        .mean()
        .idxmax()
    )

    st.info(
        f"Best Performing State: {top_state}"
    )

    st.divider()

    # ==================================================
    # DEMAND OPTIMIZATION
    # ==================================================

    st.subheader("🔥 Demand Optimization")

    recommendations = []

    if avg_rating < 4.5:
        recommendations.append(
            "Improve guest ratings to increase visibility and bookings."
        )

    if avg_amenities < 25:
        recommendations.append(
            "Increase amenities. Listings with more amenities tend to attract more guests."
        )

    if avg_occupancy < 75:
        recommendations.append(
            "Optimize pricing strategy to improve occupancy."
        )

    if len(recommendations) == 0:
        recommendations.append(
            "The market is performing strongly. Focus on maintaining service quality."
        )

    for item in recommendations:
        st.success(item)

    st.divider()

    # ==================================================
    # REVENUE GROWTH
    # ==================================================

    st.subheader("💰 Revenue Growth Opportunities")

    st.info("""
✅ Add premium amenities (WiFi, workspace, kitchen appliances)

✅ Improve listing photography

✅ Enable instant booking

✅ Achieve Superhost status

✅ Highlight airport accessibility
""")

    st.divider()

    # ==================================================
    # PROPERTY QUALITY
    # ==================================================

    st.subheader("🏠 Property Quality")

    quality_tips = [
        "Use at least 20 high-quality images.",
        "Maintain review scores above 4.5.",
        "Provide 20+ guest amenities.",
        "Respond quickly to guest inquiries.",
        "Maintain flexible booking options."
    ]

    for tip in quality_tips:
        st.success(tip)

    st.divider()

    # ==================================================
    # TOURISM INSIGHTS
    # ==================================================

    st.subheader("🏖 Tourism Insights")

    tourism_avg = df["tourism_score"].mean()

    if tourism_avg >= 7:
        st.success(
            "Tourism-rich locations are driving strong revenue performance."
        )
    else:
        st.warning(
            "Consider targeting tourist-heavy markets for new listings."
        )

    st.divider()

    # ==================================================
    # ACCESSIBILITY
    # ==================================================

    st.subheader("✈ Accessibility Insights")

    airport_distance = (
        df["airport_distance_km"]
        .mean()
    )

    if airport_distance < 15:
        st.success(
            "Most listings have strong airport accessibility."
        )
    else:
        st.warning(
            "Improve travel guidance and transportation information for guests."
        )

    st.divider()

    # ==================================================
    # BUSINESS HUB ANALYSIS
    # ==================================================

    st.subheader("🏢 Business Market Analysis")

    business_share = (
        df["business_hub"].mean()
        * 100
    )

    st.info(
        f"{business_share:.1f}% of listings are located in business-oriented markets."
    )

    st.divider()

    # ==================================================
    # TOP ACTIONS
    # ==================================================

    st.subheader("🚀 Top 5 Actions")

    actions = pd.DataFrame(
        {
            "Priority": [1, 2, 3, 4, 5],
            "Recommendation": [
                "Increase amenities",
                "Improve review score",
                "Add more photos",
                "Become Superhost",
                "Enable instant booking"
            ],
            "Potential Impact": [
                "High",
                "High",
                "Medium",
                "High",
                "Medium"
            ]
        }
    )

    st.dataframe(
        actions,
        width="stretch",
        hide_index=True
    )

    st.divider()

    # ==================================================
    # INVESTMENT RECOMMENDATIONS
    # ==================================================

    st.subheader("💹 Investment Recommendations")

    investment_df = (
        df.groupby(
            ["state", "district", "city"]
        )
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean"),
            Tourism=("tourism_score", "mean"),
            Reviews=("review_score", "mean")
        )
        .reset_index()
    )

    investment_df["Investment Score"] = (
        (investment_df["Revenue"] / investment_df["Revenue"].max()) * 0.40
        +
        (investment_df["Occupancy"] / investment_df["Occupancy"].max()) * 0.30
        +
        (investment_df["Tourism"] / investment_df["Tourism"].max()) * 0.20
        +
        (investment_df["Reviews"] / investment_df["Reviews"].max()) * 0.10
    )

    investment_df = investment_df.sort_values(
        "Investment Score",
        ascending=False
    )

    best_investment = investment_df.iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "🏙 Best City",
        best_investment["city"]
    )

    col2.metric(
        "📍 Best District",
        best_investment["district"]
    )

    col3.metric(
        "🎯 Investment Score",
        f"{best_investment['Investment Score']:.2f}"
    )

    st.success(
        f"""
Recommended Investment Location

State: {best_investment['state']}

District: {best_investment['district']}

City: {best_investment['city']}

Expected Revenue: ₹{best_investment['Revenue']:,.0f}

Average Occupancy: {best_investment['Occupancy']:.1f}%
"""
    )

    st.dataframe(
        investment_df.head(10),
        width="stretch"
    )

    csv = investment_df.to_csv(index=False)

    st.download_button(
        "📥 Download Investment Report",
        csv,
        "investment_recommendations.csv",
        "text/csv"
    )

    st.divider()

    # ==================================================
    # HIGH DEMAND OPPORTUNITIES
    # ==================================================

    st.subheader("🔥 High Demand Opportunities")

    high_demand_df = df[
        df["occupancy_rate_pct"]
        >= df["occupancy_rate_pct"].quantile(0.90)
    ]

    high_demand_summary = (
        high_demand_df.groupby(
            ["state", "city"]
        )
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Occupancy=("occupancy_rate_pct", "mean"),
            Tourism=("tourism_score", "mean")
        )
        .reset_index()
        .sort_values(
            "Revenue",
            ascending=False
        )
        .head(10)
    )

    st.dataframe(
        high_demand_summary,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # EMERGING MARKETS
    # ==================================================

    st.subheader("🌱 Emerging Markets")

    emerging_df = (
        df.groupby(
            ["state", "city"]
        )
        .agg(
            Revenue=("annual_revenue_inr", "mean"),
            Tourism=("tourism_score", "mean"),
            Occupancy=("occupancy_rate_pct", "mean")
        )
        .reset_index()
    )

    emerging_df = emerging_df[
        emerging_df["Tourism"]
        > emerging_df["Tourism"].median()
    ]

    emerging_df = emerging_df.sort_values(
        "Tourism",
        ascending=False
    ).head(10)

    st.dataframe(
        emerging_df,
        width="stretch"
    )

    st.divider()

    # ==================================================
    # ROI INSIGHTS
    # ==================================================

    st.subheader("📈 ROI-Based Insights")

    st.success(
        f"""
Highest ROI Opportunity: {best_investment['city']}, {best_investment['state']}

✅ High Revenue Potential

✅ Strong Occupancy Performance

✅ High Tourism Demand

✅ Positive Guest Reviews

✅ Balanced Growth Indicators
"""
    )

    st.divider()

    # ==================================================
    # EXECUTIVE SUMMARY
    # ==================================================

    st.subheader("📋 Executive Summary")

    st.markdown(f"""
### Current Market Snapshot

- Average Revenue: **₹{avg_revenue:,.0f}**
- Average Occupancy: **{avg_occupancy:.1f}%**
- Average Review Score: **{avg_rating:.2f}**
- Top State: **{top_state}**
- Top City: **{best_city}**

### Strategic Focus

1. Improve guest ratings
2. Increase amenities
3. Strengthen property photography
4. Focus on tourism-heavy destinations
5. Improve host responsiveness

These actions are likely to improve both demand and revenue performance.
""")