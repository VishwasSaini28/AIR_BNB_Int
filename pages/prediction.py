import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# ==================================================
# LOAD MODELS
# ==================================================

@st.cache_resource
def load_models():

    classification_model = joblib.load(
        "models/high_demand_xgb.pkl"
    )

    regression_model = joblib.load(
        "models/revenue_xgb_model.pkl"
    )

    classification_encoders = joblib.load(
        "models/label_encoders.pkl"
    )

    regression_encoders = joblib.load(
        "models/revenue_label_encoders.pkl"
    )

    classification_features = joblib.load(
        "models/classification_features.pkl"
    )

    regression_features = joblib.load(
        "models/regression_features.pkl"
    )

    return (
        classification_model,
        regression_model,
        classification_encoders,
        regression_encoders,
        classification_features,
        regression_features
    )


# ==================================================
# PAGE
# ==================================================

def prediction_page(df):

    (
        classification_model,
        regression_model,
        classification_encoders,
        regression_encoders,
        classification_features,
        regression_features,
    ) = load_models()

    st.title("🎯 Airbnb Demand & Revenue Prediction")

    st.markdown(
        """
        Predict Airbnb listing demand and expected annual revenue.
        """
    )

    st.divider()

    # ==================================================
    # LOCATION
    # ==================================================

    col1, col2, col3 = st.columns(3)

    with col1:

        state = st.selectbox(
            "State",
            sorted(df["state"].unique())
        )

    with col2:

        districts = sorted(
            df[
                df["state"] == state
            ]["district"].unique()
        )

        district = st.selectbox(
            "District",
            districts
        )

    with col3:

        cities = sorted(
            df[
                (df["state"] == state)
                &
                (df["district"] == district)
            ]["city"].unique()
        )

        city = st.selectbox(
            "City",
            cities
        )

    st.divider()

    # ==================================================
    # PROPERTY DETAILS
    # ==================================================

    col1, col2 = st.columns(2)

    with col1:

        property_type = st.selectbox(
            "Property Type",
            sorted(df["property_type"].unique())
        )

        bedrooms = st.slider(
            "Bedrooms",
            1,
            10,
            2
        )

        bathrooms = st.slider(
            "Bathrooms",
            1,
            10,
            2
        )

        guest_capacity = st.slider(
            "Guest Capacity",
            1,
            20,
            4
        )

        distance_center_km = st.slider(
            "Distance From Center",
            0.5,
            25.0,
            5.0
        )

    with col2:

        price = st.number_input(
            "Price Per Night (₹)",
            500,
            50000,
            4000
        )

        cleaning_fee = st.number_input(
            "Cleaning Fee (₹)",
            0,
            10000,
            500
        )

        airport_distance = st.slider(
            "Airport Distance (km)",
            1,
            50,
            10
        )

        tourism_score = st.slider(
            "Tourism Score",
            1,
            10,
            7
        )

    st.divider()

    # ==================================================
    # HOST DETAILS
    # ==================================================

    col1, col2 = st.columns(2)

    with col1:

        host_response_rate = st.slider(
            "Host Response Rate",
            0,
            100,
            90
        )

        host_years = st.slider(
            "Host Experience (Years)",
            0,
            20,
            5
        )

        superhost = st.selectbox(
            "Superhost",
            [0, 1]
        )

    with col2:

        review_score = st.slider(
            "Review Score",
            1.0,
            5.0,
            4.5,
            0.1
        )

        reviews_count = st.number_input(
            "Reviews Count",
            0,
            10000,
            100
        )

        instant_book = st.selectbox(
            "Instant Book",
            [0, 1]
        )

    st.divider()

    photo_count = st.slider(
        "Photo Count",
        5,
        50,
        20
    )

    amenities_count = st.slider(
        "Amenities Count",
        5,
        50,
        20
    )

    min_nights = st.slider(
        "Minimum Nights",
        1,
        30,
        2
    )

    # ==================================================
    # PREDICT BUTTON
    # ==================================================

    if st.button("🚀 Predict"):

        location_row = df[
            (df["state"] == state)
            &
            (df["district"] == district)
            &
            (df["city"] == city)
        ].iloc[0]

        row = pd.DataFrame([{

            "state": state,
            "district": district,
            "city": city,

            "latitude": location_row["latitude"],
            "longitude": location_row["longitude"],

            "airport_distance_km": airport_distance,
            "tourism_score": tourism_score,

            "weekend_destination":
            location_row["weekend_destination"],

            "business_hub":
            location_row["business_hub"],

            "property_type": property_type,

            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "guest_capacity": guest_capacity,

            "distance_center_km":
            distance_center_km,

            "price_per_night_inr": price,
            "cleaning_fee_inr": cleaning_fee,

            "superhost": superhost,
            "host_response_rate":
            host_response_rate,
            "host_years": host_years,

            "photo_count": photo_count,
            "amenities_count": amenities_count,

            "instant_book": instant_book,
            "min_nights": min_nights,

            "review_score": review_score,
            "reviews_count": reviews_count

        }])

        # ==========================================
        # ENGINEERED FEATURES
        # ==========================================

        row["price_per_guest"] = (
            row["price_per_night_inr"] /
            row["guest_capacity"]
        )

        row["amenities_per_bedroom"] = (
            row["amenities_count"] /
            row["bedrooms"]
        )

        row["photos_per_bedroom"] = (
            row["photo_count"] /
            row["bedrooms"]
        )

        row["bathrooms_per_bedroom"] = (
            row["bathrooms"] /
            row["bedrooms"]
        )

        row["review_score_weighted"] = (
            row["review_score"]
            *
            np.log1p(
                row["reviews_count"]
            )
        )

        row["location_quality_score"] = (
            row["tourism_score"] * 10
            -
            row["airport_distance_km"] * 0.5
        )

        row["listing_quality_score"] = (
            row["review_score"] * 25
            +
            row["amenities_count"] * 1.5
            +
            row["photo_count"] * 0.5
            +
            row["superhost"] * 15
            +
            row["instant_book"] * 10
        )

        if host_years <= 2:
            level = "Beginner"
        elif host_years <= 5:
            level = "Intermediate"
        elif host_years <= 10:
            level = "Experienced"
        else:
            level = "Expert"

        row["host_experience_level"] = level

        row["location_type"] = (
            "Tourist"
            if row[
                "weekend_destination"
            ].iloc[0] == 1
            else "Business"
        )

        row["premium_listing"] = int(
            price > 6000
        )

        row["luxury_listing"] = int(
            price > 8000
            and amenities_count > 25
        )

        # ==========================================
        # CLASSIFICATION
        # ==========================================

        class_df = row.copy()

        for col, encoder in classification_encoders.items():

            if col in class_df.columns:

                try:
                    class_df[col] = encoder.transform(
                        class_df[col].astype(str)
                    )

                except Exception:
                    class_df[col] = 0

        for feature in classification_features:

            if feature not in class_df.columns:
                class_df[feature] = 0

        class_df = class_df[
            classification_features
        ]

        demand_probability = (
            classification_model
            .predict_proba(class_df)[0][1]
        )

        demand_prediction = (
            classification_model
            .predict(class_df)[0]
        )

        # ==========================================
        # REGRESSION
        # ==========================================

        reg_df = row.copy()

        for col, encoder in regression_encoders.items():

            if col in reg_df.columns:

                try:
                    reg_df[col] = encoder.transform(
                        reg_df[col].astype(str)
                    )

                except Exception:
                    reg_df[col] = 0

        for feature in regression_features:

            if feature not in reg_df.columns:
                reg_df[feature] = 0

        reg_df = reg_df[
            regression_features
        ]

        revenue = float(
            regression_model.predict(reg_df)[0]
        )

        quality_score = float(
            row[
                "listing_quality_score"
            ].iloc[0]
        )

        # ==========================================
        # RESULTS
        # ==========================================

        st.success(
            "Prediction Complete ✅"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.subheader(
                "Demand Probability"
            )

            st.progress(
                float(demand_probability)
            )

            st.metric(
                "Demand Score",
                f"{demand_probability:.2%}"
            )

        with c2:

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=revenue,
                    title={
                        "text":
                        "Predicted Annual Revenue (₹)"
                    },
                    gauge={
                        "bar": {
                            "color": "#A8C3A1"
                        }
                    }
                )
            )

            st.plotly_chart(
                gauge,
                width="stretch"
            )

        st.metric(
            "Property Quality Score",
            f"{quality_score:.0f}/200"
        )

        if demand_prediction == 1:

            st.success(
                "🔥 High Demand Listing"
            )

        else:

            st.warning(
                "⚠ Moderate Demand Listing"
            )

        # ==========================================
        # AI INSIGHTS
        # ==========================================

        st.subheader(
            "💡 AI Insights"
        )

        insights = []

        if review_score > 4.5:
            insights.append(
                "Excellent review score."
            )

        if amenities_count > 25:
            insights.append(
                "Strong amenity offering."
            )

        if superhost == 1:
            insights.append(
                "Superhost status boosts demand."
            )

        if airport_distance > 25:
            insights.append(
                "Far from airport may reduce demand."
            )

        if tourism_score >= 8:
            insights.append(
                "Strong tourism potential."
            )

        if not insights:
            insights.append(
                "Listing appears balanced."
            )

        for item in insights:
            st.info(item)

        st.divider()

        # ==========================================
        # EXECUTIVE SUMMARY
        # ==========================================

        st.subheader(
            "📊 Executive Summary"
        )

        st.success(
            f"""
Location: {city}, {state}

Predicted Revenue: ₹{revenue:,.0f}

Demand Probability: {demand_probability:.2%}

Quality Score: {quality_score:.0f}/200
"""
        )

        # ==========================================
        # DOWNLOAD REPORT
        # ==========================================

        st.subheader(
            "📥 Download Prediction Report"
        )

        report = pd.DataFrame({

            "Metric": [
                "State",
                "District",
                "City",
                "Predicted Revenue",
                "Demand Probability",
                "Quality Score",
                "Tourism Score"
            ],

            "Value": [
                state,
                district,
                city,
                round(revenue, 2),
                round(
                    demand_probability * 100,
                    2
                ),
                round(
                    quality_score,
                    2
                ),
                tourism_score
            ]

        })

        csv = report.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="📄 Download CSV Report",
            data=csv,
            file_name=f"{city}_prediction_report.csv",
            mime="text/csv"
        )