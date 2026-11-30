import streamlit as st
import pandas as pd
import joblib


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="Airbnb Intelligence Platform",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
[data-testid="stSidebarNav"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# PASTEL THEME CSS
# ==========================================

st.markdown("""
<style>

/* Main Background */
.main {
    background-color: #FAFAFA;
}

/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#F4F6F8;
}

/* Metric Cards */
div[data-testid="metric-container"]{
    background-color:#FFFFFF;
    border:1px solid #E5E7EB;
    border-radius:15px;
    padding:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.05);
}

/* Buttons */
.stButton > button{
    background-color:#484848;
    color:white;
    border:none;
    border-radius:10px;
    padding:0.5rem 1rem;
}

/* Main Titles */
h1 {
    background: #FF5A5F;
    color: #FAFAFA !important;
    padding: 15px 20px;
    border-radius: 12px;
    margin: 10px 0 20px 0;
    box-shadow: 0 4px 10px rgba(0,0,0,0.08);
}

/* Headers */
h2 {
    background: #FF385C;
    color: #FAFAFA !important;
    padding: 12px 18px;
    border-radius: 10px;
    margin: 15px 0;
    border-left: 6px solid #6AA9FF;
}

/* Subheaders */
h3 {
    background: #00A699;
    color: #FAFAFA !important;
    padding: 10px 15px;
    border-radius: 8px;
    margin: 12px 0;
    border-left: 5px solid #FF9B61;
}
/* Progress Bar */
.stProgress > div > div{
    background-color:#B8E3D1;
}

/* Tables */
[data-testid="stDataFrame"]{
    border-radius:10px;
}

/* Alerts */
[data-testid="stAlert"]{
    border-radius:12px;
}

/* Colored Heading Block */
.heading-block{
    background: #A8C3A1;
    color: white;
    padding: 12px 20px;
    border-radius: 12px;
    font-size: 22px;
    font-weight: 600;
    margin-top: 15px;
    margin-bottom: 15px;
}

/* Section Block */
.section-block{
    background: #CFE8FF;
    color: #333333;
    padding: 10px 15px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: 600;
    margin-top: 10px;
    margin-bottom: 10px;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(
        "data/airbnb_featured_dataset.csv"
    )

try:
    df = load_data()

except Exception as e:

    st.error(
        f"Failed to load dataset: {e}"
    )

    st.stop()

# ==========================================
# LOAD MODELS
# ==========================================

@st.cache_resource
def load_models():

    regression_model = joblib.load(
        "models/revenue_xgb_model.pkl"
    )

    classification_model = joblib.load(
        "models/high_demand_xgb.pkl"
    )

    classification_features = joblib.load(
        "models/classification_features.pkl"
    )

    regression_features = joblib.load(
        "models/regression_features.pkl"
    )

    classification_encoders = joblib.load(
        "models/label_encoders.pkl"
    )

    regression_encoders = joblib.load(
        "models/revenue_label_encoders.pkl"
    )

    return (
        regression_model,
        classification_model,
        classification_features,
        regression_features,
        classification_encoders,
        regression_encoders
    )

try:

    (
        regression_model,
        classification_model,
        classification_features,
        regression_features,
        classification_encoders,
        regression_encoders
    ) = load_models()

except Exception as e:

    st.warning(
        f"Model files not found: {e}"
    )

    regression_model = None
    classification_model = None

    classification_features = None
    regression_features = None

    classification_encoders = None
    regression_encoders = None

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏠 Airbnb Intelligence")
st.sidebar.markdown("---")

# ==========================================
# NAVIGATION
# ==========================================

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🎯 Prediction",
        "🗺️ Location Analytics",
        "📈 What-If Analysis",
        "🧠 Insights",
        "💡 Recommendations",
        "🏆 Leaderboard"
    ]
)

st.sidebar.markdown("---")

# ==========================================
# LOCATION FILTERS
# ==========================================

st.sidebar.subheader("📍 Filters")

# ---------------------------
# STATE FILTER
# ---------------------------

states = sorted(
    df["state"]
    .dropna()
    .unique()
)

selected_state = st.sidebar.selectbox(
    "State",
    ["All States"] + list(states)
)

# ---------------------------
# DISTRICT FILTER
# ---------------------------

if selected_state == "All States":

    districts = sorted(
        df["district"]
        .dropna()
        .unique()
    )

else:

    districts = sorted(
        df[
            df["state"] == selected_state
        ]["district"]
        .dropna()
        .unique()
    )

selected_district = st.sidebar.selectbox(
    "District",
    ["All Districts"] + list(districts)
)

# ---------------------------
# CITY FILTER
# ---------------------------

city_df = df.copy()

if selected_state != "All States":

    city_df = city_df[
        city_df["state"] == selected_state
    ]

if selected_district != "All Districts":

    city_df = city_df[
        city_df["district"] == selected_district
    ]

cities = sorted(
    city_df["city"]
    .dropna()
    .unique()
)

selected_city = st.sidebar.selectbox(
    "City",
    ["All Cities"] + list(cities)
)

# ==========================================
# APPLY FILTERS
# ==========================================

filtered_df = df.copy()

if selected_state != "All States":

    filtered_df = filtered_df[
        filtered_df["state"] == selected_state
    ]

if selected_district != "All Districts":

    filtered_df = filtered_df[
        filtered_df["district"] == selected_district
    ]

if selected_city != "All Cities":

    filtered_df = filtered_df[
        filtered_df["city"] == selected_city
    ]

# ==========================================
# FILTER SUMMARY
# ==========================================

st.sidebar.markdown("---")

st.sidebar.metric(
    "Listings Found",
    len(filtered_df)
)

# ==========================================
# ROUTING
# ==========================================

if page == "🏠 Dashboard":

    from pages.dashboard import dashboard_page

    dashboard_page(filtered_df)

elif page == "🎯 Prediction":

    from pages.prediction import prediction_page

    prediction_page(df)

elif page == "🗺️ Location Analytics":

    from pages.location_analytics import (
        location_analytics_page
    )

    location_analytics_page(filtered_df)

elif page == "📈 What-If Analysis":

    from pages.what_if_analysis import (
        what_if_page
    )

    what_if_page(df)

elif page == "🧠 Insights":

    from pages.model_insights import (
        model_insights_page
    )

    if (
        regression_model is not None
        and classification_model is not None
        and classification_features is not None
        and regression_features is not None
        and classification_encoders is not None
        and regression_encoders is not None
    ):

        model_insights_page(
            regression_model,
            classification_model,
            df,
            classification_features,
            regression_features,
            classification_encoders,
            regression_encoders
        )

    else:

        st.error(
            """
Required model files are missing:

- revenue_xgb_model.pkl
- high_demand_xgb.pkl

- classification_features.pkl
- regression_features.pkl

- label_encoders.pkl
- revenue_label_encoders.pkl
"""
        )

elif page == "💡 Recommendations":

    from pages.recommendations import (
        recommendations_page
    )

    recommendations_page(filtered_df)

elif page == "🏆 Leaderboard":

    from pages.leaderboard import (
        leaderboard_page
    )

    leaderboard_page(filtered_df)

elif page == "📋 About Project":

    from pages.about import (
        about_page
    )

    about_page()