import numpy as np
import pandas as pd

# ==================================================
# LOAD CLEAN DATA
# ==================================================

INPUT_FILE = "data/airbnb_cleaned_dataset.csv"
OUTPUT_FILE = "data/airbnb_featured_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("FEATURE ENGINEERING STARTED")
print("=" * 60)

print("Initial Shape:", df.shape)

# ==================================================
# SCHEMA CHECK (columns produced by data_generator.py)
# ==================================================

REQUIRED_COLUMNS = [
    "listing_id", "state", "district", "city",
    "airport_distance_km", "tourism_score", "weekend_destination",
    "business_hub", "property_type", "bedrooms", "bathrooms",
    "guest_capacity", "distance_center_km", "price_per_night_inr",
    "cleaning_fee_inr", "superhost", "host_response_rate", "host_years",
    "photo_count", "amenities_count", "instant_book", "min_nights",
    "review_score", "reviews_count", "positive_reviews", "neutral_reviews",
    "negative_reviews", "avg_sentiment_score", "occupancy_rate_pct",
    "annual_revenue_inr", "annual_cost_inr", "net_profit_inr",
    "revenue_growth_yoy_pct", "is_profitable", "high_demand",
]

missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]

if missing_cols:
    raise ValueError(f"Input file is missing columns: {missing_cols}")

# ==================================================
# SAFETY NET FOR RAW-DATA ISSUES
# (the generator injects duplicates, inconsistent city
#  names, anomalous guest counts, bad review counts)
# ==================================================

# 1% duplicated rows -> would leak across train/test split
df = df.drop_duplicates(subset="listing_id").reset_index(drop=True)

# "goa", "GOA " ... -> canonical spelling (most frequent form wins)
city_key = df["city"].astype(str).str.strip().str.lower()

city_canonical = (
    df.groupby(city_key)["city"]
    .agg(lambda s: s.astype(str).str.strip().value_counts().idxmax())
)

df["city"] = city_key.map(city_canonical)

# reviews_count has NaNs and 3000-10000 outliers in the raw data,
# but positive + neutral + negative is always the true total
review_parts = [
    "positive_reviews",
    "neutral_reviews",
    "negative_reviews"
]

df[review_parts] = df[review_parts].fillna(0)

df["reviews_count"] = df[review_parts].sum(axis=1)

df["has_reviews"] = (
    df["reviews_count"] > 0
).astype(int)

# 0-review listings (and ~6% random gaps) have no rating
df["review_score"] = (
    df["review_score"]
    .fillna(df["review_score"].median())
)

df["avg_sentiment_score"] = (
    df["avg_sentiment_score"]
    .fillna(0)
)

# ==================================================
# SAFE OPERATIONS
# ==================================================

df["bedrooms"] = (
    df["bedrooms"]
    .clip(lower=1)
)

# generator: bathrooms = bedrooms +/- 1
df["bathrooms"] = (
    df["bathrooms"]
    .fillna(df["bedrooms"])
    .clip(lower=1)
)

# generator caps real guest_capacity at 14; 20-50 are injected anomalies
bad_capacity = df["guest_capacity"] > 14

df.loc[bad_capacity, "guest_capacity"] = (
    df.loc[bad_capacity, "bedrooms"] * 2 + 1
)

df["guest_capacity"] = (
    df["guest_capacity"]
    .clip(lower=1)
)

# ==================================================
# PRICE FEATURES
# ==================================================

df["cleaning_fee_ratio"] = (
    df["cleaning_fee_inr"]
    /
    (df["price_per_night_inr"] + 1)
)

df["price_per_guest"] = (
    df["price_per_night_inr"]
    /
    df["guest_capacity"]
)

df["price_per_bedroom"] = (
    df["price_per_night_inr"]
    /
    df["bedrooms"]
)

df["min_stay_price"] = (
    df["price_per_night_inr"]
    * df["min_nights"]
)

df["sentiment_quality_score"] = (
    df["avg_sentiment_score"]
    *
    np.log1p(df["reviews_count"])
)

# ==================================================
# PROPERTY FEATURES
# ==================================================

df["room_density"] = (
    df["guest_capacity"]
    /
    df["bedrooms"]
)

df["amenity_density"] = (
    df["amenities_count"]
    /
    df["guest_capacity"]
)

df["photo_density"] = (
    df["photo_count"]
    /
    df["guest_capacity"]
)

# ==================================================
# HOST FEATURES
# ==================================================

df["response_review_score"] = (
    df["host_response_rate"]
    *
    df["review_score"]
)

df["host_trust_score"] = (
    (
        df["host_response_rate"] * 0.4
    )
    +
    (
        df["review_score"] * 20 * 0.4
    )
    +
    (
        df["host_years"] * 2
    )
)

# ==================================================
# LOCATION FEATURES
# ==================================================

df["tourism_airport_score"] = (
    df["tourism_score"]
    /
    (
        df["airport_distance_km"]
        + 1
    )
)

df["city_center_accessibility"] = (
    100
    /
    (
        df["distance_center_km"]
        + 1
    )
)

df["location_popularity_score"] = (
    df["tourism_score"] * 10
    +
    df["weekend_destination"] * 20
    +
    df["business_hub"] * 15
)

df["location_strength_score"] = (
    df["tourism_score"] * 2
    +
    df["weekend_destination"] * 10
    +
    df["business_hub"] * 10
)

df["location_quality_score"] = (
    df["tourism_score"] * 10
    + df["weekend_destination"] * 15
    + df["business_hub"] * 10
    + df["city_center_accessibility"] * 0.5
)

# ==================================================
# DEMAND FEATURES
# ==================================================

df["review_demand_score"] = (
    df["review_score"]
    *
    np.log1p(df["reviews_count"])
)

df["booking_convenience_score"] = (
    df["instant_book"] * 40
    +
    (
        df["host_response_rate"]
        * 0.6
    )
)

df["property_popularity_score"] = (
    (
        df["amenities_count"] * 2
    )
    +
    (
        df["photo_count"] * 1
    )
    +
    (
        df["review_score"] * 20
    )
)

df["demand_index"] = (
    df["review_score"] * 20
    + df["tourism_score"] * 10
    + df["amenities_count"] * 1
    + df["photo_count"] * 0.5
    + df["superhost"] * 20
    + df["instant_book"] * 15
)

# ==================================================
# QUALITY SCORES
# ==================================================

df["listing_quality_score"] = (
    df["review_score"] * 20
    + df["amenities_count"] * 1.5
    + df["photo_count"] * 0.5
)

df["overall_quality_score"] = (
    df["listing_quality_score"]
    + df["location_quality_score"]
    + df["host_trust_score"]
) / 3

df["reviews_per_year"] = (
    df["reviews_count"]
    /
    (
        df["host_years"] + 1
    )
)

# ==================================================
# SENTIMENT FEATURES
# (denominator = real review total, not reviews_count + 1)
# ==================================================

review_total = df["reviews_count"].clip(lower=1)

df["positive_review_ratio"] = (
    df["positive_reviews"]
    /
    review_total
)

df["neutral_review_ratio"] = (
    df["neutral_reviews"]
    /
    review_total
)

df["negative_review_ratio"] = (
    df["negative_reviews"]
    /
    review_total
)

df["sentiment_strength"] = (
    df["positive_reviews"]
    -
    df["negative_reviews"]
)

df["review_engagement_score"] = (
    np.log1p(df["reviews_count"])
    *
    np.abs(
        df["avg_sentiment_score"]
    )
)

# ==================================================
# INTERACTION FEATURES
# ==================================================

df["superhost_review_interaction"] = (
    df["superhost"]
    *
    df["review_score"]
)

df["superhost_amenity_interaction"] = (
    df["superhost"]
    *
    df["amenities_count"]
)

# ==================================================
# STATE / DISTRICT / CITY LISTING COUNTS
# ==================================================

df["state_listing_count"] = (
    df.groupby("state")["listing_id"]
    .transform("count")
)

df["district_listing_count"] = (
    df.groupby("district")["listing_id"]
    .transform("count")
)

df["city_listing_count"] = (
    df.groupby("city")["listing_id"]
    .transform("count")
)

# ==================================================
# PROPERTY / OCCUPANCY / REVENUE / PROFIT SEGMENTS
# ==================================================

df["property_segment"] = pd.cut(
    df["price_per_night_inr"],
    bins=[0, 2500, 5000, 8000, np.inf],
    labels=["Budget", "MidRange", "Premium", "Luxury"],
    include_lowest=True
)

df["occupancy_segment"] = pd.cut(
    df["occupancy_rate_pct"],
    bins=[0, 50, 70, 85, 100],
    labels=["Low", "Moderate", "High", "Very High"],
    include_lowest=True
)

df["revenue_segment"] = pd.qcut(
    df["annual_revenue_inr"],
    q=4,
    labels=["Low", "Medium", "High", "Elite"]
)

df["profit_segment"] = pd.qcut(
    df["net_profit_inr"],
    q=4,
    labels=["Low", "Medium", "High", "Elite"]
)

df["growth_segment"] = pd.cut(
    df["revenue_growth_yoy_pct"],
    bins=[-np.inf, 0, 5, 15, np.inf],
    labels=["Declining", "Stable", "Growing", "High Growth"]
)

# ==================================================
# TARGET-DERIVED FEATURES
# Built from revenue / profit / cost / occupancy.
# Useful for analysis & dashboards ONLY -- the training
# scripts drop every one of these to avoid leakage.
# ==================================================

df["high_revenue_flag"] = np.where(
    df["annual_revenue_inr"]
    >
    df["annual_revenue_inr"].median(),
    1,
    0
)

df["revenue_per_bedroom"] = (
    df["annual_revenue_inr"]
    /
    df["bedrooms"]
)

df["revenue_per_amenity"] = (
    df["annual_revenue_inr"]
    /
    (df["amenities_count"] + 1)
)

df["revenue_per_review"] = (
    df["annual_revenue_inr"]
    /
    (df["reviews_count"] + 1)
)

df["occupancy_revenue_ratio"] = (
    df["annual_revenue_inr"]
    /
    (df["occupancy_rate_pct"] + 1)
)

df["tourism_revenue_interaction"] = (
    df["tourism_score"]
    *
    df["annual_revenue_inr"]
)

df["profit_per_bedroom"] = (
    df["net_profit_inr"]
    /
    df["bedrooms"]
)

df["profit_per_review"] = (
    df["net_profit_inr"]
    /
    (df["reviews_count"] + 1)
)

df["growth_profit_score"] = (
    df["revenue_growth_yoy_pct"]
    *
    np.sign(df["net_profit_inr"])
)

df["profit_margin_pct"] = (
    df["net_profit_inr"]
    /
    (df["annual_revenue_inr"] + 1)
) * 100

df["cost_revenue_ratio"] = (
    df["annual_cost_inr"]
    /
    (df["annual_revenue_inr"] + 1)
)

df["state_avg_revenue"] = (
    df.groupby("state")["annual_revenue_inr"]
    .transform("mean")
)

df["city_avg_revenue"] = (
    df.groupby("city")["annual_revenue_inr"]
    .transform("mean")
)

df["state_avg_occupancy"] = (
    df.groupby("state")["occupancy_rate_pct"]
    .transform("mean")
)

df["city_avg_occupancy"] = (
    df.groupby("city")["occupancy_rate_pct"]
    .transform("mean")
)

# ==================================================
# CHECK
# ==================================================

print("\nFinal Shape:")

print(df.shape)

print(
    "\nTotal Columns:",
    len(df.columns)
)

inf_cols = [
    c for c in df.select_dtypes(include=[np.number]).columns
    if np.isinf(df[c]).any()
]

print("Columns containing inf:", inf_cols)

# ==================================================
# SAVE
# ==================================================

df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nSaved Successfully")

print(
    f"File: {OUTPUT_FILE}"
)

print(
    "\nFeature Engineering Completed"
)

print("=" * 60)
