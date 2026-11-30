import pandas as pd
import numpy as np

# ==================================================
# LOAD DATA
# ==================================================

INPUT_FILE = "airbnb_india_raw_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("RAW DATASET INFO")
print("=" * 60)
print("Initial Shape:", df.shape)

# ==================================================
# REMOVE DUPLICATES
# ==================================================

duplicates = df.duplicated().sum()
print(f"\nExact Duplicate Rows: {duplicates}")

df.drop_duplicates(inplace=True)

# listing_id must be unique; keep the first occurrence as a safety net
id_dups = df["listing_id"].duplicated().sum()
print(f"Duplicate listing_id Remaining: {id_dups}")
df = df.drop_duplicates(subset="listing_id", keep="first").reset_index(drop=True)

# ==================================================
# STANDARDIZE TEXT FIELDS
# ==================================================

# State / district / property type: only whitespace issues
for col in ["state", "district", "property_type", "sentiment_label"]:
    df[col] = df[col].astype("string").str.strip()

# City: the raw data contains lowercase ("mumbai"), uppercase with trailing
# spaces ("MUMBAI ") and the correct form. .title() would break names like
# "OMR", "T Nagar" and "Rann of Kutch", so we map every variant back to its
# most frequent (correct) spelling instead.
raw_city = df["city"].astype("string").str.strip()
city_key = raw_city.str.lower()

canonical_city = (
    pd.DataFrame({"key": city_key, "raw": raw_city})
    .groupby("key")["raw"]
    .agg(lambda s: s.value_counts().idxmax())
)

fixed_cities = (raw_city != city_key.map(canonical_city)).sum()
print(f"City names standardized: {fixed_cities}")

df["city"] = city_key.map(canonical_city)

# ==================================================
# REPAIR REVIEW COUNTS & SENTIMENT COLUMNS
# ==================================================

# positive + neutral + negative reviews always add up to the true review count,
# and these three columns have no missing values. So we use them to repair
# reviews_count where it is missing or hit by the 3000-10000 outlier injection.

split_cols = ["positive_reviews", "neutral_reviews", "negative_reviews"]
review_split_total = df[split_cols].sum(axis=1)

bad_review_count = (
    df["reviews_count"].isna()
    | (df["reviews_count"] > review_split_total + 5)
)
print(f"reviews_count repaired from sentiment split: {bad_review_count.sum()}")

df.loc[bad_review_count, "reviews_count"] = review_split_total[bad_review_count]

df["has_reviews"] = (df["reviews_count"] > 0).astype(int)

# Sentiment score: NaN in raw data for listings with no reviews -> neutral (0)
df["avg_sentiment_score"] = np.where(
    df["reviews_count"] > 0,
    (df["positive_reviews"] - df["negative_reviews"])
    / df["reviews_count"].clip(lower=1),
    0.0,
).round(3)

df.loc[df["reviews_count"] == 0, "sentiment_label"] = "No Reviews"

# ==================================================
# ANOMALY CORRECTION (guest_capacity / bedrooms)
# ==================================================

# Generator caps legitimate capacity at 14. The injected anomalies have
# capacity 20-49 AND a wrong bedroom count (1-2). Bathrooms stay within +/-1 of
# the true bedrooms, so we use them to rebuild both fields.

anomaly_mask = df["guest_capacity"] > 14
print(f"Capacity/bedroom anomalies fixed: {anomaly_mask.sum()}")

typical_bedrooms = (
    df.loc[~anomaly_mask]
    .groupby("property_type")["bedrooms"]
    .median()
)

estimated_bedrooms = df["bathrooms"].where(
    df["bathrooms"].notna(),
    df["property_type"].map(typical_bedrooms)
)

estimated_bedrooms = (
    estimated_bedrooms.round().clip(1, 6)
)

df.loc[anomaly_mask, "bedrooms"] = estimated_bedrooms[anomaly_mask]
df.loc[anomaly_mask, "guest_capacity"] = (
    (estimated_bedrooms[anomaly_mask] * 2 + 1).clip(1, 14)
)

# ==================================================
# MISSING VALUE HANDLING
# ==================================================

print("\nMissing values before imputation:")
print(df.isnull().sum()[df.isnull().sum() > 0])


def fill_group_median(frame, col, by):
    """Fill NaNs with the median of the group, falling back to global median."""
    group_median = frame.groupby(by)[col].transform("median")
    frame[col] = frame[col].fillna(group_median).fillna(frame[col].median())


# Context-aware imputation (better than one global median)
fill_group_median(df, "bathrooms", "bedrooms")
fill_group_median(df, "host_response_rate", "superhost")
fill_group_median(df, "photo_count", "superhost")
fill_group_median(df, "amenities_count", "superhost")
fill_group_median(df, "host_years", "superhost")

# review_score: use the sentiment label of the listing to pick a realistic value.
# (Positive listings are rated >= 4.2, Neutral 3.5-4.2, Negative < 3.5.)
reviewed = df["has_reviews"] == 1

label_median = (
    df.loc[reviewed & df["review_score"].notna()]
    .groupby("sentiment_label")["review_score"]
    .median()
)

missing_score_reviewed = df["review_score"].isna() & reviewed
df.loc[missing_score_reviewed, "review_score"] = (
    df.loc[missing_score_reviewed, "sentiment_label"].map(label_median)
)

# Listings with no reviews have no real rating: use the overall median and
# rely on the has_reviews flag so models can tell the difference.
overall_rating = df.loc[reviewed, "review_score"].median()
df["review_score"] = df["review_score"].fillna(overall_rating)

# Generic fallback for anything still missing
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

categorical_cols = df.select_dtypes(include=["object", "string"]).columns

for col in categorical_cols:
    if df[col].isna().any():
        df[col] = df[col].fillna(df[col].mode()[0])

# ==================================================
# NEGATIVE VALUE HANDLING
# ==================================================

# NOTE: net_profit_inr, annual_cost_inr growth and avg_sentiment_score are
# allowed to be negative, so they are NOT in this list.

non_negative_cols = [
    "bedrooms",
    "bathrooms",
    "guest_capacity",
    "distance_center_km",
    "airport_distance_km",
    "price_per_night_inr",
    "cleaning_fee_inr",
    "host_response_rate",
    "host_years",
    "photo_count",
    "amenities_count",
    "min_nights",
    "review_score",
    "reviews_count",
    "positive_reviews",
    "neutral_reviews",
    "negative_reviews",
    "occupancy_rate_pct",
    "annual_revenue_inr",
    "annual_cost_inr",
    "tourism_score",
]

for col in non_negative_cols:
    if col in df.columns:
        df.loc[df[col] < 0, col] = np.nan
        df[col] = df[col].fillna(df[col].median())

# ==================================================
# DATA TYPE FIXES
# ==================================================

integer_cols = [
    "bedrooms",
    "bathrooms",
    "guest_capacity",
    "superhost",
    "host_response_rate",
    "photo_count",
    "amenities_count",
    "instant_book",
    "min_nights",
    "reviews_count",
    "positive_reviews",
    "neutral_reviews",
    "negative_reviews",
    "weekend_destination",
    "business_hub",
    "tourism_score",
    "has_reviews",
    "high_demand",
    "is_profitable",
]

for col in integer_cols:
    if col in df.columns:
        df[col] = df[col].round().astype(int)

# ==================================================
# BUSINESS RULE VALIDATION
# ==================================================

df["bedrooms"] = df["bedrooms"].clip(lower=1)
df["bathrooms"] = df["bathrooms"].clip(lower=1)
df["guest_capacity"] = df["guest_capacity"].clip(lower=1)
df["distance_center_km"] = df["distance_center_km"].clip(lower=0.1)
df["airport_distance_km"] = df["airport_distance_km"].clip(lower=0.1)
df["price_per_night_inr"] = df["price_per_night_inr"].clip(lower=500)
df["cleaning_fee_inr"] = df["cleaning_fee_inr"].clip(lower=0)
df["host_response_rate"] = df["host_response_rate"].clip(0, 100)
df["host_years"] = df["host_years"].clip(lower=0)
df["photo_count"] = df["photo_count"].clip(lower=1)
df["amenities_count"] = df["amenities_count"].clip(lower=1)
df["review_score"] = df["review_score"].clip(1, 5)
df["reviews_count"] = df["reviews_count"].clip(lower=0)
df["occupancy_rate_pct"] = df["occupancy_rate_pct"].clip(0, 100).round(2)
df["annual_revenue_inr"] = df["annual_revenue_inr"].clip(lower=0)
df["tourism_score"] = df["tourism_score"].clip(1, 10)

# Growth can be negative (declining listing) but cannot fall below -100%
df["revenue_growth_yoy_pct"] = df["revenue_growth_yoy_pct"].clip(lower=-100)

# ==================================================
# LATITUDE / LONGITUDE VALIDATION
# ==================================================

# Restrict to India's bounding box (not just the global valid range)
df["latitude"] = df["latitude"].clip(6, 37)
df["longitude"] = df["longitude"].clip(68, 98)

# ==================================================
# FINANCIAL CONSISTENCY
# ==================================================

# Revenue outliers were injected by multiplying annual_revenue_inr by 4-9x,
# but annual_cost_inr and net_profit_inr were left untouched.
# Since net_profit = revenue - cost, the true revenue can be recovered exactly.

expected_revenue = df["net_profit_inr"] + df["annual_cost_inr"]
revenue_mismatch = (df["annual_revenue_inr"] - expected_revenue).abs() > 1

print(f"\nRevenue outliers corrected via profit + cost: {revenue_mismatch.sum()}")

df.loc[revenue_mismatch, "annual_revenue_inr"] = expected_revenue[revenue_mismatch]

# ==================================================
# OUTLIER TREATMENT
# ==================================================

# Price was inflated 5-14x for ~2% of listings. Prices differ a lot between
# cities (Colaba vs Ghaziabad), so outliers are detected per city on a log
# scale instead of using one global IQR.

log_price = np.log(df["price_per_night_inr"])
by_city = log_price.groupby(df["city"])

q1 = by_city.transform(lambda s: s.quantile(0.25))
q3 = by_city.transform(lambda s: s.quantile(0.75))
iqr = q3 - q1

lower = np.exp(q1 - 1.5 * iqr)
upper = np.exp(q3 + 1.5 * iqr)

price_outliers = (
    (df["price_per_night_inr"] > upper)
    | (df["price_per_night_inr"] < lower)
)
print(f"Price outliers capped (per city): {price_outliers.sum()}")

df["price_per_night_inr"] = df["price_per_night_inr"].clip(lower, upper).round()

# ==================================================
# RECOMPUTE DERIVED TARGETS / FLAGS
# ==================================================

df["net_profit_inr"] = df["annual_revenue_inr"] - df["annual_cost_inr"]
df["is_profitable"] = (df["net_profit_inr"] > 0).astype(int)

# Occupancy had extra noise added after high_demand was first computed
df["high_demand"] = (df["occupancy_rate_pct"] >= 75).astype(int)

# ==================================================
# SAFE FEATURE ENGINEERING
# ==================================================

df["price_per_guest"] = (
    df["price_per_night_inr"] / df["guest_capacity"].clip(lower=1)
)

df["amenities_per_bedroom"] = (
    df["amenities_count"] / df["bedrooms"].clip(lower=1)
)

df["photos_per_bedroom"] = (
    df["photo_count"] / df["bedrooms"].clip(lower=1)
)

df["bathrooms_per_bedroom"] = (
    df["bathrooms"] / df["bedrooms"].clip(lower=1)
)

df["revenue_per_review"] = (
    df["annual_revenue_inr"] / (df["reviews_count"] + 1)
)

df["revenue_per_guest"] = (
    df["annual_revenue_inr"] / df["guest_capacity"].clip(lower=1)
)

df["revenue_per_bedroom"] = (
    df["annual_revenue_inr"] / df["bedrooms"].clip(lower=1)
)

df["distance_to_airport_ratio"] = (
    df["airport_distance_km"] / (df["distance_center_km"] + 1)
)

df["tourism_revenue_score"] = (
    df["tourism_score"] * np.log1p(df["annual_revenue_inr"])
)

df["review_score_weighted"] = (
    df["review_score"] * np.log1p(df["reviews_count"])
)

df["location_quality_score"] = (
    (df["tourism_score"] * 10) - (df["airport_distance_km"] * 0.5)
)

df["listing_quality_score"] = (
    df["review_score"] * 25
    + df["amenities_count"] * 1.5
    + df["photo_count"] * 0.5
    + df["superhost"] * 15
    + df["instant_book"] * 10
)

# ---------- Review sentiment features ----------

safe_reviews = df["reviews_count"].clip(lower=1)

df["positive_review_ratio"] = (df["positive_reviews"] / safe_reviews).round(4)
df["negative_review_ratio"] = (df["negative_reviews"] / safe_reviews).round(4)

# ---------- Profitability features ----------

df["profit_margin_pct"] = (
    df["net_profit_inr"] / df["annual_revenue_inr"].clip(lower=1) * 100
).round(2)

df["cost_to_revenue_ratio"] = (
    df["annual_cost_inr"] / df["annual_revenue_inr"].clip(lower=1)
).round(4)

# ==================================================
# CATEGORICAL FEATURES
# ==================================================

df["host_experience_level"] = pd.cut(
    df["host_years"],
    bins=[-1, 2, 5, 10, 100],
    labels=["Beginner", "Intermediate", "Experienced", "Expert"],
)

df["location_type"] = np.select(
    [
        df["weekend_destination"] == 1,
        df["business_hub"] == 1,
        df["tourism_score"] >= 7,
    ],
    ["Weekend Getaway", "Business Hub", "Tourist Hotspot"],
    default="Other",
)

region_map = {
    "Delhi": "North", "Haryana": "North", "Uttar Pradesh": "North",
    "Punjab": "North", "Chandigarh": "North", "Himachal Pradesh": "North",
    "Uttarakhand": "North", "Jammu and Kashmir": "North", "Ladakh": "North",
    "Rajasthan": "West", "Gujarat": "West", "Maharashtra": "West", "Goa": "West",
    "Karnataka": "South", "Telangana": "South", "Tamil Nadu": "South",
    "Kerala": "South", "Puducherry": "South", "Andhra Pradesh": "South",
    "West Bengal": "East", "Odisha": "East", "Bihar": "East",
    "Sikkim": "North-East", "Assam": "North-East", "Meghalaya": "North-East",
    "Madhya Pradesh": "Central",
}

df["region"] = df["state"].map(region_map).fillna("Other")

df["rating_category"] = pd.cut(
    df["review_score"],
    bins=[0, 3.5, 4.2, 5.0],
    labels=["Poor", "Average", "Good"],
    include_lowest=True,
)

# ==================================================
# PREMIUM FLAGS
# ==================================================

premium_threshold = df["price_per_night_inr"].quantile(0.75)

df["premium_listing"] = np.where(
    df["price_per_night_inr"] >= premium_threshold, 1, 0
)

df["luxury_listing"] = np.where(
    (df["price_per_night_inr"] > 8000) & (df["amenities_count"] > 25), 1, 0
)

# ==================================================
# AGGREGATED FEATURES
# ==================================================

for level in ["state", "district", "city"]:

    grp = df.groupby(level)

    df[f"{level}_avg_revenue"] = grp["annual_revenue_inr"].transform("mean")
    df[f"{level}_avg_occupancy"] = grp["occupancy_rate_pct"].transform("mean")

df["city_avg_profit"] = df.groupby("city")["net_profit_inr"].transform("mean")
df["city_avg_review_score"] = df.groupby("city")["review_score"].transform("mean")
df["city_negative_review_rate"] = (
    df.groupby("city")["negative_review_ratio"].transform("mean")
)
df["city_listing_count"] = df.groupby("city")["listing_id"].transform("count")

# ==================================================
# FINAL VALIDATION
# ==================================================

print("\nMissing Values Remaining")
print(df.isnull().sum().sum())

print("\nDuplicate Rows Remaining")
print(df.duplicated().sum())

print("\nUnique States / Districts / Cities")
print(df["state"].nunique(), "/", df["district"].nunique(), "/", df["city"].nunique())

print("\nSentiment Label Distribution")
print(df["sentiment_label"].value_counts(normalize=True).round(3))

print("\nProfitable Listings: {:.1f}%".format(df["is_profitable"].mean() * 100))

print("\nShape After Cleaning")
print(df.shape)

# ==================================================
# SAVE
# ==================================================

OUTPUT_FILE = "airbnb_cleaned_dataset.csv"

df.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 60)
print("DATA CLEANING COMPLETED")
print("=" * 60)
print(f"Saved: {OUTPUT_FILE}")

print("\nSample Records")
print(df.head())
