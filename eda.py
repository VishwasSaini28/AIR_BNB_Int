import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ==========================================
# SETTINGS
# ==========================================

REPORT_DIR = "reports"
INPUT_FILE = "airbnb_cleaned_dataset.csv"

os.makedirs(REPORT_DIR, exist_ok=True)

sns.set_style("whitegrid")

plt.rcParams["figure.figsize"] = (10, 6)


def save_plot(name):

    plt.tight_layout()

    plt.savefig(
        f"{REPORT_DIR}/{name}.png",
        dpi=120,
        bbox_inches="tight"
    )

    plt.close()


def clip_top(series, q=0.99):
    """Cap extreme values (the data has injected price/revenue outliers)
    so one rogue listing doesn't flatten a whole chart."""
    return series.clip(upper=series.quantile(q))


def barh(series, title, name, size=(12, 8)):

    plt.figure(figsize=size)

    sns.barplot(
        x=series.values,
        y=series.index
    )

    plt.title(title)

    save_plot(name)


# ==========================================
# LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("EDA STARTED")
print("=" * 60)

# safety net: duplicates / inconsistent city spelling from the raw data
if "listing_id" in df.columns:

    df = df.drop_duplicates(
        subset="listing_id"
    ).reset_index(drop=True)

city_key = df["city"].astype(str).str.strip().str.lower()

city_canonical = (
    df.groupby(city_key)["city"]
    .agg(lambda s: s.astype(str).str.strip().value_counts().idxmax())
)

df["city"] = city_key.map(city_canonical)

# location averages used for analysis only (median = robust to outliers)
df["state_median_revenue"] = (
    df.groupby("state")["annual_revenue_inr"]
    .transform("median")
)

df["city_median_revenue"] = (
    df.groupby("city")["annual_revenue_inr"]
    .transform("median")
)

print("\nShape")

print(df.shape)

print("\nColumns")

print(df.columns.tolist())

print("\nMissing Values")

print(df.isnull().sum())

print("\nSummary Statistics")

print(df.describe())

# ==========================================
# DATASET OVERVIEW
# ==========================================

with open(
    f"{REPORT_DIR}/eda_summary.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(f"Dataset Shape: {df.shape}\n")

    f.write(
        f"\nAverage Revenue: "
        f"{df['annual_revenue_inr'].mean():,.0f}\n"
    )

    f.write(
        f"Median Revenue: "
        f"{df['annual_revenue_inr'].median():,.0f}\n"
    )

    f.write(
        f"\nAverage Occupancy: "
        f"{df['occupancy_rate_pct'].mean():.2f}\n"
    )

    f.write(
        f"\nHigh Demand Share: "
        f"{df['high_demand'].mean() * 100:.2f}%\n"
    )

    f.write(
        f"\nProfitable Listings: "
        f"{df['is_profitable'].mean() * 100:.2f}%\n"
    )

    f.write(
        f"\nNegative Sentiment Listings: "
        f"{(df['sentiment_label'] == 'Negative').mean() * 100:.2f}%\n"
    )

# ==========================================
# OCCUPANCY DISTRIBUTION
# ==========================================

plt.figure()

sns.histplot(
    data=df,
    x="occupancy_rate_pct",
    bins=30,
    kde=True
)

plt.title("Occupancy Rate Distribution")

save_plot("occupancy_distribution")

# ==========================================
# REVENUE DISTRIBUTION (top 1% capped)
# ==========================================

plt.figure()

sns.histplot(
    clip_top(df["annual_revenue_inr"]),
    bins=40,
    kde=True
)

plt.title("Revenue Distribution (top 1% capped)")

plt.xlabel("annual_revenue_inr")

save_plot("revenue_distribution")

# ==========================================
# HIGH DEMAND DISTRIBUTION
# ==========================================

plt.figure()

sns.countplot(
    x="high_demand",
    data=df
)

plt.title("High Demand Distribution")

save_plot("high_demand_distribution")

# ==========================================
# SENTIMENT DISTRIBUTION
# ==========================================

plt.figure(figsize=(8, 6))

sns.countplot(
    data=df,
    x="sentiment_label",
    order=["Positive", "Neutral", "Negative", "No Reviews"]
)

plt.title("Review Sentiment Distribution")

save_plot("sentiment_distribution")

# ==========================================
# PROFIT DISTRIBUTION (can be negative)
# ==========================================

plt.figure()

profit_plot = df["net_profit_inr"].clip(
    df["net_profit_inr"].quantile(0.01),
    df["net_profit_inr"].quantile(0.99)
)

sns.histplot(
    profit_plot,
    bins=40,
    kde=True
)

plt.axvline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Net Profit Distribution (1st-99th percentile)")

plt.xlabel("net_profit_inr")

save_plot("profit_distribution")

# ==========================================
# PROFITABLE SHARE BY STATE
# ==========================================

profit_state = (
    df.groupby("state")["is_profitable"]
      .mean()
      .mul(100)
      .sort_values(ascending=False)
)

barh(
    profit_state,
    "Profitable Listings By State (%)",
    "profitability_by_state"
)

# ==========================================
# STATE REVENUE
# ==========================================

state_revenue = (
    df.groupby("state")
      ["annual_revenue_inr"]
      .median()
      .sort_values(ascending=False)
)

barh(
    state_revenue,
    "Median Revenue By State",
    "state_revenue"
)

# ==========================================
# STATE OCCUPANCY
# ==========================================

state_occ = (
    df.groupby("state")
      ["occupancy_rate_pct"]
      .mean()
      .sort_values(ascending=False)
)

barh(
    state_occ,
    "Average Occupancy By State",
    "state_occupancy"
)

# ==========================================
# TOP DISTRICTS
# ==========================================

district_revenue = (
    df.groupby("district")
      ["annual_revenue_inr"]
      .median()
      .sort_values(ascending=False)
      .head(10)
)

barh(
    district_revenue,
    "Top Districts By Median Revenue",
    "top_districts",
    size=(12, 7)
)

# ==========================================
# CITY REVENUE
# ==========================================

city_rev = (
    df.groupby("city")
      ["annual_revenue_inr"]
      .median()
      .sort_values(ascending=False)
      .head(15)
)

barh(
    city_rev,
    "Top Cities By Median Revenue",
    "city_revenue"
)

# ==========================================
# TOURISM SCORE ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df.assign(
        revenue_capped=clip_top(df["annual_revenue_inr"])
    ),
    x="tourism_score",
    y="revenue_capped"
)

plt.title("Tourism Score vs Revenue")

save_plot("tourism_revenue")

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="tourism_score",
    y="occupancy_rate_pct"
)

plt.title("Tourism Score vs Occupancy")

save_plot("tourism_occupancy")

# ==========================================
# AIRPORT DISTANCE ANALYSIS
# ==========================================

sample = df.sample(
    min(5000, len(df)),
    random_state=42
)

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=sample,
    x="airport_distance_km",
    y=clip_top(sample["annual_revenue_inr"]),
    alpha=0.4
)

plt.ylabel("annual_revenue_inr (top 1% capped)")

plt.title("Airport Distance vs Revenue")

save_plot("airport_distance_analysis")

# ==========================================
# PRICE vs OCCUPANCY
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=sample,
    x=clip_top(sample["price_per_night_inr"]),
    y="occupancy_rate_pct",
    alpha=0.4
)

plt.xlabel("price_per_night_inr (top 1% capped)")

plt.title("Price vs Occupancy")

save_plot("price_vs_occupancy")

# ==========================================
# REVIEW SCORE vs OCCUPANCY
# ==========================================

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=sample,
    x="review_score",
    y="occupancy_rate_pct",
    alpha=0.4
)

plt.title("Review Score vs Occupancy")

save_plot("review_score_vs_occupancy")

# ==========================================
# MINIMUM NIGHTS vs OCCUPANCY
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x="min_nights",
    y="occupancy_rate_pct"
)

plt.title("Minimum Nights vs Occupancy")

save_plot("min_nights_occupancy")

# ==========================================
# WEEKEND DESTINATION ANALYSIS
# ==========================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df.assign(
        revenue_capped=clip_top(df["annual_revenue_inr"])
    ),
    x="weekend_destination",
    y="revenue_capped"
)

plt.title("Weekend Destination Revenue")

save_plot("weekend_destination")

# ==========================================
# BUSINESS HUB ANALYSIS
# ==========================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="business_hub",
    y="occupancy_rate_pct"
)

plt.title("Business Hub Occupancy")

save_plot("business_hub")

# ==========================================
# PROPERTY TYPE ANALYSIS
# ==========================================

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df.assign(
        revenue_capped=clip_top(df["annual_revenue_inr"])
    ),
    x="property_type",
    y="revenue_capped"
)

plt.xticks(rotation=20)

plt.title("Property Type Revenue")

save_plot("property_type_analysis")

# ==========================================
# SUPERHOST ANALYSIS
# ==========================================

plt.figure(figsize=(8, 6))

sns.boxplot(
    data=df,
    x="superhost",
    y="occupancy_rate_pct"
)

plt.title("Superhost Impact")

save_plot("superhost_analysis")

# ==========================================
# PREMIUM / PROPERTY SEGMENT ANALYSIS
# (the generator has no premium_listing column;
#  price tiers are used instead)
# ==========================================

df["price_tier"] = pd.cut(
    df["price_per_night_inr"],
    bins=[0, 2500, 5000, 8000, np.inf],
    labels=["Budget", "MidRange", "Premium", "Luxury"],
    include_lowest=True
)

premium_summary = (
    df.groupby("price_tier", observed=True)
      [["annual_revenue_inr", "occupancy_rate_pct"]]
      .agg(["mean", "median"])
)

print("\nPrice Tier Analysis")

print(premium_summary)

# ==========================================
# CORRELATION HEATMAP (Spearman: robust to outliers)
# ==========================================

candidate_features = [

    "occupancy_rate_pct",
    "annual_revenue_inr",
    "net_profit_inr",
    "revenue_growth_yoy_pct",
    "price_per_night_inr",
    "tourism_score",
    "airport_distance_km",
    "distance_center_km",
    "review_score",
    "reviews_count",
    "amenities_count",
    "photo_count",
    "bedrooms",
    "guest_capacity",
    "min_nights",
    "state_median_revenue",
    "city_median_revenue",

]

important_features = [
    c for c in candidate_features
    if c in df.columns
]

corr = (
    df[important_features]
    .corr(method="spearman")
)

plt.figure(figsize=(14, 12))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    annot_kws={"size": 8}
)

plt.title("Correlation Heatmap (Spearman)")

save_plot("correlation_heatmap")

# ==========================================
# FEATURE CORRELATION
# ==========================================

target_corr = (
    corr["annual_revenue_inr"]
    .sort_values(ascending=False)
)

target_corr.to_csv(
    f"{REPORT_DIR}/feature_target_correlation.csv"
)

# ==========================================
# INDIA MAP
# ==========================================

map_df = df.sample(
    min(3000, len(df)),
    random_state=42
).copy()

map_df["revenue_size"] = clip_top(
    map_df["annual_revenue_inr"]
)

map_args = dict(
    data_frame=map_df,
    lat="latitude",
    lon="longitude",
    color="occupancy_rate_pct",
    size="revenue_size",
    hover_name="city",
    hover_data=[
        "state",
        "district",
        "tourism_score"
    ],
    zoom=4,
    height=700,
    color_continuous_scale=[
        "#CFE8FF",
        "#FFD6BA",
        "#A8C3A1"
    ]
)

try:

    fig = px.scatter_map(**map_args)

except AttributeError:

    # older plotly versions
    fig = px.scatter_mapbox(
        mapbox_style="open-street-map",
        **map_args
    )

fig.update_layout(
    title="India Airbnb Revenue & Occupancy Map",
    margin=dict(
        l=0,
        r=0,
        t=40,
        b=0
    )
)

fig.write_html(
    f"{REPORT_DIR}/india_airbnb_map.html"
)

# ==========================================
# TOP INSIGHTS
# ==========================================

print("\nTOP STATES (median revenue)")

print(state_revenue.head())

print("\nTOP DISTRICTS")

print(district_revenue.head())

print("\nTOP CITIES")

print(city_rev.head())

print("\nAverage Revenue")

print(
    round(
        df["annual_revenue_inr"].mean(),
        0
    )
)

print("\nAverage Occupancy")

print(
    round(
        df["occupancy_rate_pct"].mean(),
        2
    )
)

print("\nEDA COMPLETED")

print(
    f"\nReports Generated In: {REPORT_DIR}"
)
