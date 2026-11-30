import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

# ==================================================
# CONFIG
# ==================================================

N = 100_000

# (state, district, city): (lat, lon, location_demand, tourism_score,
#                           weekend_destination, business_hub, price_multiplier)
LOCATIONS = {
    # ---------- Delhi NCR ----------
    ("Delhi", "New Delhi", "Connaught Place"): (28.6315, 77.2167, 18, 7, 0, 1, 1.25),
    ("Delhi", "South Delhi", "Saket"): (28.5245, 77.2066, 17, 6, 0, 1, 1.15),
    ("Delhi", "South West Delhi", "Dwarka"): (28.5921, 77.0460, 12, 4, 0, 0, 0.85),
    ("Haryana", "Gurugram", "Gurugram"): (28.4595, 77.0266, 18, 5, 0, 1, 1.20),
    ("Uttar Pradesh", "Gautam Buddha Nagar", "Noida"): (28.5355, 77.3910, 15, 4, 0, 1, 0.95),
    ("Uttar Pradesh", "Ghaziabad", "Ghaziabad"): (28.6692, 77.4538, 10, 3, 0, 0, 0.70),

    # ---------- Maharashtra ----------
    ("Maharashtra", "Mumbai", "Bandra"): (19.0596, 72.8295, 22, 7, 0, 1, 1.60),
    ("Maharashtra", "Mumbai", "Andheri"): (19.1136, 72.8697, 21, 6, 0, 1, 1.35),
    ("Maharashtra", "Mumbai", "Colaba"): (18.9067, 72.8147, 22, 8, 0, 1, 1.65),
    ("Maharashtra", "Pune", "Hinjewadi"): (18.5912, 73.7389, 16, 4, 0, 1, 1.00),
    ("Maharashtra", "Pune", "Koregaon Park"): (18.5362, 73.8940, 17, 6, 0, 1, 1.15),
    ("Maharashtra", "Raigad", "Alibag"): (18.6414, 72.8722, 18, 8, 1, 0, 1.30),
    ("Maharashtra", "Pune", "Lonavala"): (18.7557, 73.4091, 19, 8, 1, 0, 1.20),
    ("Maharashtra", "Nashik", "Nashik"): (19.9975, 73.7898, 12, 5, 0, 0, 0.80),
    ("Maharashtra", "Nagpur", "Nagpur"): (21.1458, 79.0882, 10, 3, 0, 0, 0.75),
    ("Maharashtra", "Chhatrapati Sambhajinagar", "Aurangabad"): (19.8762, 75.3433, 9, 6, 0, 0, 0.70),

    # ---------- Karnataka ----------
    ("Karnataka", "Bengaluru Urban", "Indiranagar"): (12.9784, 77.6408, 21, 6, 0, 1, 1.30),
    ("Karnataka", "Bengaluru Urban", "Whitefield"): (12.9698, 77.7500, 18, 4, 0, 1, 1.05),
    ("Karnataka", "Mysuru", "Mysuru"): (12.2958, 76.6394, 15, 7, 0, 0, 0.85),
    ("Karnataka", "Kodagu", "Coorg"): (12.4244, 75.7382, 17, 8, 1, 0, 1.10),
    ("Karnataka", "Chikkamagaluru", "Chikmagalur"): (13.3161, 75.7720, 14, 7, 1, 0, 0.95),
    ("Karnataka", "Udupi", "Gokarna"): (14.5479, 74.3188, 15, 8, 1, 0, 0.90),
    ("Karnataka", "Ballari", "Hampi"): (15.3350, 76.4600, 12, 8, 0, 0, 0.70),

    # ---------- South India ----------
    ("Telangana", "Hyderabad", "Hitech City"): (17.4435, 78.3772, 18, 5, 0, 1, 1.05),
    ("Telangana", "Hyderabad", "Banjara Hills"): (17.4126, 78.4482, 17, 6, 0, 1, 1.15),
    ("Tamil Nadu", "Chennai", "T Nagar"): (13.0418, 80.2341, 16, 5, 0, 1, 1.00),
    ("Tamil Nadu", "Chennai", "OMR"): (12.9010, 80.2279, 15, 4, 0, 1, 0.95),
    ("Tamil Nadu", "Nilgiris", "Ooty"): (11.4102, 76.6950, 18, 8, 1, 0, 0.95),
    ("Tamil Nadu", "Dindigul", "Kodaikanal"): (10.2381, 77.4892, 16, 8, 1, 0, 0.90),
    ("Tamil Nadu", "Madurai", "Madurai"): (9.9252, 78.1198, 11, 6, 0, 0, 0.70),
    ("Puducherry", "Puducherry", "Pondicherry"): (11.9416, 79.8083, 18, 8, 1, 0, 1.10),
    ("Kerala", "Ernakulam", "Kochi"): (9.9312, 76.2673, 18, 7, 0, 1, 1.00),
    ("Kerala", "Idukki", "Munnar"): (10.0889, 77.0595, 21, 9, 1, 0, 1.15),
    ("Kerala", "Alappuzha", "Alleppey"): (9.4981, 76.3388, 22, 9, 1, 0, 1.20),
    ("Kerala", "Thiruvananthapuram", "Varkala"): (8.7379, 76.7163, 19, 8, 1, 0, 1.00),
    ("Andhra Pradesh", "Visakhapatnam", "Visakhapatnam"): (17.6868, 83.2185, 13, 5, 0, 0, 0.80),

    # ---------- East ----------
    ("West Bengal", "Kolkata", "Park Street"): (22.5530, 88.3520, 16, 6, 0, 1, 0.95),
    ("West Bengal", "Darjeeling", "Darjeeling"): (27.0360, 88.2627, 15, 8, 1, 0, 0.85),
    ("Odisha", "Puri", "Puri"): (19.8135, 85.8312, 14, 7, 1, 0, 0.70),
    ("Odisha", "Khordha", "Bhubaneswar"): (20.2961, 85.8245, 11, 4, 0, 0, 0.70),
    ("Bihar", "Gaya", "Bodh Gaya"): (24.6961, 84.9869, 9, 6, 0, 0, 0.60),
    ("Sikkim", "Gangtok", "Gangtok"): (27.3389, 88.6065, 16, 8, 1, 0, 0.95),
    ("Assam", "Kamrup Metropolitan", "Guwahati"): (26.1445, 91.7362, 10, 4, 0, 0, 0.70),
    ("Meghalaya", "East Khasi Hills", "Shillong"): (25.5788, 91.8933, 13, 7, 1, 0, 0.80),

    # ---------- West ----------
    ("Gujarat", "Ahmedabad", "Ahmedabad"): (23.0225, 72.5714, 13, 5, 0, 1, 0.85),
    ("Gujarat", "Surat", "Surat"): (21.1702, 72.8311, 10, 3, 0, 1, 0.75),
    ("Gujarat", "Kutch", "Rann of Kutch"): (23.7337, 69.8597, 11, 7, 1, 0, 0.80),
    ("Rajasthan", "Jaipur", "Jaipur"): (26.9124, 75.7873, 20, 8, 0, 0, 1.00),
    ("Rajasthan", "Udaipur", "Udaipur"): (24.5854, 73.7125, 22, 8, 1, 0, 1.20),
    ("Rajasthan", "Jodhpur", "Jodhpur"): (26.2389, 73.0243, 17, 8, 0, 0, 0.90),
    ("Rajasthan", "Jaisalmer", "Jaisalmer"): (26.9157, 70.9083, 16, 8, 1, 0, 0.90),
    ("Rajasthan", "Sirohi", "Mount Abu"): (24.5926, 72.7156, 13, 6, 1, 0, 0.80),
    ("Goa", "North Goa", "Calangute"): (15.5439, 73.7553, 28, 10, 1, 0, 1.35),
    ("Goa", "North Goa", "Anjuna"): (15.5733, 73.7414, 26, 9, 1, 0, 1.30),
    ("Goa", "South Goa", "Colva"): (15.2797, 73.9220, 26, 9, 1, 0, 1.15),
    ("Goa", "South Goa", "Palolem"): (15.0100, 74.0232, 24, 9, 1, 0, 1.10),
    ("Madhya Pradesh", "Indore", "Indore"): (22.7196, 75.8577, 11, 4, 0, 1, 0.75),
    ("Madhya Pradesh", "Bhopal", "Bhopal"): (23.2599, 77.4126, 10, 4, 0, 0, 0.70),

    # ---------- North / Himalaya ----------
    ("Himachal Pradesh", "Shimla", "Shimla"): (31.1048, 77.1734, 21, 8, 1, 0, 1.00),
    ("Himachal Pradesh", "Kullu", "Manali"): (32.2432, 77.1892, 24, 9, 1, 0, 1.10),
    ("Himachal Pradesh", "Kangra", "Dharamshala"): (32.2190, 76.3234, 19, 8, 1, 0, 0.95),
    ("Himachal Pradesh", "Kullu", "Kasol"): (32.0100, 77.3150, 20, 8, 1, 0, 0.85),
    ("Uttarakhand", "Dehradun", "Rishikesh"): (30.0869, 78.2676, 18, 8, 1, 0, 0.95),
    ("Uttarakhand", "Nainital", "Nainital"): (29.3919, 79.4542, 19, 8, 1, 0, 1.00),
    ("Uttarakhand", "Dehradun", "Mussoorie"): (30.4598, 78.0664, 19, 8, 1, 0, 1.00),
    ("Jammu and Kashmir", "Srinagar", "Srinagar"): (34.0837, 74.7973, 15, 8, 0, 0, 0.95),
    ("Ladakh", "Leh", "Leh"): (34.1526, 77.5771, 14, 9, 0, 0, 1.05),
    ("Uttar Pradesh", "Varanasi", "Varanasi"): (25.3176, 82.9739, 19, 7, 0, 0, 0.80),
    ("Uttar Pradesh", "Agra", "Agra"): (27.1767, 78.0081, 20, 8, 0, 0, 0.85),
    ("Uttar Pradesh", "Lucknow", "Lucknow"): (26.8467, 80.9462, 12, 5, 0, 0, 0.75),
    ("Uttar Pradesh", "Prayagraj", "Prayagraj"): (25.4358, 81.8463, 10, 5, 0, 0, 0.65),
    ("Punjab", "Amritsar", "Amritsar"): (31.6340, 74.8723, 18, 8, 0, 0, 0.85),
    ("Punjab", "Ludhiana", "Ludhiana"): (30.9010, 75.8573, 9, 3, 0, 1, 0.70),
    ("Chandigarh", "Chandigarh", "Chandigarh"): (30.7333, 76.7794, 17, 5, 0, 1, 0.95),
}

PROPERTY_TYPES = ["Apartment", "House", "Condo", "Villa", "Studio", "Loft"]
PROPERTY_PROBS = [0.35, 0.20, 0.10, 0.10, 0.15, 0.10]
TYPE_PRICE_MULT = {
    "Apartment": 1.00, "House": 1.10, "Condo": 1.10,
    "Villa": 1.70, "Studio": 0.70, "Loft": 1.15,
}

# ==================================================
# LOCATION SAMPLING (demand-weighted, so hotspots have more listings)
# ==================================================

loc_keys = list(LOCATIONS.keys())
loc_vals = np.array([LOCATIONS[k] for k in loc_keys], dtype=float)

weights = loc_vals[:, 2] ** 1.5
weights /= weights.sum()
loc_idx = rng.choice(len(loc_keys), size=N, p=weights)

state = np.array([loc_keys[i][0] for i in loc_idx])
district = np.array([loc_keys[i][1] for i in loc_idx])
city = np.array([loc_keys[i][2] for i in loc_idx])

lat0 = loc_vals[loc_idx, 0]
lon0 = loc_vals[loc_idx, 1]
location_demand = loc_vals[loc_idx, 2]
tourism_score = loc_vals[loc_idx, 3].astype(int)
weekend_destination = loc_vals[loc_idx, 4].astype(int)
business_hub = loc_vals[loc_idx, 5].astype(int)
price_mult = loc_vals[loc_idx, 6]

# Small jitter so listings are spread around the locality
latitude = np.round(lat0 + rng.normal(0, 0.03, N), 5)
longitude = np.round(lon0 + rng.normal(0, 0.03, N), 5)

# ==================================================
# PROPERTY FEATURES
# ==================================================

property_type = rng.choice(PROPERTY_TYPES, size=N, p=PROPERTY_PROBS)

bedrooms = rng.integers(1, 6, N)
bedrooms = np.where(property_type == "Studio", 1, bedrooms)
bedrooms = np.where(np.isin(property_type, ["Villa", "House"]),
                    np.clip(bedrooms + 1, 2, 6), bedrooms)

bathrooms = np.clip(bedrooms + rng.integers(-1, 2, N), 1, 6)
guest_capacity = np.clip(bedrooms * 2 + rng.integers(0, 3, N), 1, 14)

airport_distance_km = np.round(rng.uniform(2, 40, N), 2)
distance_center_km = np.round(rng.gamma(2.0, 3.0, N).clip(0.3, 30), 2)

# ==================================================
# HOST / LISTING QUALITY (latent quality drives many fields)
# ==================================================

quality = rng.normal(0, 1, N)

superhost = (rng.random(N) < (0.18 + 0.12 * (quality > 0.3))).astype(int)
host_response_rate = np.clip(np.round(88 + quality * 8 + rng.normal(0, 8, N)), 30, 100)
host_years = np.round(rng.uniform(0.3, 12, N), 1)
photo_count = np.clip(np.round(18 + quality * 6 + rng.normal(0, 6, N)), 2, 60)
amenities_count = np.clip(np.round(20 + quality * 6 + rng.normal(0, 6, N)), 3, 55)
instant_book = (rng.random(N) < 0.6).astype(int)
min_nights = rng.choice([1, 2, 3, 5, 7, 14, 30], size=N,
                        p=[0.35, 0.28, 0.15, 0.10, 0.07, 0.03, 0.02])

# ==================================================
# PRICING
# ==================================================

type_mult = np.array([TYPE_PRICE_MULT[t] for t in property_type])
expected_price = (1500 + bedrooms * 1100) * price_mult * type_mult
price_per_night_inr = np.round(
    np.maximum(600, expected_price * rng.lognormal(0, 0.30, N) * (1 + 0.04 * quality))
)
cleaning_fee_inr = np.round(
    np.clip(rng.normal(400 + bedrooms * 250, 250, N) * price_mult, 200, 4000)
)

# ==================================================
# REVIEWS (positive, neutral AND negative)
# ==================================================

review_score = (
    4.30
    + 0.30 * quality
    + 0.15 * superhost
    + 0.003 * (host_response_rate - 85)
    + rng.normal(0, 0.30, N)
)

# ~8% genuinely bad listings (dirty, misleading photos, poor host)
bad = rng.random(N) < 0.08
review_score = np.where(bad, rng.uniform(1.5, 3.5, N), review_score)
review_score = np.round(np.clip(review_score, 1.0, 5.0), 2)

# ==================================================
# OCCUPANCY
# ==================================================

price_ratio = price_per_night_inr / expected_price

occupancy_base = (
    18
    + tourism_score * 2.6
    + location_demand * 0.7
    + (review_score - 4.0) * 14
    + superhost * 6
    + instant_book * 4
    + photo_count * 0.25
    + amenities_count * 0.30
    + weekend_destination * 4
    + business_hub * 3
    - distance_center_km * 0.8
    - min_nights * 0.6
    - np.clip(price_ratio - 1, -0.5, 2) * 12
)
occupancy_rate_pct = np.clip(occupancy_base + rng.normal(0, 10, N), 5, 98)

# Number of reviews grows with host tenure and occupancy; ~4% brand new (0 reviews)
reviews_count = rng.poisson(host_years * 16 * (0.3 + occupancy_rate_pct / 100))
reviews_count = np.where(rng.random(N) < 0.04, 0, reviews_count)

# Sentiment split of reviews
pos_share = np.clip((review_score - 2.3) / 2.7 * 0.92 + rng.normal(0, 0.04, N), 0.05, 0.97)
neg_share = np.clip((4.3 - review_score) / 3.3 * 0.45 + rng.normal(0, 0.03, N), 0.0, 0.70)
overflow = pos_share + neg_share > 1
neg_share = np.where(overflow, 1 - pos_share, neg_share)

positive_reviews = np.round(reviews_count * pos_share).astype(int)
negative_reviews = np.round(reviews_count * neg_share).astype(int)
neutral_reviews = np.maximum(reviews_count - positive_reviews - negative_reviews, 0)

with np.errstate(divide="ignore", invalid="ignore"):
    avg_sentiment_score = np.where(
        reviews_count > 0,
        np.round((positive_reviews - negative_reviews) / reviews_count, 3),
        np.nan,
    )

sentiment_label = np.select(
    [review_score >= 4.2, review_score >= 3.5],
    ["Positive", "Neutral"],
    default="Negative",
)
sentiment_label = np.where(reviews_count == 0, "No Reviews", sentiment_label)

# ==================================================
# REVENUE, COSTS, PROFIT (profit and growth can be NEGATIVE)
# ==================================================

nights_booked = 365 * occupancy_rate_pct / 100
avg_stay = np.clip(min_nights + rng.integers(0, 3, N), 1, 30)
bookings = nights_booked / avg_stay

annual_revenue_inr = np.round(price_per_night_inr * nights_booked + cleaning_fee_inr * bookings)

platform_fee = annual_revenue_inr * 0.15
cleaning_cost = bookings * cleaning_fee_inr * 0.75
fixed_cost = (14000 + bedrooms * 9000) * price_mult * rng.uniform(0.7, 1.5, N) * 12
annual_cost_inr = np.round(platform_fee + cleaning_cost + fixed_cost)
net_profit_inr = annual_revenue_inr - annual_cost_inr

revenue_growth_yoy_pct = np.round(
    2 + (review_score - 4.0) * 6 + (occupancy_rate_pct - 55) * 0.25 + rng.normal(0, 12, N), 1
)

high_demand = (occupancy_rate_pct >= 75).astype(int)
is_profitable = (net_profit_inr > 0).astype(int)

# ==================================================
# DATAFRAME
# ==================================================

df = pd.DataFrame({
    "listing_id": [f"ABNB{i:06d}" for i in range(1, N + 1)],
    "state": state,
    "district": district,
    "city": city,
    "latitude": latitude,
    "longitude": longitude,
    "airport_distance_km": airport_distance_km,
    "tourism_score": tourism_score,
    "weekend_destination": weekend_destination,
    "business_hub": business_hub,
    "property_type": property_type,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms.astype(float),
    "guest_capacity": guest_capacity,
    "distance_center_km": distance_center_km,
    "price_per_night_inr": price_per_night_inr,
    "cleaning_fee_inr": cleaning_fee_inr,
    "superhost": superhost,
    "host_response_rate": host_response_rate,
    "host_years": host_years,
    "photo_count": photo_count,
    "amenities_count": amenities_count,
    "instant_book": instant_book,
    "min_nights": min_nights,
    "review_score": review_score,
    "reviews_count": reviews_count.astype(float),
    "positive_reviews": positive_reviews,
    "neutral_reviews": neutral_reviews,
    "negative_reviews": negative_reviews,
    "avg_sentiment_score": avg_sentiment_score,
    "sentiment_label": sentiment_label,
    "occupancy_rate_pct": np.round(occupancy_rate_pct, 2),
    "annual_revenue_inr": annual_revenue_inr,
    "annual_cost_inr": annual_cost_inr,
    "net_profit_inr": net_profit_inr,
    "revenue_growth_yoy_pct": revenue_growth_yoy_pct,
    "is_profitable": is_profitable,
    "high_demand": high_demand,
})

# Listings with no reviews have no rating
df.loc[df["reviews_count"] == 0, "review_score"] = np.nan

# ==================================================
# MISSING VALUES (~6% per column)
# ==================================================

missing_cols = [
    "bathrooms", "host_response_rate", "host_years", "photo_count",
    "review_score", "reviews_count", "amenities_count",
]
for col in missing_cols:
    idx = df.sample(frac=0.06, random_state=int(rng.integers(0, 1_000_000))).index
    df.loc[idx, col] = np.nan

# ==================================================
# OUTLIERS
# ==================================================

idx = df.sample(frac=0.02, random_state=10).index
df.loc[idx, "price_per_night_inr"] *= rng.integers(5, 15, len(idx))

idx = df.sample(frac=0.015, random_state=15).index
df.loc[idx, "annual_revenue_inr"] *= rng.integers(4, 10, len(idx))

idx = df.sample(frac=0.015, random_state=20).index
df.loc[idx, "reviews_count"] = rng.integers(3000, 10000, len(idx))

# ==================================================
# NOISE
# ==================================================

df["occupancy_rate_pct"] = (
    df["occupancy_rate_pct"] + rng.normal(0, 3, len(df))
).clip(5, 100).round(2)

# ==================================================
# INVALID / INCONSISTENT CITY NAMES
# ==================================================

rows = df.sample(frac=0.02, random_state=7).index
df.loc[rows, "city"] = df.loc[rows, "city"].str.lower()

rows = df.sample(frac=0.01, random_state=8).index
df.loc[rows, "city"] = df.loc[rows, "city"].str.upper() + " "

# ==================================================
# ANOMALIES
# ==================================================

idx = df.sample(frac=0.005, random_state=30).index
df.loc[idx, "guest_capacity"] = rng.integers(20, 50, len(idx))
df.loc[idx, "bedrooms"] = rng.integers(1, 3, len(idx))

# ==================================================
# DUPLICATES
# ==================================================

duplicates = df.sample(frac=0.01, random_state=100)
df = pd.concat([df, duplicates], ignore_index=True)

# ==================================================
# SAVE
# ==================================================

df.to_csv("airbnb_india_raw_dataset.csv", index=False)

print("=" * 60)
print("DATASET GENERATED SUCCESSFULLY")
print("=" * 60)
print("Shape:", df.shape)
print("States:", df["state"].nunique(),
      "| Districts:", df["district"].nunique(),
      "| Cities:", df["city"].str.strip().str.lower().nunique())
print("Profitable listings: {:.1f}%".format(df["is_profitable"].mean() * 100))
print("Negative-sentiment listings: {:.1f}%".format((df["sentiment_label"] == "Negative").mean() * 100))
print(df.head())
