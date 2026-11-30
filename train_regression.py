import os

DATA_DIR = "data"      # all CSV files
MODEL_DIR = "models"   # all .pkl files (models, encoders, feature lists, ...)
REPORT_DIR = "reports"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs("reports", exist_ok=True)

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ==================================================
# SETTINGS
# ==================================================

INPUT_FILE = f"{DATA_DIR}/airbnb_featured_dataset.csv"

TARGET = "annual_revenue_inr"

# Revenue = price x 365 x occupancy (+ cleaning income), so it is
# multiplicative and right-skewed -> train on log(revenue).
LOG_TARGET = True

# In the generator occupancy is a direct multiplier of revenue.
# False = predict revenue from listing/location/host attributes only
#         (what you know before a listing has any bookings).
# True  = also feed occupancy in (near-deterministic, very high R2).
USE_OCCUPANCY_AS_FEATURE = False

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("AIRBNB REVENUE PREDICTION")
print("=" * 60)

print("Dataset Shape:", df.shape)

# ==================================================
# REMOVE LEAKAGE FEATURES
#
# annual_cost_inr includes 15% of revenue, net_profit is
# revenue - cost, and growth is built from occupancy, so every
# revenue / profit / cost / growth column (and all engineered
# features derived from them) is removed by keyword.
# ==================================================

LEAKAGE_KEYWORDS = [
    "revenue",
    "profit",
    "cost",
    "growth"
]

if not USE_OCCUPANCY_AS_FEATURE:

    LEAKAGE_KEYWORDS += [
        "occupancy",
        "high_demand"
    ]

ALWAYS_DROP = [
    "listing_id",
    "is_profitable"
]

drop_cols = [
    col
    for col in df.columns
    if col in ALWAYS_DROP
    or any(key in col.lower() for key in LEAKAGE_KEYWORDS)
]

print("\nDropped columns (target / leakage / id):")
print(drop_cols)

X = df.drop(
    columns=drop_cols
)

y = df[TARGET]

# ==================================================
# CATEGORICAL VARIABLES
# ==================================================

cat_cols = X.select_dtypes(
    include=["object", "category", "string"]
).columns

num_cols = X.select_dtypes(
    include=[np.number]
).columns

for col in cat_cols:

    X[col] = X[col].fillna(
        "Unknown"
    ).astype(str)

print("Encoding Categorical Features...")

label_encoders = {}

for col in cat_cols:

    encoder = LabelEncoder()

    X[col] = encoder.fit_transform(
        X[col]
    )

    label_encoders[col] = encoder

# ==================================================
# TRAIN TEST SPLIT
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==================================================
# HANDLE MISSING VALUES
# (train-split medians, saved for model_evaluation.py)
# ==================================================

print("\nHandling Missing Values...")

medians = X_train[num_cols].median().to_dict()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# ==================================================
# MODEL
# ==================================================

model = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    objective="reg:squarederror",
    tree_method="hist",
    n_jobs=-1
)

print("\nTraining XGBoost Regressor...")

y_train_fit = (
    np.log1p(y_train)
    if LOG_TARGET
    else y_train
)

model.fit(
    X_train,
    y_train_fit
)

# ==================================================
# PREDICTIONS (back on the rupee scale)
# ==================================================

y_pred = model.predict(
    X_test
)

if LOG_TARGET:

    y_pred = np.expm1(y_pred)

y_pred = np.clip(
    y_pred,
    0,
    None
)

# ==================================================
# METRICS
# ==================================================

mae = mean_absolute_error(
    y_test,
    y_pred
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        y_pred
    )
)

r2 = r2_score(
    y_test,
    y_pred
)

ape = np.abs(
    (y_test - y_pred)
    / y_test
)

mape = np.mean(ape) * 100

# robust to the ~1.5% revenue outliers injected by the generator
mdape = np.median(ape) * 100

r2_log = r2_score(
    np.log1p(y_test),
    np.log1p(y_pred)
)

# ==================================================
# RESULTS
# ==================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"R² Score : {r2:.4f}")
print(f"R² (log) : {r2_log:.4f}")
print(f"MAE      : ₹{mae:,.2f}")
print(f"RMSE     : ₹{rmse:,.2f}")
print(f"MAPE     : {mape:.2f}%")
print(f"MdAPE    : {mdape:.2f}%")

# ==================================================
# FEATURE IMPORTANCE
# ==================================================

importance_df = pd.DataFrame(
    {
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }
)

importance_df = (
    importance_df
    .sort_values(
        by="Importance",
        ascending=False
    )
)

print("\nTop 20 Features")

print(
    importance_df.head(20)
)

importance_df.to_csv(
    f"{DATA_DIR}/revenue_feature_importance.csv",
    index=False
)

# ==================================================
# SAVE MODEL + PREPROCESSING ARTIFACTS
# ==================================================

joblib.dump(
    model,
    f"{MODEL_DIR}/revenue_xgb_model.pkl"
)

joblib.dump(
    label_encoders,
    f"{MODEL_DIR}/revenue_label_encoders.pkl"
)

joblib.dump(
    list(X.columns),
    f"{MODEL_DIR}/regression_features.pkl"
)

joblib.dump(
    medians,
    f"{MODEL_DIR}/regression_medians.pkl"
)

joblib.dump(
    {
        "log_target": LOG_TARGET,
        "use_occupancy_as_feature": USE_OCCUPANCY_AS_FEATURE
    },
    f"{MODEL_DIR}/regression_config.pkl"
)

# ==================================================
# SAVE SAMPLE DATA FOR SHAP
# ==================================================

joblib.dump(
    X_train.head(500),
    f"{MODEL_DIR}/regression_sample.pkl"
)

background_sample = X_train.sample(
    min(1000, len(X_train)),
    random_state=42
)

joblib.dump(
    background_sample,
    f"{MODEL_DIR}/regression_shap_background.pkl"
)

# ==================================================
# SAVE METRICS
# ==================================================

with open(
    f"{REPORT_DIR}/regression_metrics.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        f"R² Score : {r2:.4f}\n"
    )

    file.write(
        f"R² (log) : {r2_log:.4f}\n"
    )

    file.write(
        f"MAE : {mae:.2f}\n"
    )

    file.write(
        f"RMSE : {rmse:.2f}\n"
    )

    file.write(
        f"MAPE : {mape:.2f}\n"
    )

    file.write(
        f"MdAPE : {mdape:.2f}\n"
    )

# ==================================================
# SAMPLE PREDICTIONS
# ==================================================

sample_preds = model.predict(
    X_test.iloc[:5]
)

if LOG_TARGET:

    sample_preds = np.expm1(sample_preds)

print("\nSample Predictions")
print(sample_preds)

# ==================================================
# SAVED FILES
# ==================================================

print("\nSaved Files")

print("- revenue_xgb_model.pkl")
print("- revenue_label_encoders.pkl")
print("- regression_features.pkl")
print("- regression_medians.pkl")
print("- regression_config.pkl")
print("- regression_sample.pkl")
print("- regression_shap_background.pkl")
print("- revenue_feature_importance.csv")
print("- regression_metrics.txt")

print("\nREGRESSION TRAINING COMPLETED")
print("=" * 60)
