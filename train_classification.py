import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# ==================================================
# LOAD DATA
# ==================================================

INPUT_FILE = "data/airbnb_featured_dataset.csv"

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("HIGH DEMAND CLASSIFICATION")
print("=" * 60)

print("Dataset Shape:", df.shape)

# ==================================================
# TARGET
# (generator: high_demand = occupancy_rate_pct >= 75)
# ==================================================

TARGET = "high_demand"

y = df[TARGET]

print("\nHigh demand share:", round(y.mean() * 100, 2), "%")

# ==================================================
# REMOVE DATA LEAKAGE FEATURES
#
# In the generator, revenue, cost, profit, growth and
# is_profitable are all computed from occupancy, so any
# column built from them gives the answer away.
# Matching on keywords also catches every engineered
# feature (revenue_per_bedroom, profit_margin_pct, ...).
# ==================================================

LEAKAGE_KEYWORDS = [
    "occupancy",
    "revenue",
    "profit",
    "cost",
    "growth",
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

print("\nDropped columns (leakage / id):")
print(drop_cols)

X = df.drop(
    columns=drop_cols
)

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
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape :", X_test.shape)

# ==================================================
# HANDLE MISSING VALUES
# (medians come from the TRAIN split only and are saved
#  so model_evaluation.py can apply the exact same values)
# ==================================================

print("\nHandling Missing Values...")

medians = X_train[num_cols].median().to_dict()

X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# ==================================================
# MODEL
# ==================================================

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1
)

print("\nTraining XGBoost Model...")

model.fit(
    X_train,
    y_train
)

# ==================================================
# PREDICTIONS
# ==================================================

y_pred = model.predict(
    X_test
)

y_prob = model.predict_proba(
    X_test
)[:, 1]

# ==================================================
# METRICS
# ==================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred
)

recall = recall_score(
    y_test,
    y_pred
)

f1 = f1_score(
    y_test,
    y_pred
)

roc_auc = roc_auc_score(
    y_test,
    y_prob
)

# ==================================================
# RESULTS
# ==================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}")

# ==================================================
# CLASSIFICATION REPORT
# ==================================================

report = classification_report(
    y_test,
    y_pred
)

print("\nClassification Report")
print(report)

# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

cm_df = pd.DataFrame(
    cm,
    columns=[
        "Predicted_0",
        "Predicted_1"
    ],
    index=[
        "Actual_0",
        "Actual_1"
    ]
)

cm_df.to_csv(
    "data/confusion_matrix.csv"
)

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
    "data/classification_feature_importance.csv",
    index=False
)

# ==================================================
# SAVE MODEL + PREPROCESSING ARTIFACTS
# ==================================================

joblib.dump(
    model,
    "models/high_demand_xgb.pkl"
)

joblib.dump(
    label_encoders,
    "models/label_encoders.pkl"
)

joblib.dump(
    list(X.columns),
    "models/classification_features.pkl"
)

joblib.dump(
    medians,
    "models/classification_medians.pkl"
)

# ==================================================
# SAVE SAMPLE DATA FOR SHAP
# ==================================================

joblib.dump(
    X_train.head(500),
    "models/classification_sample.pkl"
)

background_sample = X_train.sample(
    min(1000, len(X_train)),
    random_state=42
)

joblib.dump(
    background_sample,
    "models/classification_shap_background.pkl"
)

# ==================================================
# SAVE METRICS
# ==================================================

with open(
    "classification_metrics.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write(
        f"Accuracy : {accuracy:.4f}\n"
    )

    file.write(
        f"Precision : {precision:.4f}\n"
    )

    file.write(
        f"Recall : {recall:.4f}\n"
    )

    file.write(
        f"F1 Score : {f1:.4f}\n"
    )

    file.write(
        f"ROC-AUC : {roc_auc:.4f}\n\n"
    )

    file.write(report)

# ==================================================
# SAMPLE PREDICTIONS
# ==================================================

sample_prediction = model.predict(
    X_test.iloc[:5]
)

print("\nSample Predictions")

print(sample_prediction)

# ==================================================
# SAVED FILES
# ==================================================

print("\nSaved Files")

print("- high_demand_xgb.pkl")
print("- label_encoders.pkl")
print("- classification_features.pkl")
print("- classification_medians.pkl")
print("- classification_sample.pkl")
print("- classification_shap_background.pkl")
print("- classification_feature_importance.csv")
print("- confusion_matrix.csv")
print("- classification_metrics.txt")

print("\nTraining Completed Successfully")
print("=" * 60)
