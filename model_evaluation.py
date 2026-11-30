import os

DATA_DIR = "data"      # all CSV files
MODEL_DIR = "models"   # all .pkl files (models, encoders, feature lists, ...)

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

import os
import joblib
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# REPORT DIRECTORY
# ==================================================

REPORT_DIR = "reports"

os.makedirs(
    REPORT_DIR,
    exist_ok=True
)

# ==================================================
# HELPER: SAME PREPROCESSING AS TRAINING
# ==================================================

def prepare_features(source_df, features, encoders, medians):
    """
    Mirrors train_*.py: categorical -> 'Unknown' + label encode,
    numeric NaN -> TRAIN-split medians (not 0).
    """

    data = source_df.copy()

    for col, encoder in encoders.items():

        if col not in data.columns:
            continue

        values = data[col].fillna("Unknown").astype(str)

        known = set(encoder.classes_)

        values = values.where(
            values.isin(known),
            encoder.classes_[0]
        )

        data[col] = encoder.transform(values)

    data = data[features].copy()

    data = data.fillna(medians)

    return data.fillna(0)

# ==================================================
# LOAD DATA
# ==================================================

df = pd.read_csv(
    f"{DATA_DIR}/airbnb_featured_dataset.csv"
)

print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

# ==================================================
# LOAD MODELS & ARTIFACTS
# ==================================================

cls_model = joblib.load(f"{MODEL_DIR}/high_demand_xgb.pkl")
reg_model = joblib.load(f"{MODEL_DIR}/revenue_xgb_model.pkl")

classification_features = joblib.load(f"{MODEL_DIR}/classification_features.pkl")
regression_features = joblib.load(f"{MODEL_DIR}/regression_features.pkl")

classification_encoders = joblib.load(f"{MODEL_DIR}/label_encoders.pkl")
regression_encoders = joblib.load(f"{MODEL_DIR}/revenue_label_encoders.pkl")

classification_medians = joblib.load(f"{MODEL_DIR}/classification_medians.pkl")
regression_medians = joblib.load(f"{MODEL_DIR}/regression_medians.pkl")

regression_config = joblib.load(f"{MODEL_DIR}/regression_config.pkl")

LOG_TARGET = regression_config["log_target"]

# ==================================================
# CLASSIFICATION DATASET
# ==================================================

X_cls = prepare_features(
    df,
    classification_features,
    classification_encoders,
    classification_medians
)

y_cls = df["high_demand"]

# identical split to train_classification.py
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls,
    y_cls,
    test_size=0.20,
    random_state=42,
    stratify=y_cls
)

print("\nEvaluating Classification Model")

y_pred_cls = cls_model.predict(
    X_test_cls
)

y_prob_cls = cls_model.predict_proba(
    X_test_cls
)[:, 1]

# ==================================================
# CLASSIFICATION METRICS
# ==================================================

accuracy = accuracy_score(
    y_test_cls,
    y_pred_cls
)

precision = precision_score(
    y_test_cls,
    y_pred_cls
)

recall = recall_score(
    y_test_cls,
    y_pred_cls
)

f1 = f1_score(
    y_test_cls,
    y_pred_cls
)

roc_auc = roc_auc_score(
    y_test_cls,
    y_prob_cls
)

print("\nClassification Metrics")
print("-" * 40)
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC AUC  : {roc_auc:.4f}")

# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_test_cls,
    y_pred_cls
)

fig, ax = plt.subplots(figsize=(6, 5))

ConfusionMatrixDisplay(
    confusion_matrix=cm
).plot(
    ax=ax,
    cmap="Blues"
)

ax.set_title(
    "Confusion Matrix"
)

fig.savefig(
    f"{REPORT_DIR}/confusion_matrix.png",
    bbox_inches="tight"
)

plt.close(fig)

# ==================================================
# ROC CURVE
# ==================================================

fpr, tpr, _ = roc_curve(
    y_test_cls,
    y_prob_cls
)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"AUC={roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig(
    f"{REPORT_DIR}/roc_curve.png",
    bbox_inches="tight"
)

plt.close()

# ==================================================
# CLASSIFICATION FEATURE IMPORTANCE
# ==================================================

feature_importance = pd.DataFrame(
    {
        "Feature": classification_features,
        "Importance": cls_model.feature_importances_
    }
).sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=feature_importance.head(20),
    x="Importance",
    y="Feature"
)

plt.title("Classification Feature Importance")

plt.savefig(
    f"{REPORT_DIR}/classification_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

# ==================================================
# CLASSIFICATION SHAP
# ==================================================

try:

    background = joblib.load(
        f"{MODEL_DIR}/classification_shap_background.pkl"
    )

    background = background.sample(
        min(200, len(background)),
        random_state=42
    )

    explainer = shap.TreeExplainer(
        cls_model,
        background
    )

    sample_cls = X_test_cls.head(500)

    shap_values = explainer(
        sample_cls,
        check_additivity=False
    )

    plt.figure(figsize=(10, 8))

    shap.summary_plot(
        shap_values,
        sample_cls,
        show=False
    )

    plt.savefig(
        f"{REPORT_DIR}/classification_shap_summary.png",
        bbox_inches="tight"
    )

    plt.close()

except Exception as e:

    print("Classification SHAP Error:", e)

# ==================================================
# REGRESSION DATASET
# ==================================================

X_reg = prepare_features(
    df,
    regression_features,
    regression_encoders,
    regression_medians
)

y_reg = df["annual_revenue_inr"]

# identical split to train_regression.py
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

print("\nEvaluating Regression Model")

y_pred_reg = reg_model.predict(
    X_test_reg
)

# model was trained on log1p(revenue) -> back to rupees
if LOG_TARGET:

    y_pred_reg = np.expm1(y_pred_reg)

y_pred_reg = np.clip(
    y_pred_reg,
    0,
    None
)

# ==================================================
# REGRESSION METRICS
# ==================================================

mae = mean_absolute_error(
    y_test_reg,
    y_pred_reg
)

rmse = np.sqrt(
    mean_squared_error(
        y_test_reg,
        y_pred_reg
    )
)

r2 = r2_score(
    y_test_reg,
    y_pred_reg
)

r2_log = r2_score(
    np.log1p(y_test_reg),
    np.log1p(y_pred_reg)
)

ape = np.abs(
    (y_test_reg - y_pred_reg)
    / y_test_reg
)

mape = np.mean(ape) * 100

# robust to the ~1.5% revenue outliers injected by the generator
mdape = np.median(ape) * 100

print("\nRegression Metrics")
print("-" * 40)
print(f"MAE   : {mae:,.2f}")
print(f"RMSE  : {rmse:,.2f}")
print(f"MAPE  : {mape:.2f}%")
print(f"MdAPE : {mdape:.2f}%")
print(f"R²    : {r2:.4f}")
print(f"R² log: {r2_log:.4f}")

# ==================================================
# ACTUAL VS PREDICTED
# ==================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test_reg,
    y_pred_reg,
    alpha=0.3,
    s=8
)

limit = [
    max(1, min(y_test_reg.min(), y_pred_reg.min())),
    max(y_test_reg.max(), y_pred_reg.max())
]

plt.plot(
    limit,
    limit,
    linestyle="--",
    color="red"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Actual Revenue (log scale)")
plt.ylabel("Predicted Revenue (log scale)")
plt.title("Actual vs Predicted Revenue")

plt.savefig(
    f"{REPORT_DIR}/actual_vs_predicted.png",
    bbox_inches="tight"
)

plt.close()

# ==================================================
# RESIDUAL ANALYSIS
# ==================================================

residuals = (
    y_test_reg
    -
    y_pred_reg
)

plt.figure(figsize=(8, 6))

sns.histplot(
    residuals.clip(
        residuals.quantile(0.01),
        residuals.quantile(0.99)
    ),
    bins=40,
    kde=True
)

plt.title("Residual Distribution (1st-99th percentile)")

plt.savefig(
    f"{REPORT_DIR}/residual_distribution.png",
    bbox_inches="tight"
)

plt.close()

# ==================================================
# REGRESSION FEATURE IMPORTANCE
# ==================================================

reg_importance = pd.DataFrame(
    {
        "Feature": regression_features,
        "Importance": reg_model.feature_importances_
    }
).sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 8))

sns.barplot(
    data=reg_importance.head(20),
    x="Importance",
    y="Feature"
)

plt.title("Regression Feature Importance")

plt.savefig(
    f"{REPORT_DIR}/regression_feature_importance.png",
    bbox_inches="tight"
)

plt.close()

# ==================================================
# REGRESSION SHAP
# (explains log-revenue when LOG_TARGET is on)
# ==================================================

try:

    background = joblib.load(
        f"{MODEL_DIR}/regression_shap_background.pkl"
    )

    background = background.sample(
        min(200, len(background)),
        random_state=42
    )

    explainer = shap.TreeExplainer(
        reg_model,
        background
    )

    sample_reg = X_test_reg.head(500)

    shap_values = explainer(
        sample_reg,
        check_additivity=False
    )

    plt.figure(figsize=(10, 8))

    shap.summary_plot(
        shap_values,
        sample_reg,
        show=False
    )

    plt.savefig(
        f"{REPORT_DIR}/regression_shap_summary.png",
        bbox_inches="tight"
    )

    plt.close()

except Exception as e:

    print("Regression SHAP Error:", e)

# ==================================================
# SAVE MODEL INSIGHT SAMPLES
# ==================================================

joblib.dump(
    X_test_cls.head(500),
    f"{MODEL_DIR}/classification_test_sample.pkl"
)

joblib.dump(
    X_test_reg.head(500),
    f"{MODEL_DIR}/regression_test_sample.pkl"
)

# ==================================================
# SAVE EVALUATION SUMMARY
# ==================================================

with open(
    f"{REPORT_DIR}/evaluation_summary.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("CLASSIFICATION RESULTS\n\n")

    file.write(f"Accuracy : {accuracy:.4f}\n")
    file.write(f"Precision : {precision:.4f}\n")
    file.write(f"Recall : {recall:.4f}\n")
    file.write(f"F1 Score : {f1:.4f}\n")
    file.write(f"ROC-AUC : {roc_auc:.4f}\n\n")

    file.write(
        classification_report(
            y_test_cls,
            y_pred_cls
        )
    )

    file.write("\n\nREGRESSION RESULTS\n\n")

    file.write(f"MAE : {mae:.4f}\n")
    file.write(f"RMSE : {rmse:.4f}\n")
    file.write(f"MAPE : {mape:.2f}\n")
    file.write(f"MdAPE : {mdape:.2f}\n")
    file.write(f"R² : {r2:.4f}\n")
    file.write(f"R² (log) : {r2_log:.4f}\n")

print("\nEvaluation Completed")
print(f"\nReports Generated: {REPORT_DIR}")
print("=" * 60)
