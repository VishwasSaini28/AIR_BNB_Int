import os
import joblib
import shap
import numpy as np
import pandas as pd

import streamlit as st
import matplotlib.pyplot as plt


# ==================================================
# MODEL INSIGHTS PAGE
# ==================================================

def model_insights_page(
    regression_model,
    classification_model,
    df,
    classification_features,
    regression_features,
    classification_encoders,
    regression_encoders
):

    REPORT_DIR = "reports"

    st.title("🧠 Insights")

    st.markdown(
        """
        Understand how the machine learning models
        make predictions and evaluate performance.
        """
    )

    st.divider()

    # ==================================================
    # EVALUATION SUMMARY
    # ==================================================

    st.subheader(
        "📊 Evaluation Summary"
    )

    summary_path = os.path.join(
        REPORT_DIR,
        "evaluation_summary.txt"
    )

    if os.path.exists(summary_path):

        with open(
            summary_path,
            "r",
            encoding="utf-8"
        ) as file:

            summary = file.read()

        st.text_area(
            "Model Evaluation",
            summary,
            height=350
        )

    else:

        st.warning(
            "evaluation_summary.txt not found."
        )

    st.divider()

    # ==================================================
    # CLASSIFICATION MODEL
    # ==================================================

    st.header(
        "🎯 Demand Classification"
    )

    col1, col2 = st.columns(2)

    with col1:

        roc_path = os.path.join(
            REPORT_DIR,
            "roc_curve.png"
        )

        if os.path.exists(roc_path):

            st.image(
                roc_path,
                caption="ROC Curve",
                width="stretch"
            )

    with col2:

        cm_path = os.path.join(
            REPORT_DIR,
            "confusion_matrix.png"
        )

        if os.path.exists(cm_path):

            st.image(
                cm_path,
                caption="Confusion Matrix",
                width="stretch"
            )

    st.divider()

    clf_imp = os.path.join(
        REPORT_DIR,
        "classification_feature_importance.png"
    )

    if os.path.exists(clf_imp):

        st.subheader(
            "📌 Demand Drivers"
        )

        st.image(
            clf_imp,
            width="stretch"
        )

    st.divider()

    cls_shap = os.path.join(
        REPORT_DIR,
        "classification_shap_summary.png"
    )

    if os.path.exists(cls_shap):

        st.subheader(
            "🔍 Classification SHAP"
        )

        st.image(
            cls_shap,
            width="stretch"
        )

    st.divider()

    # ==================================================
    # REGRESSION MODEL
    # ==================================================

    st.header(
        "💰 Revenue Prediction"
    )

    actual_pred = os.path.join(
        REPORT_DIR,
        "actual_vs_predicted.png"
    )

    if os.path.exists(actual_pred):

        st.image(
            actual_pred,
            caption="Actual vs Predicted",
            width="stretch"
        )

    residual = os.path.join(
        REPORT_DIR,
        "residual_distribution.png"
    )

    if os.path.exists(residual):

        st.image(
            residual,
            caption="Residual Analysis",
            width="stretch"
        )

    reg_imp = os.path.join(
        REPORT_DIR,
        "regression_feature_importance.png"
    )

    if os.path.exists(reg_imp):

        st.subheader(
            "📈 Revenue Drivers"
        )

        st.image(
            reg_imp,
            width="stretch"
        )

    reg_shap = os.path.join(
        REPORT_DIR,
        "regression_shap_summary.png"
    )

    if os.path.exists(reg_shap):

        st.subheader(
            "🔍 Revenue SHAP"
        )

        st.image(
            reg_shap,
            width="stretch"
        )

    st.divider()

    # ==================================================
    # EXPLAIN INDIVIDUAL LISTING
    # ==================================================

    st.header(
        "🧠 Explain Individual Listing"
    )

    listing_id = st.slider(
        "Select Listing",
        0,
        len(df) - 1,
        0
    )

    row = df.iloc[[listing_id]].copy()

    # ==================================================
    # REGRESSION PREPARATION
    # ==================================================

    reg_input = pd.DataFrame()

    for feature in regression_features:

        if feature in row.columns:

            reg_input[feature] = row[feature]

        else:

            reg_input[feature] = 0

    for col, encoder in regression_encoders.items():

        if col in reg_input.columns:

            reg_input[col] = (
                reg_input[col]
                .fillna("Unknown")
                .astype(str)
            )

            known = set(
                encoder.classes_
            )

            reg_input[col] = (
                reg_input[col]
                .apply(
                    lambda x:
                    x
                    if x in known
                    else encoder.classes_[0]
                )
            )

            reg_input[col] = encoder.transform(
                reg_input[col]
            )

    reg_input = reg_input.fillna(0)

    # ==================================================
    # CLASSIFICATION PREPARATION
    # ==================================================

    cls_input = pd.DataFrame()

    for feature in classification_features:

        if feature in row.columns:

            cls_input[feature] = row[feature]

        else:

            cls_input[feature] = 0

    for col, encoder in classification_encoders.items():

        if col in cls_input.columns:

            cls_input[col] = (
                cls_input[col]
                .fillna("Unknown")
                .astype(str)
            )

            known = set(
                encoder.classes_
            )

            cls_input[col] = (
                cls_input[col]
                .apply(
                    lambda x:
                    x
                    if x in known
                    else encoder.classes_[0]
                )
            )

            cls_input[col] = encoder.transform(
                cls_input[col]
            )

    cls_input = cls_input.fillna(0)

    # ==================================================
    # PREDICTIONS
    # ==================================================

    revenue = float(
        regression_model.predict(
            reg_input
        )[0]
    )

    demand_prob = float(
        classification_model
        .predict_proba(
            cls_input
        )[0][1]
    )

    confidence = max(
        demand_prob,
        1 - demand_prob
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.metric(
            "Revenue",
            f"₹{revenue:,.0f}"
        )

    with c2:

        st.metric(
            "Demand",
            f"{demand_prob:.2%}"
        )

    with c3:

        st.metric(
            "Confidence",
            f"{confidence:.2%}"
        )

    st.divider()

