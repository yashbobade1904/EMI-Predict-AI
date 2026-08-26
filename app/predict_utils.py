"""
EMIPredict AI - Shared prediction pipeline used by all Streamlit pages.
Loads trained artifacts once and exposes a single `predict()` function that
takes a raw applicant dict, engineers features, and returns both the
eligibility class and max affordable EMI.
"""
import os
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))
from feature_engineering import engineer_features, NUMERIC_FEATURE_COLS, CATEGORICAL_COLS

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


@st.cache_resource
def load_artifacts():
    classifier = joblib.load(os.path.join(MODELS_DIR, "best_classifier.pkl"))
    regressor = joblib.load(os.path.join(MODELS_DIR, "best_regressor.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "label_encoders.pkl"))
    target_encoder = joblib.load(os.path.join(MODELS_DIR, "target_encoder.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    return classifier, regressor, scaler, encoders, target_encoder, feature_cols


def build_input_row(raw: dict) -> pd.DataFrame:
    """raw: dict of the 22 original input fields collected from the form."""
    df = pd.DataFrame([raw])
    df = engineer_features(df)
    return df


def predict(raw: dict):
    classifier, regressor, scaler, encoders, target_encoder, feature_cols = load_artifacts()
    df = build_input_row(raw)

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        # Unseen category fallback -> first known class
        df[col] = df[col].astype(str).apply(lambda v: v if v in le.classes_ else le.classes_[0])
        df[col] = le.transform(df[col])

    X = df[feature_cols]
    X_scaled = scaler.transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    clf_pred = classifier.predict(X_scaled)[0]
    clf_proba = classifier.predict_proba(X_scaled)[0]
    eligibility = target_encoder.inverse_transform([clf_pred])[0]

    max_emi = float(regressor.predict(X_scaled)[0])
    max_emi = max(0.0, max_emi)

    proba_dict = {cls: float(p) for cls, p in zip(target_encoder.classes_, clf_proba)}

    return {
        "eligibility": eligibility,
        "probabilities": proba_dict,
        "max_monthly_emi": max_emi,
        "engineered": df.iloc[0].to_dict(),
    }
