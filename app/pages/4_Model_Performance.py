import streamlit as st
import pandas as pd
import json
import os

st.set_page_config(page_title="Model Performance", page_icon="\U0001F9EA", layout="wide")
st.title("\U0001F9EA Model Performance & MLflow Tracking")
st.caption("Comparison of all models trained during MLflow-tracked experimentation.")

ASSETS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")
with open(os.path.join(ASSETS, "metrics_summary.json")) as f:
    summary = json.load(f)

st.subheader("Classification Models — EMI Eligibility")
clf_df = pd.DataFrame(summary["classifier_metrics"]).T
clf_df = clf_df[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
clf_df.columns = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
st.dataframe(clf_df.style.format("{:.4f}").highlight_max(axis=0, color="#d4f4dd"), use_container_width=True)
st.success(f"**Best Classifier:** {summary['best_classifier']} — selected and deployed to production.")

st.markdown("---")

st.subheader("Regression Models — Maximum Monthly EMI")
reg_df = pd.DataFrame(summary["regressor_metrics"]).T
reg_df = reg_df[["rmse", "mae", "r2_score", "mape"]]
reg_df.columns = ["RMSE (INR)", "MAE (INR)", "R² Score", "MAPE (%)"]
st.dataframe(
    reg_df.style.format("{:.2f}")
    .highlight_min(subset=["RMSE (INR)", "MAE (INR)"], color="#d4f4dd")
    .highlight_max(subset=["R² Score"], color="#d4f4dd"),
    use_container_width=True,
)
st.success(f"**Best Regressor:** {summary['best_regressor']} — selected and deployed to production.")

st.markdown("---")
st.subheader("MLflow Experiment Tracking")
st.markdown(
    """
All 6 models (3 classification + 3 regression) were trained and logged as
individual MLflow runs under the **`EMIPredict_AI`** experiment, tracking:

- Model parameters and hyperparameters
- Full metric sets (accuracy/F1/ROC-AUC for classifiers; RMSE/MAE/R²/MAPE for regressors)
- Training time
- Serialized model artifacts for the model registry

To view the full interactive MLflow dashboard locally, run from the project root:
    """
)
st.code("mlflow ui --backend-store-uri sqlite:///mlflow.db", language="bash")
st.caption("Then open http://localhost:5000 in your browser.")
