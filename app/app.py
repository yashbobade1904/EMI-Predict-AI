import streamlit as st

st.set_page_config(
    page_title="EMIPredict AI",
    page_icon="\U0001F4B3",
    layout="wide",
)

st.title("\U0001F4B3 EMIPredict AI")
st.subheader("Intelligent Financial Risk Assessment Platform")

st.markdown(
    """
Welcome to **EMIPredict AI** — a machine-learning-powered platform that assesses
EMI eligibility and recommends a safe maximum monthly EMI, trained on
**400,000** financial profiles across 5 lending scenarios.

### What this app does
- **Predict EMI Eligibility** — classify an applicant as `Eligible`,
  `High_Risk`, or `Not_Eligible` using an XGBoost classifier (97.8% accuracy).
- **Predict Max Monthly EMI** — estimate the maximum safe monthly EMI amount
  using an XGBoost regressor (R² = 0.99, RMSE ≈ ₹714).
- **Data Explorer** — browse EDA insights and visualizations from the
  underlying dataset.
- **Model Performance** — compare all 6 trained models (3 classification +
  3 regression) and their MLflow-tracked metrics.

### How to use it
Use the sidebar to navigate between pages. Start with **Predict Eligibility**
to check whether an applicant qualifies for a loan, then use **Predict Max
EMI** to see how much they could safely borrow.
    """
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Records Trained On", "400,000")
col2.metric("Input Features", "22 raw → 38 engineered")
col3.metric("Classifier Accuracy", "97.8%")
col4.metric("Regressor R²", "0.99")

st.info(
    "This is a decision-support tool. Predictions are estimates based on "
    "historical patterns and should be combined with human underwriting "
    "judgment for real lending decisions.",
    icon="\u2139\ufe0f",
)
