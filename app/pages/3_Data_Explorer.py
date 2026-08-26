import streamlit as st
import os

st.set_page_config(page_title="Data Explorer", page_icon="\U0001F4CA", layout="wide")
st.title("\U0001F4CA Data Explorer & EDA Insights")
st.caption("Exploratory analysis of the 400,000-record EMI dataset used to train these models.")

ASSETS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")

with open(os.path.join(ASSETS, "business_insights.md"), encoding="utf-8") as f:
    st.markdown(f.read())

st.markdown("---")

c1, c2 = st.columns(2)
with c1:
    st.subheader("Eligibility Distribution")
    st.image(os.path.join(ASSETS, "eligibility_distribution.png"), use_container_width=True)
with c2:
    st.subheader("Eligibility Rate by EMI Scenario")
    st.image(os.path.join(ASSETS, "eligibility_by_scenario.png"), use_container_width=True)

c3, c4 = st.columns(2)
with c3:
    st.subheader("Credit Score by Eligibility Class")
    st.image(os.path.join(ASSETS, "credit_score_by_eligibility.png"), use_container_width=True)
with c4:
    st.subheader("Eligibility Rate by Employment Type")
    st.image(os.path.join(ASSETS, "eligibility_by_employment.png"), use_container_width=True)

c5, c6 = st.columns(2)
with c5:
    st.subheader("Debt-to-Income vs Max Monthly EMI")
    st.image(os.path.join(ASSETS, "dti_vs_max_emi.png"), use_container_width=True)
with c6:
    st.subheader("Correlation: Key Financial Variables")
    st.image(os.path.join(ASSETS, "correlation_heatmap.png"), use_container_width=True)
