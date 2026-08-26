import streamlit as st
import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from predict_utils import predict

st.set_page_config(page_title="Predict Max EMI", page_icon="\U0001F4B0", layout="wide")
st.title("\U0001F4B0 Predict Maximum Safe Monthly EMI")
st.caption("Estimate the maximum monthly EMI an applicant can safely afford.")

with st.form("max_emi_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Personal**")
        age = st.number_input("Age", 18, 75, 32)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married"])
        education = st.selectbox("Education", ["High School", "Graduate", "Post Graduate", "Professional"])

        st.markdown("**Employment**")
        monthly_salary = st.number_input("Monthly Salary (INR)", 5000, 1000000, 45000, step=1000)
        employment_type = st.selectbox("Employment Type", ["Private", "Government", "Self-employed"])
        years_of_employment = st.number_input("Years of Employment", 0.0, 40.0, 3.0, step=0.5)
        company_type = st.selectbox("Company Type", ["Startup", "Small", "Mid-size", "Large Indian", "MNC"])

    with c2:
        st.markdown("**Housing & Family**")
        house_type = st.selectbox("House Type", ["Rented", "Own", "Family"])
        monthly_rent = st.number_input("Monthly Rent (INR)", 0, 200000, 10000, step=500)
        family_size = st.number_input("Family Size", 1, 15, 3)
        dependents = st.number_input("Dependents", 0, 10, 1)

        st.markdown("**Monthly Expenses**")
        school_fees = st.number_input("School Fees (INR)", 0, 100000, 0, step=500)
        college_fees = st.number_input("College Fees (INR)", 0, 100000, 0, step=500)
        travel_expenses = st.number_input("Travel Expenses (INR)", 0, 50000, 2000, step=200)
        groceries_utilities = st.number_input("Groceries & Utilities (INR)", 0, 100000, 8000, step=500)
        other_monthly_expenses = st.number_input("Other Monthly Expenses (INR)", 0, 100000, 3000, step=500)

    with c3:
        st.markdown("**Financial & Credit**")
        existing_loans = st.selectbox("Existing Loans?", ["No", "Yes"])
        current_emi_amount = st.number_input("Current EMI Amount (INR)", 0, 200000, 0, step=500)
        credit_score = st.number_input("Credit Score", 300, 850, 700)
        bank_balance = st.number_input("Bank Balance (INR)", 0, 10000000, 100000, step=1000)
        emergency_fund = st.number_input("Emergency Fund (INR)", 0, 5000000, 50000, step=1000)

        st.markdown("**Loan Request**")
        emi_scenario = st.selectbox(
            "EMI Scenario",
            ["E-commerce Shopping EMI", "Home Appliances EMI", "Vehicle EMI",
             "Personal Loan EMI", "Education EMI"],
        )
        requested_amount = st.number_input("Requested Amount (INR)", 5000, 2000000, 100000, step=1000)
        requested_tenure = st.number_input("Requested Tenure (months)", 3, 84, 24)

    submitted = st.form_submit_button("Calculate Max EMI", use_container_width=True, type="primary")

if submitted:
    raw = dict(
        age=age, gender=gender, marital_status=marital_status, education=education,
        monthly_salary=monthly_salary, employment_type=employment_type,
        years_of_employment=years_of_employment, company_type=company_type,
        house_type=house_type, monthly_rent=monthly_rent, family_size=family_size,
        dependents=dependents, school_fees=school_fees, college_fees=college_fees,
        travel_expenses=travel_expenses, groceries_utilities=groceries_utilities,
        other_monthly_expenses=other_monthly_expenses, existing_loans=existing_loans,
        current_emi_amount=current_emi_amount, credit_score=credit_score,
        bank_balance=bank_balance, emergency_fund=emergency_fund,
        emi_scenario=emi_scenario, requested_amount=requested_amount,
        requested_tenure=requested_tenure,
    )
    result = predict(raw)
    max_emi = result["max_monthly_emi"]
    requested_emi_est = requested_amount / requested_tenure

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Max Safe Monthly EMI", f"\u20b9{max_emi:,.0f}")
    m2.metric("Requested EMI (est.)", f"\u20b9{requested_emi_est:,.0f}")
    gap = max_emi - requested_emi_est
    m3.metric("Headroom", f"\u20b9{gap:,.0f}", delta=f"{gap:,.0f}")

    if requested_emi_est <= max_emi:
        st.success(
            f"The requested EMI (\u20b9{requested_emi_est:,.0f}/month) is within the applicant's "
            f"safe affordability limit of \u20b9{max_emi:,.0f}/month."
        )
    else:
        st.warning(
            f"The requested EMI (\u20b9{requested_emi_est:,.0f}/month) exceeds the safe affordability "
            f"limit of \u20b9{max_emi:,.0f}/month. Consider a longer tenure or lower amount."
        )

    st.info("Combine this with **Predict Eligibility** for the full risk picture.")
