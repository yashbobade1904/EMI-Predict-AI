"""
EMIPredict AI - Feature Engineering Module
Derives financial ratios and risk-scoring features from cleaned data.
"""
import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Total monthly obligations & expenses ---
    df["total_monthly_expenses"] = (
        df["monthly_rent"] + df["school_fees"] + df["college_fees"]
        + df["travel_expenses"] + df["groceries_utilities"]
        + df["other_monthly_expenses"] + df["current_emi_amount"]
    )

    # --- Core affordability ratios ---
    df["debt_to_income_ratio"] = (
        df["current_emi_amount"] / df["monthly_salary"].replace(0, np.nan)
    ).fillna(0)

    df["expense_to_income_ratio"] = (
        df["total_monthly_expenses"] / df["monthly_salary"].replace(0, np.nan)
    ).fillna(0)

    df["disposable_income"] = df["monthly_salary"] - df["total_monthly_expenses"]

    df["disposable_income_ratio"] = (
        df["disposable_income"] / df["monthly_salary"].replace(0, np.nan)
    ).fillna(0)

    # --- Savings & liquidity ---
    df["savings_to_income_ratio"] = (
        df["bank_balance"] / df["monthly_salary"].replace(0, np.nan)
    ).fillna(0)

    df["emergency_fund_months"] = (
        df["emergency_fund"] / df["total_monthly_expenses"].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0)

    # --- Requested loan affordability ---
    df["requested_emi_est"] = df["requested_amount"] / df["requested_tenure"].replace(0, np.nan)
    df["requested_emi_to_income_ratio"] = (
        df["requested_emi_est"] / df["monthly_salary"].replace(0, np.nan)
    ).fillna(0)

    # --- Dependents & family burden ---
    df["dependents_ratio"] = df["dependents"] / df["family_size"].replace(0, np.nan)
    df["dependents_ratio"] = df["dependents_ratio"].fillna(0)

    # --- Employment stability score (0-1) ---
    stability_map = {"Government": 1.0, "Private": 0.7, "Self-employed": 0.4}
    df["employment_stability_score"] = df["employment_type"].map(stability_map).fillna(0.5)
    df["employment_stability_score"] *= np.clip(df["years_of_employment"] / 10, 0, 1) * 0.5 + 0.5

    # --- Composite credit risk score (0-100), blends credit score + affordability ---
    credit_norm = (df["credit_score"] - 300) / (850 - 300)
    df["risk_score"] = (
        credit_norm * 50
        + (1 - df["debt_to_income_ratio"].clip(0, 1)) * 30
        + df["employment_stability_score"] * 20
    ).clip(0, 100)

    # --- Interaction feature: age x years of employment (career maturity) ---
    df["career_maturity"] = df["age"] * df["years_of_employment"]

    # Replace any remaining inf/-inf from ratio ops
    df = df.replace([np.inf, -np.inf], 0)

    return df


CATEGORICAL_COLS = [
    "gender", "marital_status", "education", "employment_type",
    "company_type", "house_type", "existing_loans", "emi_scenario",
]

NUMERIC_FEATURE_COLS = [
    "age", "monthly_salary", "years_of_employment", "monthly_rent",
    "family_size", "dependents", "school_fees", "college_fees",
    "travel_expenses", "groceries_utilities", "other_monthly_expenses",
    "current_emi_amount", "credit_score", "bank_balance", "emergency_fund",
    "requested_amount", "requested_tenure",
    "total_monthly_expenses", "debt_to_income_ratio", "expense_to_income_ratio",
    "disposable_income", "disposable_income_ratio", "savings_to_income_ratio",
    "emergency_fund_months", "requested_emi_est", "requested_emi_to_income_ratio",
    "dependents_ratio", "employment_stability_score", "risk_score",
    "career_maturity",
]

if __name__ == "__main__":
    df = pd.read_csv("data/emi_cleaned.csv")
    df_fe = engineer_features(df)
    df_fe.to_csv("data/emi_features.csv", index=False)
    print("Engineered feature set shape:", df_fe.shape)
    print("New features added:", set(df_fe.columns) - set(df.columns))
