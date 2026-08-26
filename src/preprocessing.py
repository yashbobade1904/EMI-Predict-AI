"""
EMIPredict AI - Data Preprocessing Module
Cleans the raw 400K record EMI dataset: fixes mixed types, inconsistent
categories, missing values, and duplicates.
"""
import pandas as pd
import numpy as np


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)

    # --- 1. Fix numeric columns stored as text (some with trailing .0, some without) ---
    numeric_cols = ["age", "monthly_salary", "bank_balance"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # --- 2. Standardize categorical inconsistencies ---
    gender_map = {
        "male": "Male", "MALE": "Male", "M": "Male", "Male": "Male",
        "female": "Female", "FEMALE": "Female", "F": "Female", "Female": "Female",
    }
    df["gender"] = df["gender"].map(gender_map).fillna(df["gender"])

    for col in ["marital_status", "education", "employment_type",
                "company_type", "house_type", "existing_loans",
                "emi_scenario", "emi_eligibility"]:
        df[col] = df[col].astype(str).str.strip()

    # --- 3. Drop exact duplicate rows ---
    df = df.drop_duplicates()

    # --- 4. Handle missing values ---
    # Numeric: median imputation (robust to outliers in financial data)
    numeric_impute_cols = [
        "age", "monthly_salary", "years_of_employment", "monthly_rent",
        "school_fees", "college_fees", "travel_expenses",
        "groceries_utilities", "other_monthly_expenses",
        "current_emi_amount", "credit_score", "bank_balance",
        "emergency_fund", "requested_amount", "requested_tenure",
    ]
    for col in numeric_impute_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Categorical: mode imputation
    categorical_impute_cols = ["education"]
    for col in categorical_impute_cols:
        if col in df.columns:
            df[col] = df[col].replace("nan", np.nan)
            df[col] = df[col].fillna(df[col].mode()[0])

    # --- 5. Sanity-clip physically impossible values ---
    df["age"] = df["age"].clip(18, 75)
    df["credit_score"] = df["credit_score"].clip(300, 850)
    df["monthly_salary"] = df["monthly_salary"].clip(lower=1000)

    # --- 6. Reset index ---
    df = df.reset_index(drop=True)
    return df


def data_quality_report(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
    }


if __name__ == "__main__":
    df = load_and_clean("data/emi_prediction_dataset.csv")
    report = data_quality_report(df)
    print("Data quality report after cleaning:", report)
    df.to_csv("data/emi_cleaned.csv", index=False)
    print("Saved cleaned dataset -> data/emi_cleaned.csv")
