"""
EMIPredict AI - Exploratory Data Analysis
Generates key plots + a business-insights summary from the engineered dataset.
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
OUT = "reports"
os.makedirs(OUT, exist_ok=True)


def run_eda(df: pd.DataFrame):
    # 1. Eligibility distribution
    plt.figure(figsize=(6, 4))
    order = df["emi_eligibility"].value_counts().index
    sns.countplot(data=df, x="emi_eligibility", order=order, palette="viridis")
    plt.title("EMI Eligibility Distribution")
    plt.tight_layout()
    plt.savefig(f"{OUT}/eligibility_distribution.png", dpi=120)
    plt.close()

    # 2. Eligibility by scenario
    plt.figure(figsize=(8, 5))
    ct = pd.crosstab(df["emi_scenario"], df["emi_eligibility"], normalize="index") * 100
    ct.plot(kind="bar", stacked=True, colormap="viridis", figsize=(8, 5))
    plt.title("Eligibility Rate (%) by EMI Scenario")
    plt.ylabel("% of applicants")
    plt.tight_layout()
    plt.savefig(f"{OUT}/eligibility_by_scenario.png", dpi=120)
    plt.close()

    # 3. Credit score distribution by eligibility
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="emi_eligibility", y="credit_score", palette="magma")
    plt.title("Credit Score by Eligibility Class")
    plt.tight_layout()
    plt.savefig(f"{OUT}/credit_score_by_eligibility.png", dpi=120)
    plt.close()

    # 4. Debt-to-income vs max_monthly_emi
    plt.figure(figsize=(7, 5))
    sample = df.sample(min(20000, len(df)), random_state=42)
    sns.scatterplot(data=sample, x="debt_to_income_ratio", y="max_monthly_emi",
                     hue="emi_eligibility", alpha=0.4, s=10, palette="viridis")
    plt.xlim(0, 2)
    plt.title("Debt-to-Income Ratio vs Max Monthly EMI")
    plt.tight_layout()
    plt.savefig(f"{OUT}/dti_vs_max_emi.png", dpi=120)
    plt.close()

    # 5. Correlation heatmap (numeric subset)
    num_cols = ["monthly_salary", "credit_score", "bank_balance", "emergency_fund",
                "debt_to_income_ratio", "expense_to_income_ratio", "risk_score",
                "requested_amount", "max_monthly_emi"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation: Key Financial Variables")
    plt.tight_layout()
    plt.savefig(f"{OUT}/correlation_heatmap.png", dpi=120)
    plt.close()

    # 6. Employment type vs eligibility
    plt.figure(figsize=(7, 5))
    ct2 = pd.crosstab(df["employment_type"], df["emi_eligibility"], normalize="index") * 100
    ct2.plot(kind="bar", stacked=True, colormap="plasma", figsize=(7, 5))
    plt.title("Eligibility Rate (%) by Employment Type")
    plt.ylabel("% of applicants")
    plt.tight_layout()
    plt.savefig(f"{OUT}/eligibility_by_employment.png", dpi=120)
    plt.close()

    # Business insights summary
    insights = []
    elig_rate = (df["emi_eligibility"] == "Eligible").mean() * 100
    insights.append(f"Overall eligibility rate: {elig_rate:.1f}% of {len(df):,} applicants.")

    by_scenario = df.groupby("emi_scenario")["emi_eligibility"].apply(
        lambda x: (x == "Eligible").mean() * 100
    ).sort_values(ascending=False)
    insights.append(f"Highest-eligibility scenario: {by_scenario.index[0]} ({by_scenario.iloc[0]:.1f}%).")
    insights.append(f"Lowest-eligibility scenario: {by_scenario.index[-1]} ({by_scenario.iloc[-1]:.1f}%).")

    corr_credit = df["credit_score"].corr(df["max_monthly_emi"])
    insights.append(f"Correlation between credit_score and max_monthly_emi: {corr_credit:.2f}.")

    avg_dti_not_elig = df.loc[df["emi_eligibility"] == "Not_Eligible", "debt_to_income_ratio"].mean()
    avg_dti_elig = df.loc[df["emi_eligibility"] == "Eligible", "debt_to_income_ratio"].mean()
    insights.append(
        f"Avg debt-to-income ratio: {avg_dti_elig:.2f} (Eligible) vs {avg_dti_not_elig:.2f} (Not_Eligible)."
    )

    with open(f"{OUT}/business_insights.md", "w") as f:
        f.write("# EMIPredict AI — EDA Business Insights\n\n")
        for i in insights:
            f.write(f"- {i}\n")

    print("EDA complete. Plots + insights saved to reports/")
    for i in insights:
        print("-", i)


if __name__ == "__main__":
    df = pd.read_csv("data/emi_features.csv")
    run_eda(df)
