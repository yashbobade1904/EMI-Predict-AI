# EMIPredict AI — Intelligent Financial Risk Assessment Platform

A complete, end-to-end capstone project: an ML-powered financial risk
assessment platform that predicts **EMI eligibility** (classification) and
**maximum safe monthly EMI** (regression) for loan applicants, with full
**MLflow** experiment tracking and a multi-page **Streamlit** web app.

## Project Structure

```
emipredict/
├── data/
│   ├── emi_prediction_dataset.csv   # raw input (400,800 records)
│   ├── emi_cleaned.csv              # after preprocessing
│   └── emi_features.csv             # after feature engineering
├── src/
│   ├── preprocessing.py             # data cleaning pipeline
│   ├── feature_engineering.py       # derived financial ratios/features
│   ├── eda.py                       # exploratory analysis + plots
│   └── train_models.py              # trains 6 models w/ MLflow tracking
├── app/
│   ├── app.py                       # Streamlit home page
│   ├── predict_utils.py             # shared prediction pipeline
│   ├── assets/                      # EDA plots + metrics for the app
│   └── pages/
│       ├── 1_Predict_Eligibility.py
│       ├── 2_Predict_Max_EMI.py
│       ├── 3_Data_Explorer.py
│       └── 4_Model_Performance.py
├── models/                          # trained model artifacts (.pkl)
├── reports/                         # EDA plots + business insights
├── mlflow.db                        # MLflow tracking store (SQLite)
├── requirements.txt
└── README.md
```

## Dataset

- **400,800 records**, 22 input features across 5 EMI scenarios
  (E-commerce Shopping, Home Appliances, Vehicle, Personal Loan, Education)
- **Targets:** `emi_eligibility` (3-class classification) and
  `max_monthly_emi` (regression)

## Pipeline

1. **Preprocessing** (`src/preprocessing.py`) — fixes mixed-type columns,
   standardizes inconsistent categories (e.g. gender casing), imputes
   missing values, removes duplicates.
2. **Feature Engineering** (`src/feature_engineering.py`) — derives 13 new
   features: debt-to-income ratio, expense-to-income ratio, disposable
   income, savings ratio, employment stability score, composite risk
   score, and more.
3. **EDA** (`src/eda.py`) — generates 6 visualizations and a business
   insights summary in `reports/`.
4. **Model Training** (`src/train_models.py`) — trains and MLflow-logs:

   | Task | Models | Best |
   |---|---|---|
   | Classification | Logistic Regression, Random Forest, **XGBoost** | XGBoost — 97.8% accuracy, 0.976 F1, 0.999 ROC-AUC |
   | Regression | Linear Regression, Random Forest, **XGBoost** | XGBoost — R²=0.99, RMSE ≈ ₹714, MAE ≈ ₹231 |

   Both targets from the brief (>90% accuracy, RMSE < ₹2000) were met.

5. **Streamlit App** (`app/`) — 4 pages: Home, Predict Eligibility,
   Predict Max EMI, Data Explorer, Model Performance.

## Running Locally

```bash
pip install -r requirements.txt

# (Artifacts are already trained and saved in models/ — skip to the app)
cd app
streamlit run app.py
```

To re-run the full pipeline from scratch:

```bash
cd src
python3 preprocessing.py
python3 feature_engineering.py
python3 eda.py
python3 train_models.py split
python3 train_models.py clf
python3 train_models.py reg1
python3 train_models.py reg2
python3 train_models.py reg3
python3 train_models.py reg_finalize
python3 train_models.py merge
```

To view the MLflow experiment dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# open http://localhost:5000
```

## Deploying to Streamlit Cloud

1. Push this repository to GitHub (see `.gitignore` — exclude the raw CSV
   if it's too large for your plan, or use Git LFS).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   GitHub.
3. Click **New app**, select this repo, set:
   - **Main file path:** `app/app.py`
   - **Python version:** 3.11+
4. Streamlit Cloud will install `requirements.txt` automatically and
   deploy. Your public URL will be live in a few minutes.
5. If the dataset/model files exceed GitHub's 100MB limit, use
   [Git LFS](https://git-lfs.github.com/) or host `models/*.pkl` in a
   cloud bucket and download them at app startup.

## Business Impact

- Automates loan eligibility assessment, cutting manual underwriting time.
- Standardizes risk scoring across 5 EMI scenarios.
- Gives loan officers instant, explainable eligibility + affordability
  estimates backed by 400K historical profiles.

## Tech Stack

Python · pandas · scikit-learn · XGBoost · MLflow · Streamlit · matplotlib/seaborn
