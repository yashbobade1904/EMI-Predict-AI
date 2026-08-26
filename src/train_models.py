"""
EMIPredict AI - Model Training with MLflow Tracking
Trains 3 classification models (EMI eligibility) and 3 regression models
(max monthly EMI), logs everything to MLflow, and saves the best of each
as production artifacts for the Streamlit app.
"""
import pandas as pd
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
import mlflow.xgboost
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from xgboost import XGBClassifier, XGBRegressor

from feature_engineering import CATEGORICAL_COLS, NUMERIC_FEATURE_COLS

mlflow.set_tracking_uri("sqlite:///mlflow.db")

RANDOM_STATE = 42


def prepare_data(df: pd.DataFrame):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    feature_cols = NUMERIC_FEATURE_COLS + CATEGORICAL_COLS
    X = df[feature_cols]

    y_clf_encoder = LabelEncoder()
    y_clf = y_clf_encoder.fit_transform(df["emi_eligibility"])
    y_reg = df["max_monthly_emi"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_cols)

    return X_scaled, y_clf, y_reg, encoders, y_clf_encoder, scaler, feature_cols


def train_classification(X_train, X_test, y_train, y_test, class_names):
    models = {
        "LogisticRegression": LogisticRegression(max_iter=500, n_jobs=-1),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=150, max_depth=14, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "XGBoostClassifier": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            n_jobs=-1, random_state=RANDOM_STATE,
            eval_metric="mlogloss", tree_method="hist",
        ),
    }

    results = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=f"clf_{name}"):
            t0 = time.time()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            proba = model.predict_proba(X_test)

            acc = accuracy_score(y_test, preds)
            prec = precision_score(y_test, preds, average="weighted", zero_division=0)
            rec = recall_score(y_test, preds, average="weighted", zero_division=0)
            f1 = f1_score(y_test, preds, average="weighted", zero_division=0)
            try:
                auc = roc_auc_score(y_test, proba, multi_class="ovr", average="weighted")
            except Exception:
                auc = np.nan

            mlflow.log_param("model_type", name)
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)
            mlflow.log_metric("f1_score", f1)
            if not np.isnan(auc):
                mlflow.log_metric("roc_auc", auc)
            mlflow.log_metric("train_time_sec", time.time() - t0)
            if name == "XGBoostClassifier":
                mlflow.xgboost.log_model(model, name="model")
            else:
                mlflow.sklearn.log_model(model, name="model")

            results[name] = {
                "model": model, "accuracy": acc, "precision": prec,
                "recall": rec, "f1_score": f1, "roc_auc": auc,
            }
            print(f"[CLF] {name}: acc={acc:.4f} f1={f1:.4f} auc={auc if np.isnan(auc) else round(auc,4)}")

    best_name = max(results, key=lambda k: results[k]["f1_score"])
    print(f"Best classification model: {best_name}")
    return results, best_name


REGRESSION_MODELS = {
    "LinearRegression": lambda: LinearRegression(),
    "RandomForestRegressor": lambda: RandomForestRegressor(
        n_estimators=30, max_depth=10, n_jobs=-1, random_state=RANDOM_STATE
    ),
    "XGBoostRegressor": lambda: XGBRegressor(
        n_estimators=150, max_depth=6, learning_rate=0.1,
        n_jobs=-1, random_state=RANDOM_STATE, tree_method="hist",
    ),
}


def train_one_regressor(name, X_train, X_test, y_train, y_test):
    model = REGRESSION_MODELS[name]()
    with mlflow.start_run(run_name=f"reg_{name}"):
        t0 = time.time()
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        mape = np.mean(np.abs((y_test - preds) / np.where(y_test == 0, 1, y_test))) * 100

        mlflow.log_param("model_type", name)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2_score", r2)
        mlflow.log_metric("mape", mape)
        mlflow.log_metric("train_time_sec", time.time() - t0)
        if name == "XGBoostRegressor":
            mlflow.xgboost.log_model(model, name="model")
        else:
            mlflow.sklearn.log_model(model, name="model")

        print(f"[REG] {name}: rmse={rmse:.2f} mae={mae:.2f} r2={r2:.4f} ({time.time()-t0:.1f}s)")
    return {"model": model, "rmse": rmse, "mae": mae, "r2_score": r2, "mape": mape}


def split_and_cache():
    """Prepare data once and cache the split so classification/regression
    stages (run as separate processes) use identical train/test rows."""
    df = pd.read_csv("data/emi_features.csv")
    X, y_clf, y_reg, encoders, y_clf_encoder, scaler, feature_cols = prepare_data(df)
    X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test = train_test_split(
        X, y_clf, y_reg, test_size=0.2, random_state=RANDOM_STATE, stratify=y_clf
    )
    joblib.dump(
        (X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test,
         encoders, y_clf_encoder, scaler, feature_cols),
        "models/_split_cache.pkl",
    )
    print("Split cached -> models/_split_cache.pkl")


def stage_classification():
    os.makedirs("models", exist_ok=True)
    mlflow.set_experiment("EMIPredict_AI")
    (X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test,
     encoders, y_clf_encoder, scaler, feature_cols) = joblib.load("models/_split_cache.pkl")

    clf_results, best_clf_name = train_classification(
        X_train, X_test, yclf_train, yclf_test, y_clf_encoder.classes_
    )
    joblib.dump(clf_results[best_clf_name]["model"], "models/best_classifier.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/label_encoders.pkl")
    joblib.dump(y_clf_encoder, "models/target_encoder.pkl")
    joblib.dump(feature_cols, "models/feature_cols.pkl")

    import json
    metrics = {k: {m: v[m] for m in v if m != "model"} for k, v in clf_results.items()}
    with open("models/classifier_metrics.json", "w") as f:
        json.dump({"best_classifier": best_clf_name, "classifier_metrics": metrics}, f, indent=2, default=str)
    print("Best classifier:", best_clf_name)


def stage_regression_one(model_name):
    """Train a single regressor and cache its result (called per-model to
    keep each process run short)."""
    os.makedirs("models", exist_ok=True)
    mlflow.set_experiment("EMIPredict_AI")
    (X_train, X_test, yclf_train, yclf_test, yreg_train, yreg_test,
     encoders, y_clf_encoder, scaler, feature_cols) = joblib.load("models/_split_cache.pkl")

    result = train_one_regressor(model_name, X_train, X_test, yreg_train, yreg_test)
    joblib.dump(result, f"models/_reg_result_{model_name}.pkl")


def stage_regression_finalize():
    import json
    results = {}
    for name in REGRESSION_MODELS:
        results[name] = joblib.load(f"models/_reg_result_{name}.pkl")

    best_name = min(results, key=lambda k: results[k]["rmse"])
    joblib.dump(results[best_name]["model"], "models/best_regressor.pkl")

    metrics = {k: {m: v[m] for m in v if m != "model"} for k, v in results.items()}
    with open("models/regressor_metrics.json", "w") as f:
        json.dump({"best_regressor": best_name, "regressor_metrics": metrics}, f, indent=2, default=str)

    for name in REGRESSION_MODELS:
        os.remove(f"models/_reg_result_{name}.pkl")
    print("Best regressor:", best_name)


def merge_summary():
    import json
    with open("models/classifier_metrics.json") as f:
        c = json.load(f)
    with open("models/regressor_metrics.json") as f:
        r = json.load(f)
    summary = {**c, **r}
    with open("models/metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    os.remove("models/_split_cache.pkl")
    print("Merged summary -> models/metrics_summary.json")


if __name__ == "__main__":
    import sys
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage == "split":
        split_and_cache()
    elif stage == "clf":
        stage_classification()
    elif stage == "reg1":
        stage_regression_one("LinearRegression")
    elif stage == "reg2":
        stage_regression_one("RandomForestRegressor")
    elif stage == "reg3":
        stage_regression_one("XGBoostRegressor")
    elif stage == "reg_finalize":
        stage_regression_finalize()
    elif stage == "merge":
        merge_summary()
    else:
        print("Unknown stage")
