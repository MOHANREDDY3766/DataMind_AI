from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, mean_absolute_error,
    mean_squared_error, r2_score
)


def train_model(df, target, features, task="classification"):

    if task not in ["classification", "regression"]:
        raise ValueError("Invalid task.")

    if not features or target in features:
        raise ValueError("Select valid features.")

    data = df[features + [target]].dropna(subset=[target])

    if len(data) < 50:
        raise ValueError("At least 50 records required.")

    X = data[features].copy()
    y = data[target]

    numerical = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numerical]

    X[numerical] = X[numerical].replace([np.inf, -np.inf], np.nan)

    for col in categorical:
        X[col] = X[col].astype("string").fillna("__missing__")

    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median", keep_empty_features=True),
         numerical),
        ("cat", OneHotEncoder(handle_unknown="ignore", max_categories=30),
         categorical)
    ])

    if task == "classification":
        y = y.astype(str)

        if not 2 <= y.nunique() <= 20 or y.value_counts().min() < 5:
            raise ValueError("Insufficient or unsupported target classes.")

        model = RandomForestClassifier(
            n_estimators=100, random_state=42, n_jobs=1
        )
        baseline = DummyClassifier(strategy="most_frequent")
        stratify = y

    else:
        y = pd.to_numeric(y, errors="raise")

        if not np.isfinite(y).all():
            raise ValueError("Invalid regression target.")

        model = RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=1
        )
        baseline = DummyRegressor(strategy="mean")
        stratify = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    baseline.fit(X_train, y_train)
    baseline_predictions = baseline.predict(X_test)

    if task == "classification":
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
            "f1_macro": f1_score(y_test, predictions, average="macro"),
            "baseline_accuracy": accuracy_score(y_test, baseline_predictions)
        }
    else:
        metrics = {
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": np.sqrt(mean_squared_error(y_test, predictions)),
            "r2": r2_score(y_test, predictions),
            "baseline_mae": mean_absolute_error(y_test, baseline_predictions)
        }

    return pipeline, metrics


if __name__ == "__main__":

    from ingestion import load_csv

    path = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"
    df, _ = load_csv(path)

    model, metrics = train_model(
        df,
        target="returned",
        features=[
            "region", "category", "quantity",
            "unit_price", "discount"
        ],
        task="classification"
    )

    print("MODEL TRAINED SUCCESSFULLY")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")