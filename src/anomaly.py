from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer


def detect_anomalies(df, features, contamination=0.02):

    if len(df) < 20:
        raise ValueError("At least 20 records are required.")

    if not features:
        raise ValueError("Select at least one numerical feature.")

    # Validate selected features
    for column in features:
        if column not in df.columns:
            raise ValueError(f"Unknown column: {column}")

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{column} must be numeric.")

    # Prepare input features
    X = df[features].replace([np.inf, -np.inf], np.nan)

    if X.isna().all().any():
        raise ValueError("A selected feature contains no usable values.")

    # Handle missing numerical values
    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(X)

    # Train anomaly detection model
    model = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=1
    )

    predictions = model.fit_predict(X)

    # Store predictions
    result = df.copy()

    result["is_anomaly"] = predictions == -1
    result["anomaly_score"] = -model.decision_function(X)

    return result.sort_values(
        "anomaly_score",
        ascending=False
    )


if __name__ == "__main__":
    from ingestion import load_csv

    path = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"

    df, report = load_csv(path)

    results = detect_anomalies(
        df,
        features=["quantity", "unit_price"]
    )

    anomalies = results[results["is_anomaly"]]

    print("Total records:", len(results))
    print("Detected anomalies:", len(anomalies))

    print("\nTOP 10 ANOMALIES:")
    print(
        anomalies[
            ["transaction_id", "quantity", "unit_price", "anomaly_score"]
        ].head(10).to_string(index=False)
    )