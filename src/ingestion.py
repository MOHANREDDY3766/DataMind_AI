from pathlib import Path
import pandas as pd

MAX_ROWS = 100_000


def load_csv(source):
    # Read CSV with a row limit
    df = pd.read_csv(source, nrows=MAX_ROWS + 1)

    if len(df) > MAX_ROWS:
        raise ValueError("Dataset exceeds 100,000 rows.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Clean column names
    df.columns = df.columns.str.strip()

    if not df.columns.is_unique:
        raise ValueError("Duplicate column names detected.")

    # Remove completely empty records
    original_rows = len(df)
    df = df.dropna(how="all").reset_index(drop=True)

    if df.empty:
        raise ValueError("No usable records found.")

    # Generate data quality report
    report = {
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "empty_rows_removed": original_rows - len(df),
        "missing_by_column": df.isna().sum().to_dict(),
        "data_types": df.dtypes.astype(str).to_dict()
    }

    return df, report


if __name__ == "__main__":
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "business_data.csv"
    )

    df, report = load_csv(path)

    print("DATA INGESTION SUCCESSFUL")

    for key, value in report.items():
        print(f"{key}: {value}")