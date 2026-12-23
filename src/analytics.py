from pathlib import Path
import duckdb
import pandas as pd


def get_kpis(df):
    # Connect to an in-memory database
    with duckdb.connect(":memory:") as con:
        con.register("business_data", df)

        query = """
        SELECT
            COUNT(*) AS total_transactions,
            ROUND(SUM(revenue), 2) AS total_revenue,
            ROUND(AVG(revenue), 2) AS avg_transaction_value,
            SUM(quantity) AS total_units_ordered,
            ROUND(AVG(returned) * 100, 2) AS return_rate
        FROM business_data
        """

        return con.execute(query).df()


def quote_column(column, df):
    # Validate and safely quote SQL column identifiers
    if column not in df.columns:
        raise ValueError(f"Unknown column: {column}")

    return '"' + column.replace('"', '""') + '"'


def group_analysis(df, group_by, metric):

    group = quote_column(group_by, df)
    value = quote_column(metric, df)

    if not pd.api.types.is_numeric_dtype(df[metric]):
        raise ValueError("Metric must be numeric.")

    with duckdb.connect(":memory:") as con:
        con.register("business_data", df)

        query = f"""
        SELECT
            {group} AS group_value,
            ROUND(SUM({value}), 2) AS total
        FROM business_data
        GROUP BY {group}
        ORDER BY total DESC
        """

        return con.execute(query).df()


def monthly_revenue(df):

    with duckdb.connect(":memory:") as con:
        con.register("business_data", df)

        query = """
        SELECT
            DATE_TRUNC('month', TRY_CAST(date AS DATE)) AS month,
            ROUND(SUM(revenue), 2) AS monthly_revenue
        FROM business_data
        WHERE TRY_CAST(date AS DATE) IS NOT NULL
        GROUP BY 1
        ORDER BY 1
        """

        return con.execute(query).df()


if __name__ == "__main__":
    from ingestion import load_csv

    path = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"
    df, report = load_csv(path)

    print("\nBUSINESS KPIs")
    print(get_kpis(df).to_string(index=False))

    print("\nREVENUE BY REGION")
    print(group_analysis(df, "region", "revenue"))

    print("\nREVENUE BY CATEGORY")
    print(group_analysis(df, "category", "revenue"))

    print("\nMONTHLY REVENUE")
    print(monthly_revenue(df))