from pathlib import Path
import pandas as pd
import numpy as np

# Reproducible random data
rng = np.random.default_rng(42)

N = 5000

# Generate business transactions
df = pd.DataFrame({
    "transaction_id": np.arange(1, N + 1),
    "date": pd.Timestamp("2025-01-01") + pd.to_timedelta(
        rng.integers(0, 365, N), unit="D"
    ),
    "region": rng.choice(
        ["North", "South", "East", "West"], N
    ),
    "category": rng.choice(
        ["Electronics", "Clothing", "Grocery", "Furniture"], N
    ),
    "quantity": rng.integers(1, 15, N),
    "unit_price": rng.uniform(100, 1500, N).round(2),
    "discount": rng.choice([0, 5, 10, 15, 20], N),
    "returned": rng.choice([0, 1], N, p=[0.95, 0.05])
})

# Introduce unusual transactions for anomaly detection
anomaly_indices = rng.choice(N, 25, replace=False)
df.loc[anomaly_indices, "quantity"] *= 10

# Update return status
return_probability = (
    0.02
    + 0.30 * (df["category"] == "Electronics")
    + 0.20 * (df["discount"] >= 15)
    + 0.20 * (df["quantity"] >= 10)
)

df["returned"] = (
    rng.random(N) < return_probability
).astype(int)

# Calculate revenue AFTER updating return status
df["revenue"] = (
    df["quantity"] * df["unit_price"]
    * (1 - df["discount"] / 100)
    * (1 - df["returned"])
).round(2)

# Save dataset
output = Path(__file__).resolve().parents[1] / "data" / "business_data.csv"

df.to_csv(output, index=False)

print("Dataset generated successfully!")
print("Shape:", df.shape)
print(df.head())
print("Saved to:", output)