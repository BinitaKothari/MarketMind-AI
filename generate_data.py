
import pandas as pd
import numpy as np
from pathlib import Path

# Reproducible synthetic data
rng = np.random.default_rng(42)

brands = ["Brand A", "Brand B", "Brand C", "Brand D"]

channels = ["TV", "Digital", "Social Media", "Search", "OOH"]

months = pd.date_range(
    start="2025-01-01",
    end="2025-12-01",
    freq="MS"
)

records = []

# Assumed attribution multipliers for demo purposes
channel_factors = {
    "TV": 2.5,
    "Digital": 3.2,
    "Social Media": 2.8,
    "Search": 3.5,
    "OOH": 2.0
}

for month in months:
    for brand in brands:
        for channel in channels:

            spend = round(rng.uniform(10000, 100000), 2)

            factor = channel_factors[channel]
            revenue = round(
                spend * factor * rng.uniform(0.8, 1.2),
                2
            )

            roi = round(
                (revenue - spend) / spend * 100,
                2
            )

            records.append({
                "Month": month,
                "Brand": brand,
                "Channel": channel,
                "Marketing_Spend": spend,
                "Attributed_Revenue": revenue,
                "ROI_Percent": roi
            })

df = pd.DataFrame(records)

Path("data").mkdir(exist_ok=True)

df.to_csv(
    "data/marketing_data.csv",
    index=False
)

print("Synthetic marketing dataset created!")
print("Total rows:", len(df))
print(df.head())
