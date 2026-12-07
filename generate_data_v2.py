
from pathlib import Path
import numpy as np
import pandas as pd

# ==================================================
# MARKETMIND AI V2
# SYNTHETIC WEEKLY FMCG MARKETING & SALES DATA
# ==================================================

rng = np.random.default_rng(42)

# Output directory
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 1. CONFIGURATION
# ==================================================

brands = {
    "FreshBite": {
        "base_units": 42000,
        "price": 4.5
    },
    "PureGlow": {
        "base_units": 31000,
        "price": 7.0
    },
    "NutriPlus": {
        "base_units": 37000,
        "price": 5.5
    },
    "HomeEase": {
        "base_units": 28000,
        "price": 8.0
    }
}

markets = {
    "US": 1.25,
    "UK": 0.90,
    "Germany": 0.95,
    "India": 1.40
}

channels = {
    "TV": 1.00,
    "Search": 0.55,
    "Social Media": 0.65,
    "Digital Video": 0.75,
    "OOH": 0.45
}

# 104 complete Monday-Sunday weeks
# 01-Jan-2024 through 28-Dec-2025
weeks = pd.date_range(
    start="2024-01-01",
    end="2025-12-22",
    freq="W-MON"
)

media_rows = []
sales_rows = []

# ==================================================
# 2. GENERATE WEEKLY DATA
# ==================================================

for week_index, week in enumerate(weeks):

    year = week.year
    quarter = (week.month - 1) // 3 + 1
    week_number = week.isocalendar().week

    # Weekly trend
    trend = 1 + 0.0012 * week_index

    # Seasonal variation
    if week.month in [10, 11, 12]:
        seasonality = 1.15
    elif week.month in [6, 7, 8]:
        seasonality = 0.95
    else:
        seasonality = 1.00

    for brand, brand_info in brands.items():

        for market, market_factor in markets.items():

            channel_spend = {}

            # ======================================
            # 2A. MARKETING DATA
            # ======================================

            for channel, channel_factor in channels.items():

                spend = round(
                    rng.uniform(2000, 6250)
                    * channel_factor
                    * market_factor,
                    2
                )

                # Simulated CPM
                cpm = rng.uniform(4, 12)

                impressions = int(
                    spend / cpm * 1000
                )

                channel_spend[channel] = spend

                media_rows.append({
                    "Week": week,
                    "Year": year,
                    "Quarter": quarter,
                    "Week_Number": week_number,
                    "Brand": brand,
                    "Market": market,
                    "Channel": channel,
                    "Marketing_Spend": spend,
                    "Impressions": impressions,
                    "CPM": round(cpm, 2)
                })

            total_spend = sum(channel_spend.values())

            # ======================================
            # 2B. PRICING
            # ======================================

            average_price = round(
                brand_info["price"]
                * rng.uniform(0.92, 1.12),
                2
            )

            # ======================================
            # 2C. DISTRIBUTION
            # ======================================

            distribution = round(
                rng.uniform(0.65, 0.98),
                3
            )

            # ======================================
            # 2D. PROMOTIONS
            # ======================================

            promotion_flag = int(
                rng.random() < 0.30
            )

            promotion_effect = (
                1.15 if promotion_flag else 1.00
            )

            # ======================================
            # 2E. MARKETING RESPONSE
            # ======================================

            # Illustrative diminishing returns
            media_effect = (
                1 + 0.18
                * np.log1p(total_spend / 12500)
            )

            # ======================================
            # 2F. SALES GENERATION
            # ======================================

            weekly_base_units = (
                brand_info["base_units"] / 4.33
            )

            price_effect = (
                brand_info["price"] / average_price
            ) ** 1.2

            random_noise = rng.uniform(
                0.92, 1.08
            )

            units_sold = (
                weekly_base_units
                * market_factor
                * distribution
                * seasonality
                * trend
                * media_effect
                * promotion_effect
                * price_effect
                * random_noise
            )

            units_sold = max(
                0, int(round(units_sold))
            )

            sales_revenue = round(
                units_sold * average_price,
                2
            )

            sales_rows.append({
                "Week": week,
                "Year": year,
                "Quarter": quarter,
                "Week_Number": week_number,
                "Brand": brand,
                "Market": market,
                "Average_Price": average_price,
                "Distribution": distribution,
                "Promotion_Flag": promotion_flag,
                "Units_Sold": units_sold,
                "Sales_Revenue": sales_revenue,
                "Total_Marketing_Spend": round(
                    total_spend, 2
                )
            })

# ==================================================
# 3. CREATE DATAFRAMES
# ==================================================

media_df = pd.DataFrame(media_rows)
sales_df = pd.DataFrame(sales_rows)

# Sort records
media_df = media_df.sort_values(
    ["Week", "Brand", "Market", "Channel"]
).reset_index(drop=True)

sales_df = sales_df.sort_values(
    ["Week", "Brand", "Market"]
).reset_index(drop=True)

# ==================================================
# 4. SAVE CSV FILES
# ==================================================

media_file = OUTPUT_DIR / "marketing_data_v2.csv"
sales_file = OUTPUT_DIR / "sales_data_v2.csv"

media_df.to_csv(media_file, index=False)
sales_df.to_csv(sales_file, index=False)

# ==================================================
# 5. VALIDATION
# ==================================================

expected_media_rows = (
    len(weeks) * len(brands)
    * len(markets) * len(channels)
)

expected_sales_rows = (
    len(weeks) * len(brands) * len(markets)
)

assert len(media_df) == expected_media_rows
assert len(sales_df) == expected_sales_rows

assert not media_df.isna().any().any()
assert not sales_df.isna().any().any()

assert (media_df["Marketing_Spend"] >= 0).all()
assert (sales_df["Units_Sold"] >= 0).all()

# Check that weekly channel spend reconciles
# with the spend recorded in the sales dataset.
media_totals = (
    media_df.groupby(
        ["Week", "Brand", "Market"]
    )["Marketing_Spend"]
    .sum()
    .reset_index(name="Calculated_Spend")
)

check = sales_df.merge(
    media_totals,
    on=["Week", "Brand", "Market"],
    validate="one_to_one"
)

assert np.allclose(
    check["Total_Marketing_Spend"],
    check["Calculated_Spend"],
    atol=0.01
)

# ==================================================
# 6. PRINT RESULTS
# ==================================================

print("\n" + "=" * 55)
print("MARKETMIND AI V2 - WEEKLY DATA GENERATION")
print("=" * 55)

print(f"\nWeeks generated: {len(weeks)}")
print(f"Brands: {len(brands)}")
print(f"Markets: {len(markets)}")
print(f"Marketing channels: {len(channels)}")

print(f"\nMarketing records: {len(media_df):,}")
print(f"Sales records: {len(sales_df):,}")

print("\nMarketing data sample:")
print(media_df.head())

print("\nSales data sample:")
print(sales_df.head())

print("\nTotal marketing spend:")
print(f"${media_df['Marketing_Spend'].sum():,.2f}")

print("\nTotal sales revenue:")
print(f"${sales_df['Sales_Revenue'].sum():,.2f}")

print("\nFiles saved:")
print(media_file)
print(sales_file)

print("\nVALIDATION PASSED!")
print("=" * 55)
