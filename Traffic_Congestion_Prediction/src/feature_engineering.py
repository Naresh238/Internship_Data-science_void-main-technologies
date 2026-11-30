from pathlib import Path
import numpy as np
import pandas as pd

INPUT_PATH = Path("data/processed/traffic_cleaned.csv")
OUTPUT_PATH = Path("data/processed/traffic_features.csv")

print("=" * 60)
print("TRAFFIC FEATURE ENGINEERING")
print("=" * 60)

df = pd.read_csv(INPUT_PATH)
df["date_time"] = pd.to_datetime(df["date_time"])

df = df.sort_values("date_time").reset_index(drop=True)

df["hour"] = df["date_time"].dt.hour
df["day"] = df["date_time"].dt.day
df["day_of_week"] = df["date_time"].dt.dayofweek
df["month"] = df["date_time"].dt.month
df["year"] = df["date_time"].dt.year
df["day_of_year"] = df["date_time"].dt.dayofyear

df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

df["is_rush_hour"] = (
    df["hour"].between(7, 9) |
    df["hour"].between(16, 18)
).astype(int)

df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

df = df.drop(columns=["date_time", "weather_description"])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nFEATURE ENGINEERING RESULTS")
print("Dataset shape:", df.shape)
print("\nFeature columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nMissing values:", df.isnull().sum().sum())
print("\nSaved to:", OUTPUT_PATH)
print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY")
