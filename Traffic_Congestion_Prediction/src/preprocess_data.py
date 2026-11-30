from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/extracted/Metro_Interstate_Traffic_Volume.csv.gz")
OUTPUT_PATH = Path("data/processed/traffic_cleaned.csv")

print("=" * 60)
print("TRAFFIC DATA PREPROCESSING")
print("=" * 60)

df = pd.read_csv(RAW_PATH, compression="gzip")

print("\nOriginal dataset shape:", df.shape)

original_rows = len(df)

df = df.drop_duplicates()

removed_duplicates = original_rows - len(df)

print("Duplicate records removed:", removed_duplicates)

df["holiday"] = df["holiday"].fillna("No Holiday")

df["date_time"] = pd.to_datetime(
    df["date_time"],
    errors="coerce"
)

invalid_dates = df["date_time"].isna().sum()

print("Invalid date values:", invalid_dates)

df = df.dropna(subset=["date_time"])

df = df.sort_values("date_time").reset_index(drop=True)

df["holiday"] = df["holiday"].astype(str)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(OUTPUT_PATH, index=False)

print("\nPREPROCESSING RESULTS")
print("Final dataset shape:", df.shape)
print("Remaining missing values:", df.isnull().sum().sum())
print("Remaining duplicates:", df.duplicated().sum())
print("Date range:", df["date_time"].min(), "to", df["date_time"].max())

print("\nSaved cleaned dataset to:", OUTPUT_PATH)

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
