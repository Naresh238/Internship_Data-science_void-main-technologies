from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/raw/extracted/Metro_Interstate_Traffic_Volume.csv.gz")

print("=" * 60)
print("TRAFFIC CONGESTION PREDICTION - DATASET VERIFICATION")
print("=" * 60)

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, compression="gzip")

print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. FIRST FIVE RECORDS")
print(df.head())

print("\n4. DATA TYPES")
print(df.dtypes)

print("\n5. MISSING VALUES")
print(df.isnull().sum())

print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

print("\n7. TRAFFIC VOLUME STATISTICS")
print(df["traffic_volume"].describe())

print("\n8. DATASET INFORMATION")
df.info()

print("\nDATASET VERIFICATION COMPLETED")
