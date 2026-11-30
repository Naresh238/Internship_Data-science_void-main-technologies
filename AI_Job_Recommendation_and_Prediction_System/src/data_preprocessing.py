
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

RAW_PATH = Path("data/raw/job_dataset.csv")
PROCESSED_PATH = Path("data/processed/cleaned_jobs.csv")

print("=" * 65)
print("AI-BASED JOB RECOMMENDATION SYSTEM - DATA PREPROCESSING")
print("=" * 65)

# --------------------------------------------------
# 1. CHECK DATASET
# --------------------------------------------------

if not RAW_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {RAW_PATH}"
    )

# Load original dataset
df = pd.read_csv(RAW_PATH)

print("\n1. ORIGINAL DATASET")
print("-" * 65)
print("Original dataset shape:", df.shape)
print("Original columns:", df.columns.tolist())

# --------------------------------------------------
# 2. SELECT REQUIRED COLUMNS
# --------------------------------------------------

columns = [
    "job_link",
    "job_title",
    "company",
    "job_location",
    "search_country",
    "search_position",
    "job_level",
    "job_type"
]

missing_columns = [
    col for col in columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns missing from dataset: {missing_columns}"
    )

df = df[columns].copy()

print("\n2. SELECTED COLUMNS")
print("-" * 65)
print("Selected columns:", df.columns.tolist())

# --------------------------------------------------
# 3. REMOVE DUPLICATE RECORDS
# --------------------------------------------------

before_duplicates = len(df)

df = df.drop_duplicates().copy()

duplicates_removed = before_duplicates - len(df)

print("\n3. DUPLICATE REMOVAL")
print("-" * 65)
print("Duplicate records removed:", duplicates_removed)

# --------------------------------------------------
# 4. REMOVE INVALID JOB TITLES
# --------------------------------------------------

before_invalid = len(df)

df["job_title"] = df["job_title"].fillna("").astype(str).str.strip()

df = df[df["job_title"] != ""].copy()

invalid_removed = before_invalid - len(df)

print("\n4. INVALID RECORD REMOVAL")
print("-" * 65)
print("Rows without valid job titles removed:", invalid_removed)

# --------------------------------------------------
# 5. HANDLE MISSING VALUES
# --------------------------------------------------

text_columns = [
    "job_link",
    "job_title",
    "company",
    "job_location",
    "search_country",
    "search_position",
    "job_level",
    "job_type"
]

for col in text_columns:
    df[col] = (
        df[col]
        .fillna("Not Specified")
        .astype(str)
        .str.strip()
    )

# Replace empty text values
for col in text_columns:
    df[col] = df[col].replace("", "Not Specified")

# Job title must not be missing
df = df[df["job_title"] != "Not Specified"].copy()

print("\n5. MISSING VALUE HANDLING")
print("-" * 65)
print("Missing values after cleaning:")
print(df.isnull().sum())

# --------------------------------------------------
# 6. CREATE JOB FEATURES
# --------------------------------------------------

df["job_features"] = (
    df["job_title"] + " " +
    df["search_position"] + " " +
    df["job_level"] + " " +
    df["job_type"] + " " +
    df["job_location"] + " " +
    df["search_country"]
)

print("\n6. FEATURE ENGINEERING")
print("-" * 65)
print("Created combined text feature: job_features")

# --------------------------------------------------
# 7. VALIDATE CLEANED DATA
# --------------------------------------------------

if df.empty:
    raise ValueError("No valid job records remain after preprocessing.")

if df["job_title"].isnull().any():
    raise ValueError("Validation failed: missing job titles found.")

if df["job_features"].isnull().any():
    raise ValueError("Validation failed: missing job features found.")

if len(df) != len(df.drop_duplicates()):
    raise ValueError("Validation failed: duplicate rows remain.")

print("\n7. DATA VALIDATION")
print("-" * 65)
print("Valid job records:", len(df))
print("Duplicate records remaining:", df.duplicated().sum())
print("Missing values remaining:", df.isnull().sum().sum())
print("Job links retained:", "job_link" in df.columns)

# --------------------------------------------------
# 8. CLASS DISTRIBUTION ANALYSIS
# --------------------------------------------------

print("\n8. JOB LEVEL DISTRIBUTION")
print("-" * 65)
print(df["job_level"].value_counts())

print("\nJOB TYPE DISTRIBUTION")
print("-" * 65)
print(df["job_type"].value_counts())

print("\nJOB TYPE PERCENTAGE")
print("-" * 65)
print(
    (df["job_type"].value_counts(normalize=True) * 100)
    .round(2)
    .astype(str) + "%"
)

# --------------------------------------------------
# 9. SAVE CLEANED DATASET
# --------------------------------------------------

PROCESSED_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(PROCESSED_PATH, index=False)

# --------------------------------------------------
# 10. FINAL SUMMARY
# --------------------------------------------------

print("\n9. FINAL PREPROCESSING SUMMARY")
print("=" * 65)

print("Original records:", before_duplicates)
print("Duplicates removed:", duplicates_removed)
print("Invalid job titles removed:", invalid_removed)
print("Final cleaned records:", len(df))
print("Final columns:", df.columns.tolist())
print("Output file:", PROCESSED_PATH)

print("\nFirst five cleaned records:")
print(df.head().to_string(index=False))

print("\nPREPROCESSING COMPLETED SUCCESSFULLY")
print("=" * 65)
