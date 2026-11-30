
import pandas as pd
import joblib
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_PATH = Path("data/processed/cleaned_jobs.csv")
MODEL_DIR = Path("models")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("JOB RECOMMENDATION MODEL TRAINING")
print("=" * 60)

# Load cleaned data
df = pd.read_csv(DATA_PATH)

# Prepare job text
job_text = df["job_features"].fillna("").astype(str)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

job_matrix = vectorizer.fit_transform(job_text)

# Save model components
joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.pkl")
joblib.dump(job_matrix, MODEL_DIR / "job_matrix.pkl")
joblib.dump(df, MODEL_DIR / "jobs_data.pkl")

print("\nTotal job records:", len(df))
print("TF-IDF matrix shape:", job_matrix.shape)
print("Vocabulary size:", len(vectorizer.vocabulary_))

print("\nModel files saved:")
print("models/tfidf_vectorizer.pkl")
print("models/job_matrix.pkl")
print("models/jobs_data.pkl")

print("\nJOB RECOMMENDATION MODEL TRAINED SUCCESSFULLY")
