import joblib
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity

MODEL_DIR = Path("models")

# Load saved model files
vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
job_matrix = joblib.load(MODEL_DIR / "job_matrix.pkl")
jobs = joblib.load(MODEL_DIR / "jobs_data.pkl")

RESULT_COLUMNS = [
    "job_title",
    "company",
    "job_location",
    "job_level",
    "job_type",
    "job_link",
    "similarity_score"
]


def recommend_jobs(user_query, top_k=5):

    if not isinstance(user_query, str):
        raise TypeError("Job search query must be text.")

    if not user_query.strip():
        raise ValueError("Job search query cannot be empty.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise TypeError("top_k must be an integer.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    # Convert user query into TF-IDF features
    query_vector = vectorizer.transform([user_query])

    # Return no recommendations if query has no known vocabulary
    if query_vector.nnz == 0:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Calculate similarity scores
    similarity_scores = cosine_similarity(
        query_vector,
        job_matrix
    ).flatten()

    # Do not return unrelated jobs with zero similarity
    if len(similarity_scores) == 0 or similarity_scores.max() <= 0:
        return pd.DataFrame(columns=RESULT_COLUMNS)

    # Get top matching jobs
    top_indices = similarity_scores.argsort()[::-1][:top_k]

    results = jobs.iloc[top_indices][
        [
            "job_title",
            "company",
            "job_location",
            "job_level",
            "job_type",
            "job_link"
        ]
    ].copy()

    results["similarity_score"] = similarity_scores[top_indices]

    return results.reset_index(drop=True)


if __name__ == "__main__":

    print("=" * 60)
    print("AI JOB RECOMMENDATION SYSTEM")
    print("=" * 60)

    query = "Python SQL Data Analyst Machine Learning"

    recommendations = recommend_jobs(query, top_k=5)

    print("\nSearch query:", query)
    print("\nRecommended jobs:\n")

    if recommendations.empty:
        print("No matching jobs found.")
    else:
        print(recommendations.to_string(index=False))