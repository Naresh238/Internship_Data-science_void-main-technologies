
import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "data" / "processed"
RESULT_DIR = BASE_DIR / "reports" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# LOAD MODEL AND DATA
# --------------------------------------------------

print("=" * 65)
print("JOB RECOMMENDATION SYSTEM - MODEL EVALUATION")
print("=" * 65)

vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
job_matrix = joblib.load(MODEL_DIR / "job_matrix.pkl")
jobs = joblib.load(MODEL_DIR / "jobs_data.pkl")

dataset = pd.read_csv(DATA_DIR / "cleaned_jobs.csv")

print("\nModel and dataset loaded successfully.")
print("Total job records:", len(jobs))
print("TF-IDF matrix shape:", job_matrix.shape)


# --------------------------------------------------
# 1. DATA QUALITY EVALUATION
# --------------------------------------------------

print("\n1. DATA QUALITY EVALUATION")

missing_values = int(dataset.isnull().sum().sum())
duplicate_records = int(dataset.duplicated().sum())

data_quality = {
    "Total Records": len(dataset),
    "Total Columns": len(dataset.columns),
    "Missing Values": missing_values,
    "Duplicate Records": duplicate_records,
    "Job Links Available": "job_link" in dataset.columns,
    "Job Features Available": "job_features" in dataset.columns
}

for key, value in data_quality.items():
    print(f"{key}: {value}")


# --------------------------------------------------
# 2. DATASET DISTRIBUTION ANALYSIS
# --------------------------------------------------

print("\n2. DATASET DISTRIBUTION ANALYSIS")

distribution_results = []

for column in ["job_level", "job_type", "search_country"]:
    if column in dataset.columns:
        counts = dataset[column].fillna("Unknown").value_counts()

        for category, count in counts.items():
            percentage = (count / len(dataset)) * 100

            distribution_results.append({
                "Feature": column,
                "Category": category,
                "Count": int(count),
                "Percentage": round(percentage, 2)
            })

distribution_df = pd.DataFrame(distribution_results)

distribution_df.to_csv(
    RESULT_DIR / "dataset_distribution.csv",
    index=False
)

print(distribution_df.head(15).to_string(index=False))


# --------------------------------------------------
# 3. RECOMMENDATION QUALITY PROXY EVALUATION
# --------------------------------------------------

print("\n3. RECOMMENDATION QUALITY PROXY EVALUATION")

# These are manually defined title-keyword relevance rules.
# They are proxy labels, not real user feedback or hiring outcomes.

evaluation_queries = [
    {
        "query": "Python SQL Data Analyst",
        "relevant_keywords": ["data analyst", "sql"]
    },
    {
        "query": "Machine Learning Engineer Python",
        "relevant_keywords": ["machine learning", "ml engineer"]
    },
    {
        "query": "Data Engineer SQL ETL",
        "relevant_keywords": ["data engineer", "etl"]
    },
    {
        "query": "Software Engineer Python",
        "relevant_keywords": ["software engineer"]
    },
    {
        "query": "Senior Data Scientist Machine Learning",
        "relevant_keywords": ["data scientist"]
    }
]

TOP_K = 5

proxy_results = []

for item in evaluation_queries:

    query = item["query"]
    keywords = item["relevant_keywords"]

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        job_matrix
    ).flatten()

    top_indices = scores.argsort()[::-1][:TOP_K]

    recommended_jobs = jobs.iloc[top_indices].copy()

    titles = recommended_jobs["job_title"].fillna("").str.lower()

    relevant_mask = titles.apply(
        lambda title: any(keyword in title for keyword in keywords)
    )

    relevant_count = int(relevant_mask.sum())

    precision_at_k = relevant_count / TOP_K

    hit_rate_at_k = 1 if relevant_count > 0 else 0

    proxy_results.append({
        "Query": query,
        "Top_K": TOP_K,
        "Relevant_Recommendations": relevant_count,
        "Precision_at_K": round(precision_at_k, 3),
        "Hit_Rate_at_K": hit_rate_at_k,
        "Average_Similarity": round(float(scores[top_indices].mean()), 4)
    })

    print("\nQuery:", query)
    print("Relevant recommendations:", relevant_count)
    print("Precision@K:", round(precision_at_k, 3))
    print("Hit Rate@K:", hit_rate_at_k)


proxy_df = pd.DataFrame(proxy_results)

proxy_df.to_csv(
    RESULT_DIR / "recommendation_quality_proxy.csv",
    index=False
)

mean_precision = proxy_df["Precision_at_K"].mean()
mean_hit_rate = proxy_df["Hit_Rate_at_K"].mean()

print("\nAverage Precision@K:", round(mean_precision, 3))
print("Average Hit Rate@K:", round(mean_hit_rate, 3))


# --------------------------------------------------
# 4. SIMILARITY SCORE ANALYSIS
# --------------------------------------------------

print("\n4. SIMILARITY SCORE ANALYSIS")

similarity_queries = [
    "Python developer",
    "Machine Learning Engineer",
    "SQL Data Analyst",
    "Data Scientist",
    "Cybersecurity Specialist",
    "CompletelyUnrelatedSkillXYZ"
]

similarity_results = []

for query in similarity_queries:

    query_vector = vectorizer.transform([query])

    scores = cosine_similarity(
        query_vector,
        job_matrix
    ).flatten()

    similarity_results.append({
        "Query": query,
        "Maximum Similarity": round(float(scores.max()), 4),
        "Average Similarity": round(float(scores.mean()), 4),
        "Minimum Similarity": round(float(scores.min()), 4),
        "Zero Similarity Count": int(np.sum(scores == 0)),
        "No Vocabulary Match": bool(query_vector.nnz == 0)
    })

similarity_df = pd.DataFrame(similarity_results)

similarity_df.to_csv(
    RESULT_DIR / "similarity_score_analysis.csv",
    index=False
)

print(similarity_df.to_string(index=False))


# --------------------------------------------------
# 5. ROBUSTNESS AND BOUNDARY TESTING
# --------------------------------------------------

print("\n5. ROBUSTNESS AND BOUNDARY TESTING")

test_cases = [
    ("Normal query", "Python SQL Developer", 5),
    ("Single-word query", "Python", 5),
    ("Long query", "Python SQL Machine Learning Data Science " * 20, 5),
    ("Special characters", "@#$ Python SQL !!!", 5),
    ("Large top_k", "Data Analyst", len(jobs) + 10),
    ("Unseen vocabulary", "CompletelyUnrelatedSkillXYZ", 5)
]

robustness_results = []

for test_name, query, top_k in test_cases:

    try:
        query_vector = vectorizer.transform([query])

        scores = cosine_similarity(
            query_vector,
            job_matrix
        ).flatten()

        if query_vector.nnz == 0 or scores.max() == 0:
            status = "No vocabulary match"
            result_count = 0
        else:
            indices = scores.argsort()[::-1][:top_k]
            result_count = len(indices)
            status = "Passed"

        robustness_results.append({
            "Test Case": test_name,
            "Status": status,
            "Results Returned": result_count
        })

    except Exception as error:

        robustness_results.append({
            "Test Case": test_name,
            "Status": "Failed: " + str(error),
            "Results Returned": 0
        })

robustness_df = pd.DataFrame(robustness_results)

robustness_df.to_csv(
    RESULT_DIR / "robustness_test_results.csv",
    index=False
)

print(robustness_df.to_string(index=False))


# --------------------------------------------------
# 6. SAVE FINAL EVALUATION REPORT
# --------------------------------------------------

report_path = RESULT_DIR / "model_evaluation.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("AI-BASED JOB RECOMMENDATION SYSTEM\n")
    file.write("MODEL EVALUATION REPORT\n")
    file.write("=" * 60 + "\n\n")

    file.write("1. DATA QUALITY\n")

    for key, value in data_quality.items():
        file.write(f"{key}: {value}\n")

    file.write("\n2. RECOMMENDATION QUALITY PROXY EVALUATION\n")
    file.write("Evaluation uses manually defined job-title keyword rules.\n")
    file.write("These are proxy labels, not real user relevance judgments.\n")
    file.write(f"Average Precision@{TOP_K}: {mean_precision:.3f}\n")
    file.write(f"Average Hit Rate@{TOP_K}: {mean_hit_rate:.3f}\n")

    file.write("\n3. ROBUSTNESS TESTING\n")
    file.write(robustness_df.to_string(index=False))

    file.write("\n\n4. DATASET IMBALANCE\n")
    file.write(
        "Job categories have unequal representation. "
        "This may reduce recommendation coverage for rare categories.\n"
    )

    file.write("\n5. MODEL LIMITATIONS\n")
    file.write(
        "The system uses TF-IDF and cosine similarity for content-based "
        "recommendation. It does not predict hiring success.\n"
    )
    file.write(
        "No ground-truth user relevance labels or hiring outcome labels "
        "are available in the dataset.\n"
    )
    file.write(
        "Supervised classification accuracy, precision, recall, F1-score "
        "and ROC-AUC are therefore not applicable.\n"
    )

    file.write("\n6. MONITORING AND RETRAINING\n")
    file.write(
        "Monitor job listing freshness, missing values, category "
        "distribution, vocabulary coverage and user feedback.\n"
    )
    file.write(
        "Refresh the dataset and rebuild the TF-IDF vectorizer and "
        "job matrix when listings become outdated or new job skills "
        "and categories appear.\n"
    )

print("\n" + "=" * 65)
print("MODEL EVALUATION COMPLETED")
print("=" * 65)

print("\nReports saved in:", RESULT_DIR)
print("1. model_evaluation.txt")
print("2. dataset_distribution.csv")
print("3. recommendation_quality_proxy.csv")
print("4. similarity_score_analysis.csv")
print("5. robustness_test_results.csv")
