from src.predict_job import recommend_jobs


def test_normal_job_recommendation():
    results = recommend_jobs("Python SQL Data Analyst", top_k=5)

    assert len(results) == 5
    assert "job_title" in results.columns
    assert "company" in results.columns
    assert "job_link" in results.columns
    assert "similarity_score" in results.columns


def test_similarity_scores_are_valid():
    results = recommend_jobs("Machine Learning Engineer", top_k=5)

    assert results["similarity_score"].notna().all()
    assert results["similarity_score"].between(0, 1).all()


def test_top_one_recommendation():
    results = recommend_jobs("Python Developer", top_k=1)

    assert len(results) == 1
