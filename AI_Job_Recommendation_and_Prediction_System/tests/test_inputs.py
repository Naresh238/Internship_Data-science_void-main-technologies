import pytest
from src.predict_job import recommend_jobs


def test_empty_query():
    with pytest.raises(ValueError):
        recommend_jobs("")


def test_whitespace_query():
    with pytest.raises(ValueError):
        recommend_jobs("   ")


def test_non_string_query():
    with pytest.raises(TypeError):
        recommend_jobs(123)


def test_zero_top_k():
    with pytest.raises(ValueError):
        recommend_jobs("Python Developer", top_k=0)


def test_negative_top_k():
    with pytest.raises(ValueError):
        recommend_jobs("Python Developer", top_k=-5)


def test_invalid_top_k_type():
    with pytest.raises(TypeError):
        recommend_jobs("Python Developer", top_k="five")


def test_boolean_top_k():
    with pytest.raises(TypeError):
        recommend_jobs("Python Developer", top_k=True)


def test_special_character_query():
    results = recommend_jobs("@#$ Python SQL !!!", top_k=5)

    assert len(results) <= 5
def test_unseen_vocabulary_returns_no_recommendations():
    results = recommend_jobs(
        "CompletelyUnrelatedSkillXYZ",
        top_k=5
    )

    assert results.empty
    assert "job_title" in results.columns
    assert "similarity_score" in results.columns
