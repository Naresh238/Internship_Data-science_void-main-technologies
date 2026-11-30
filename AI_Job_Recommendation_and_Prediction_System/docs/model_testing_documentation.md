# Model Testing and Evaluation Documentation

## 1. Project Overview

Project: AI-Based Job Recommendation and Prediction System

The system uses TF-IDF vectorization and cosine similarity to recommend
jobs based on the skills and job description entered by a user.

Dataset size: 12,217 job records.
TF-IDF vocabulary size: 5,000 features.

## 2. Data Quality Evaluation

The cleaned dataset was evaluated for missing values and duplicate records.

Results:
- Total records: 12,217
- Missing values: 0
- Duplicate records: 0
- Job links retained: Yes
- Combined job text feature: Available

## 3. Recommendation Quality Evaluation

A small manually defined keyword-based relevance set was used.

Results:
- Average Precision@5: 0.72
- Average Hit Rate@5: 1.00

These are proxy evaluation results based on job-title keyword matching.
They are not real user relevance judgments or hiring outcome measurements.

A larger evaluation using human-reviewed relevance labels is required
before making claims about real-world recommendation quality.

## 4. Similarity Score Analysis

The system calculates cosine similarity between the user query vector
and job-description vectors.

Observed examples:
- Python Developer maximum similarity: 0.5275
- Machine Learning Engineer maximum similarity: 0.5688
- SQL Data Analyst maximum similarity: 0.6153
- Data Scientist maximum similarity: 0.5173
- Unseen vocabulary query maximum similarity: 0.0000

A zero similarity score indicates that the query has no meaningful
overlap with the available TF-IDF vocabulary.

## 5. Functional and Robustness Testing

The following scenarios were tested:

| Test | Expected behavior | Observed result |
| Normal query | Return relevant job recommendations | Passed |
| Single-word query | Process query | Passed |
| Long query | Process query without crashing | Passed |
| Special characters | Handle query safely | Passed |
| Large top_k | Return no more than available records | Passed |
| Unseen vocabulary | Identify no vocabulary match | Passed |

Automated testing was also performed using pytest.

Result: 15 automated tests passed using pytest.

## 6. Error Analysis

Potential recommendation errors include:

1. Jobs may rank highly because of shared words even when the role
   is not an exact match.
2. Important skills may be missing from job titles and available text.
3. Job descriptions may contain irrelevant or misleading keywords.
4. Similarity scores do not represent the probability of getting hired.
5. Old or unavailable job postings may still appear in recommendations.

## 7. Bias and Dataset Imbalance

The dataset contains unequal category representation.

Job type distribution:
- Onsite: 12,188 records (99.76%)
- Remote: 18 records (0.15%)
- Hybrid: 11 records (0.09%)

Geographical distribution:
- United States: 84.24%
- United Kingdom: 8.14%
- Canada: 5.16%
- Australia: 2.46%

This imbalance can reduce recommendation coverage for less represented
job types and geographical regions.

The system may therefore favor onsite jobs and US-based listings.

## 8. Bias and Variance Considerations

Traditional bias-variance analysis is mainly used for supervised
predictive models.

This project is a content-based retrieval system without labeled
hiring outcomes. Therefore, supervised bias-variance scores cannot
be calculated from the available dataset.

Potential system-level bias includes:
- Unequal geographic representation.
- Unequal job-type representation.
- Missing or incomplete skill descriptions.
- Vocabulary limitations in TF-IDF.

## 9. Overfitting Considerations

The current system does not train a supervised model using labeled
training and testing outcomes.

Therefore, conventional supervised overfitting metrics are not
directly applicable.

However, recommendations can still be overly dependent on the
available vocabulary and dataset content.

Future evaluation should use independently reviewed queries and
relevance labels to assess generalization.

## 10. Generalization and Reliability

The system can process different job-related text queries.

However, recommendation quality depends on:
- Available job records.
- TF-IDF vocabulary coverage.
- Quality of job titles and text fields.
- Geographic and category representation.

The current evaluation is limited to the available dataset and
small manually defined proxy evaluation set.

## 11. Conclusion

The system passed 15 automated tests and nine documented robustness scenarios.
The evaluation generated recommendation quality, similarity,
dataset distribution and testing reports.

Further validation with human relevance judgments, updated job
listings and a more geographically balanced dataset is recommended.


## 12. Additional Boundary Testing

Three additional boundary and unusual-input tests were performed.

| Test | Expected behavior | Observed result |
|---|---|---|
| Extremely long query (1,000 repeated words) | Process without crashing and return at most five results | Passed |
| top_k larger than dataset (20,000) | Return no more than the available job records | Passed |
| Punctuation-only query | Return an empty result without crashing | Passed |

All three additional tests passed.

Final automated test result: 15 passed, 0 failed.

