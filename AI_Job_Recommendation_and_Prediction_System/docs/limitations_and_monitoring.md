# Model Limitations, Monitoring and Retraining Plan

## 1. Current Model

The project uses:
- TF-IDF Vectorizer
- Cosine Similarity
- Content-based job recommendation

The system matches user-entered skills and job-related keywords
with available job records.

It does not predict hiring success or the probability of selection.

## 2. Current Limitations

### Dataset limitations
- Dataset contains 12,217 job records.
- Listings are primarily from the United States.
- Most records are onsite jobs.
- Remote and hybrid listings are underrepresented.
- Listings are from an older collection period and may be outdated.
- Job descriptions and skill information may be incomplete.

### Model limitations
- TF-IDF depends on vocabulary overlap.
- Synonyms may not be recognized automatically.
- Context and meaning are not fully understood.
- Similarity scores are not hiring probabilities.
- Unseen vocabulary can produce zero similarity.
- The system does not learn from user feedback automatically.

## 3. Bias Monitoring

Monitor the distribution of:
- Job types.
- Job levels.
- Countries.
- Job categories.

Compare distributions when new job data is collected.

Investigate significant changes and check whether less represented
categories are receiving suitable recommendations.

## 4. Data Drift Monitoring

Data drift occurs when the distribution of incoming data changes
over time compared with the original dataset.

Monitor:
- New job titles and skills.
- Changes in job-type distribution.
- Changes in country distribution.
- Missing job information.
- Duplicate listings.
- Vocabulary coverage of user queries.

A high proportion of queries with zero vocabulary matches may
indicate that the vocabulary needs updating.

## 5. Model Drift and Recommendation Quality

Recommendation quality may decrease when:
- New technologies and skills appear.
- Job descriptions change.
- New industries become common.
- Old job postings remain in the dataset.
- User search interests change.

Periodically evaluate recommendations using human-reviewed
relevance judgments and user feedback.

## 6. Monitoring Plan

| Monitoring area | What to check | Suggested frequency |
| Data quality | Missing values and duplicates | Every dataset update |
| Job freshness | Old and expired listings | Every dataset update |
| Category distribution | Job types and countries | Monthly |
| Vocabulary coverage | Unmatched search queries | Monthly |
| Recommendation quality | Human-reviewed relevance | Quarterly |
| User feedback | Useful and irrelevant results | Continuously, when available |

These are proposed monitoring intervals for the project.

## 7. Retraining and Updating Strategy

The system uses TF-IDF rather than a supervised learning model.

When new job records are collected:

1. Validate the new dataset.
2. Remove duplicates and invalid records.
3. Clean job titles and text fields.
4. Combine relevant job information into text features.
5. Refit the TF-IDF vectorizer on the updated dataset.
6. Rebuild the job TF-IDF matrix.
7. Save the updated model files.
8. Run automated tests.
9. Evaluate recommendation quality.
10. Deploy the updated model after validation.

The vectorizer and job matrix must be updated together.

## 8. Future Improvements

- Add more recent job listings.
- Improve Indian job-market coverage.
- Increase remote and hybrid job representation.
- Add skill extraction and synonym matching.
- Collect human-reviewed relevance labels.
- Introduce user feedback.
- Remove expired job postings.
- Explore semantic search using sentence embeddings.

## 9. Conclusion

Monitoring and retraining are important for maintaining useful
job recommendations.

The current system provides a basic monitoring and update plan.
Continuous production monitoring and automatic retraining have
not yet been implemented.
