# Traffic Congestion Prediction Using Machine Learning

## Overview
A machine learning project that predicts traffic volume using historical traffic and weather data.

## Technologies
- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- SHAP
- Flask
- Pytest
- HTML, CSS and JavaScript

## Dataset
Metro Interstate Traffic Volume Dataset.

Target variable: traffic_volume

## Machine Learning Workflow
1. Data inspection
2. Data preprocessing
3. Exploratory data analysis
4. Feature engineering
5. Model comparison
6. TimeSeriesSplit cross-validation
7. Hyperparameter optimization
8. Model evaluation
9. SHAP explainability
10. Flask deployment
11. Automated testing

## Models Compared
- Linear Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- Extra Trees

## Final Model Results

| Metric | Value |
|---|---:|
| MAE | 270.999 |
| RMSE | 472.633 |
| R2 | 0.9423 |
| Test records | 9638 |

Model: Optimized Random Forest Regressor.

## Hyperparameter Optimization
RandomizedSearchCV with 6 iterations and 3-fold TimeSeriesSplit.

## Run Application

`ash
python app.py
python -m pytest tests -v

### Step 2: Create monitoring documentation

`powershell
@"
# Model Monitoring and Maintenance

## Purpose
Monitor the traffic prediction model after deployment.

## 1. Prediction Monitoring
Record prediction timestamp, input features, predicted traffic volume, model version, API status and processing time.

## 2. Data Quality
Check:
- Missing values
- Invalid dates
- Unexpected data types
- Unknown weather categories
- Unusual numerical values

## 3. Data Drift
Compare new input distributions against training data.

Monitor:
- Traffic patterns
- Weather distributions
- Rush-hour patterns
- Weekday and weekend patterns

## 4. Model Performance
When actual traffic values become available, calculate:
- Mean Absolute Error
- Root Mean Squared Error
- R-squared

Historical test baseline:
- MAE: 270.999
- RMSE: 472.633
- R2: 0.9423

These are test-set results, not guaranteed production performance.

## 5. Model Maintenance
1. Collect new observations.
2. Validate incoming data.
3. Check for data drift.
4. Compare predictions with actual traffic.
5. Investigate performance degradation.
6. Retrain when justified by sufficient new data.
7. Validate the replacement model.
8. Keep a backup of the previous model.

## 6. Current Implementation
- Flask prediction endpoint
- Health-check endpoint
- Application logging configuration
- Evaluation reports
- Prediction error analysis
- SHAP explainability
- Five automated application tests

## 7. Planned Improvements
- Persistent prediction history
- Automated drift alerts
- Monitoring dashboard
- Scheduled evaluation
- Automated retraining workflow

## Conclusion
The project includes basic application health checks and offline model evaluation. Continuous production monitoring remains a planned enhancement.
