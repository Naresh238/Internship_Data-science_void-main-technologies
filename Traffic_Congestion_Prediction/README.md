\# Traffic Congestion Prediction Using Machine Learning



\## Project Overview

This project predicts traffic volume using historical traffic and weather data.



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Scikit-learn

\- Random Forest Regressor

\- SHAP

\- Flask

\- Matplotlib

\- Pytest

\- HTML, CSS and JavaScript



\## Dataset

Metro Interstate Traffic Volume Dataset.



Target variable: traffic\_volume



\## Machine Learning Workflow

1\. Data inspection

2\. Data preprocessing

3\. Exploratory data analysis

4\. Feature engineering

5\. Model comparison

6\. TimeSeriesSplit cross-validation

7\. Hyperparameter optimization

8\. Model evaluation

9\. SHAP explainability

10\. Flask deployment

11\. Automated testing



\## Models Compared

\- Linear Regression

\- Decision Tree

\- Random Forest

\- Gradient Boosting

\- Extra Trees



\## Final Model Results



| Metric | Value |

|---|---:|

| MAE | 270.999 |

| RMSE | 472.633 |

| R2 | 0.9423 |

| Test records | 9638 |



Final model: Optimized Random Forest Regressor.



\## Hyperparameter Optimization

RandomizedSearchCV with 6 iterations and 3-fold TimeSeriesSplit.



\## Run Application



```bash

python app.py

