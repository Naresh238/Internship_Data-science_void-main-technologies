from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = Path("data/processed/traffic_features.csv")
MODEL_PATH = Path("models")
RESULT_PATH = Path("reports/results")

df = pd.read_csv(DATA_PATH)
df = df.sort_values(
    ["year", "month", "day", "hour"]
).reset_index(drop=True)

X = df.drop(columns=["traffic_volume"])
y = df["traffic_volume"]

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

numerical_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numerical_features
        )
    ]
)

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]
y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            RandomForestRegressor(
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

parameter_grid = {
    "model__n_estimators": [80, 120],
    "model__max_depth": [20, 25, None],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2],
    "model__max_features": [0.8, 1.0]
}

search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=parameter_grid,
    n_iter=6,
    cv=TimeSeriesSplit(n_splits=3),
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=True
)

print("=" * 65)
print("RANDOM FOREST HYPERPARAMETER OPTIMIZATION")
print("=" * 65)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))
print("Search iterations:", 6)
print("Cross-validation folds:", 3)

search.fit(X_train, y_train)

best_model = search.best_estimator_
predictions = best_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nBEST PARAMETERS")
print(search.best_params_)

print("\nBEST CROSS-VALIDATION RMSE")
print(round(-search.best_score_, 3))

print("\nOPTIMIZED TEST RESULTS")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 4))

joblib.dump(
    best_model,
    MODEL_PATH / "optimized_traffic_model.joblib"
)

summary = {
    "model": "Random Forest Regressor",
    "best_parameters": search.best_params_,
    "best_cv_rmse": float(-search.best_score_),
    "test_mae": float(mae),
    "test_rmse": float(rmse),
    "test_r2": float(r2),
    "search_iterations": 6,
    "cross_validation": "3-fold TimeSeriesSplit"
}

with open(
    RESULT_PATH / "hyperparameter_tuning.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

cv_results = pd.DataFrame(search.cv_results_)
cv_results.to_csv(
    RESULT_PATH / "hyperparameter_search_results.csv",
    index=False
)

print("\nOptimized model saved successfully.")
print("Results saved in:", RESULT_PATH)
print("\nHYPERPARAMETER TUNING COMPLETED")
