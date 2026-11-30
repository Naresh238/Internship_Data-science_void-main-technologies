from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.ensemble import ExtraTreesRegressor

DATA_PATH = Path("data/processed/traffic_features.csv")
MODEL_PATH = Path("models")
RESULT_PATH = Path("reports/results")

MODEL_PATH.mkdir(parents=True, exist_ok=True)
RESULT_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("TRAFFIC CONGESTION PREDICTION - MODEL DEVELOPMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df = df.sort_values(
    ["year", "month", "day", "hour"]
).reset_index(drop=True)

TARGET = "traffic_volume"

X = df.drop(columns=[TARGET])
y = df[TARGET]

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

print("\nDATA SPLIT")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training period:", df["year"].iloc[0], "to", df["year"].iloc[split_index - 1])
print("Testing period:", df["year"].iloc[split_index], "to", df["year"].iloc[-1])

models = {
    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=20,
        min_samples_split=10,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=25,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=100,
        max_depth=25,
        min_samples_split=5,
        random_state=42,
        n_jobs=1
    )
}

time_cv = TimeSeriesSplit(n_splits=5)

results = []
best_rmse = float("inf")
best_model_name = None
best_pipeline = None

for name, model in models.items():

    print("\n" + "=" * 60)
    print("TRAINING:", name)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    cv_scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=time_cv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    cv_rmse = -cv_scores.mean()

    print("Cross-validation RMSE:", round(cv_rmse, 3))
    print("Test MAE:", round(mae, 3))
    print("Test RMSE:", round(rmse, 3))
    print("Test R2:", round(r2, 4))

    results.append({
        "Model": name,
        "CV_RMSE": cv_rmse,
        "Test_MAE": mae,
        "Test_RMSE": rmse,
        "Test_R2": r2
    })

    if rmse < best_rmse:
        best_rmse = rmse
        best_model_name = name
        best_pipeline = pipeline

results_df = pd.DataFrame(results).sort_values(
    "Test_RMSE"
).reset_index(drop=True)

results_df.to_csv(
    RESULT_PATH / "model_comparison.csv",
    index=False
)

joblib.dump(
    best_pipeline,
    MODEL_PATH / "best_traffic_model.joblib"
)

summary = {
    "best_model": best_model_name,
    "best_test_rmse": float(best_rmse),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "cross_validation": "5-fold TimeSeriesSplit"
}

with open(
    RESULT_PATH / "best_model_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)
print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_model_name)
print("BEST TEST RMSE:", round(best_rmse, 3))

print("\nSaved model:", MODEL_PATH / "best_traffic_model.joblib")
print("Saved comparison:", RESULT_PATH / "model_comparison.csv")
print("\nMODEL DEVELOPMENT COMPLETED SUCCESSFULLY")
