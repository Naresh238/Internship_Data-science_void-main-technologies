from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

DATA_PATH = Path("data/processed/traffic_features.csv")
MODEL_PATH = Path("models/optimized_traffic_model.joblib")
RESULT_PATH = Path("reports/results")
FIGURE_PATH = Path("reports/figures")

RESULT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("TRAFFIC MODEL EVALUATION AND ERROR ANALYSIS")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
df = df.sort_values(
    ["year", "month", "day", "hour"]
).reset_index(drop=True)

X = df.drop(columns=["traffic_volume"])
y = df["traffic_volume"]

split_index = int(len(df) * 0.80)

X_test = X.iloc[split_index:]
y_test = y.iloc[split_index:]

model = joblib.load(MODEL_PATH)
predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

residuals = y_test.to_numpy() - predictions

print("\nFINAL TEST METRICS")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 4))
print("Mean residual:", round(float(np.mean(residuals)), 3))
print("Maximum absolute error:", round(float(np.max(np.abs(residuals))), 3))

evaluation = {
    "model": "Optimized Random Forest Regressor",
    "test_records": int(len(y_test)),
    "MAE": float(mae),
    "RMSE": float(rmse),
    "R2": float(r2),
    "mean_residual": float(np.mean(residuals)),
    "maximum_absolute_error": float(np.max(np.abs(residuals)))
}

with open(
    RESULT_PATH / "evaluation_metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(evaluation, file, indent=4)

predictions_df = pd.DataFrame({
    "Actual_Traffic": y_test.to_numpy(),
    "Predicted_Traffic": predictions,
    "Residual": residuals,
    "Absolute_Error": np.abs(residuals)
})

predictions_df.to_csv(
    RESULT_PATH / "test_predictions.csv",
    index=False
)

plt.figure(figsize=(10, 6))
plt.scatter(
    y_test,
    predictions,
    alpha=0.3
)
plt.plot(
    [0, 7500],
    [0, 7500],
    linestyle="--"
)
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")
plt.title("Actual vs Predicted Traffic Volume")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "actual_vs_predicted.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.hist(residuals, bins=50)
plt.xlabel("Prediction Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.title("Residual Error Distribution")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "residual_distribution.png", dpi=300)
plt.close()

plt.figure(figsize=(10, 6))
plt.scatter(
    predictions,
    residuals,
    alpha=0.3
)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Traffic Volume")
plt.ylabel("Residual Error")
plt.title("Residuals vs Predicted Traffic Volume")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "residuals_vs_predicted.png", dpi=300)
plt.close()

comparison_path = RESULT_PATH / "model_comparison.csv"
comparison = pd.read_csv(comparison_path)

optimized_row = pd.DataFrame([{
    "Model": "Optimized Random Forest",
    "CV_RMSE": np.nan,
    "Test_MAE": mae,
    "Test_RMSE": rmse,
    "Test_R2": r2
}])

comparison = pd.concat(
    [comparison, optimized_row],
    ignore_index=True
)

comparison.to_csv(
    RESULT_PATH / "final_model_comparison.csv",
    index=False
)

plt.figure(figsize=(10, 6))
plt.bar(
    comparison["Model"],
    comparison["Test_RMSE"]
)
plt.ylabel("Test RMSE")
plt.title("Model Performance Comparison")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(FIGURE_PATH / "model_performance_comparison.png", dpi=300)
plt.close()

print("\nSAVED EVALUATION FILES")
print("Evaluation metrics:", RESULT_PATH / "evaluation_metrics.json")
print("Test predictions:", RESULT_PATH / "test_predictions.csv")
print("Final comparison:", RESULT_PATH / "final_model_comparison.csv")

print("\nSAVED EVALUATION CHARTS")
for file in sorted(FIGURE_PATH.glob("*.png")):
    print(file)

print("\nMODEL EVALUATION COMPLETED SUCCESSFULLY")
