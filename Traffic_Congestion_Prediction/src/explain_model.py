from pathlib import Path
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA_PATH = Path("data/processed/traffic_features.csv")
MODEL_PATH = Path("models/optimized_traffic_model.joblib")
RESULT_PATH = Path("reports/results")
FIGURE_PATH = Path("reports/figures")

RESULT_PATH.mkdir(parents=True, exist_ok=True)
FIGURE_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("SHAP MODEL EXPLAINABILITY")
print("=" * 65)

df = pd.read_csv(DATA_PATH)
df = df.sort_values(
    ["year", "month", "day", "hour"]
).reset_index(drop=True)

X = df.drop(columns=["traffic_volume"])

split_index = int(len(df) * 0.80)
X_test = X.iloc[split_index:]

sample_size = min(200, len(X_test))
X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print("\nLoading optimized model...")
pipeline = joblib.load(MODEL_PATH)

print("Transforming sample...")
preprocessor = pipeline.named_steps["preprocessor"]
forest = pipeline.named_steps["model"]

X_transformed = preprocessor.transform(X_sample)

feature_names = preprocessor.get_feature_names_out()

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed = pd.DataFrame(
    X_transformed,
    columns=feature_names
)

print("Sample records:", len(X_transformed))
print("Transformed features:", len(feature_names))

print("\nCalculating SHAP values...")
explainer = shap.TreeExplainer(forest)

shap_values = explainer.shap_values(
    X_transformed,
    check_additivity=False
)

shap_values = np.asarray(shap_values)

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
}).sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    RESULT_PATH / "shap_feature_importance.csv",
    index=False
)

print("\nTOP 15 IMPORTANT FEATURES")
print(importance_df.head(15).to_string(index=False))

top_features = importance_df.head(15)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"][::-1],
    top_features["Mean_Absolute_SHAP"][::-1]
)
plt.xlabel("Mean Absolute SHAP Value")
plt.title("Top 15 Features - SHAP Importance")
plt.tight_layout()
plt.savefig(
    FIGURE_PATH / "shap_feature_importance.png",
    dpi=300
)
plt.close()

print("\nGenerating SHAP summary plot...")
shap.summary_plot(
    shap_values,
    X_transformed,
    max_display=15,
    show=False
)
plt.tight_layout()
plt.savefig(
    FIGURE_PATH / "shap_summary_plot.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("\nGenerating SHAP dependence plot...")
top_feature = importance_df.iloc[0]["Feature"]

shap.dependence_plot(
    top_feature,
    shap_values,
    X_transformed,
    show=False
)
plt.tight_layout()
plt.savefig(
    FIGURE_PATH / "shap_dependence_plot.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()

summary = {
    "model": "Optimized Random Forest Regressor",
    "shap_version": shap.__version__,
    "sample_size": int(sample_size),
    "transformed_feature_count": int(len(feature_names)),
    "top_10_features": [
        {
            "feature": str(row["Feature"]),
            "mean_absolute_shap": float(row["Mean_Absolute_SHAP"])
        }
        for _, row in importance_df.head(10).iterrows()
    ]
}

with open(
    RESULT_PATH / "shap_explainability_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(summary, file, indent=4)

print("\nSAVED SHAP RESULTS")
print(RESULT_PATH / "shap_feature_importance.csv")
print(RESULT_PATH / "shap_explainability_summary.json")

print("\nSAVED SHAP CHARTS")
print(FIGURE_PATH / "shap_feature_importance.png")
print(FIGURE_PATH / "shap_summary_plot.png")
print(FIGURE_PATH / "shap_dependence_plot.png")

print("\nSHAP EXPLAINABILITY COMPLETED SUCCESSFULLY")
