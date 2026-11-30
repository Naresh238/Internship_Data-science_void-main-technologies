from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import logging
from pathlib import Path

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "optimized_traffic_model.joblib"

model = joblib.load(MODEL_PATH)

logging.basicConfig(level=logging.INFO)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = request.get_json(silent=True)

        if not data:
            return jsonify({
                "error": "Please provide valid JSON input."
            }), 400

        required_features = list(
            model.named_steps["preprocessor"].feature_names_in_
        )

        missing_features = [
            feature for feature in required_features
            if feature not in data
        ]

        if missing_features:
            return jsonify({
                "error": "Missing features",
                "missing_features": missing_features
            }), 400

        input_df = pd.DataFrame(
            [data],
            columns=required_features
        )

        prediction = model.predict(input_df)[0]

        return jsonify({
            "success": True,
            "predicted_traffic_volume": round(float(prediction), 2),
            "unit": "vehicles"
        })

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": str(error)
        }), 500


@app.route("/health")
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None
    })


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
