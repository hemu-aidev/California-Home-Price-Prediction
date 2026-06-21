"""
app.py
======
Flask backend for the House Price Prediction project.

This is the "online" half of the system: at startup it loads the
pretrained model artifact (model/house_price_model.pkl) ONE time with
joblib, then keeps it in memory and reuses it for every request. That's
the real-world pattern — train offline (train_model.py), deploy the
frozen artifact, and never retrain inside a request handler.

Endpoints:
    GET  /                   -> serves the frontend (templates/index.html)
    POST /api/predict        -> { features... } -> { prediction, range, ... }
    GET  /api/stats          -> dataset stats + feature importance for charts
    GET  /api/health         -> simple liveness check

Run:
    python app.py
    -> open http://127.0.0.1:5000
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

from feature_engineering import FeatureEngineer  # noqa: F401 (needed for joblib.load to resolve the pipeline's custom step)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "model" / "house_price_model.pkl"
METRICS_PATH = ROOT / "model" / "metrics.json"
IMPORTANCE_PATH = ROOT / "model" / "feature_importance.json"
DATA_PATH = ROOT / "data" / "housing.csv"

app = Flask(__name__)

# --------------------------------------------------------------------------
# Load the pretrained model + supporting artifacts ONCE at startup.
# --------------------------------------------------------------------------
print("Loading pretrained model...")
model_pipeline = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text())
feature_importance = json.loads(IMPORTANCE_PATH.read_text())

# Used to validate inputs and to compute "similar homes nearby" context.
raw_df = pd.read_csv(DATA_PATH)
print(f"Model loaded. Test R^2={metrics['test_r2']}, RMSE=${metrics['test_rmse']:,.0f}")

OCEAN_PROXIMITY_OPTIONS = sorted(raw_df["ocean_proximity"].unique().tolist())

REQUIRED_FIELDS = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "ocean_proximity",
]

# The model was trained on 1990-census dollars. We expose a simple
# inflation multiplier so predictions read as today's market value —
# a very real concern: models drift, and you must be explicit about
# what year/market your training data represents.
INFLATION_MULTIPLIER_1990_TO_TODAY = 3.9


def validate_input(payload: dict):
    missing = [f for f in REQUIRED_FIELDS if f not in payload]
    if missing:
        return f"Missing required field(s): {', '.join(missing)}"

    numeric_fields = [f for f in REQUIRED_FIELDS if f != "ocean_proximity"]
    for field in numeric_fields:
        try:
            float(payload[field])
        except (TypeError, ValueError):
            return f"Field '{field}' must be a number"

    if payload["ocean_proximity"] not in OCEAN_PROXIMITY_OPTIONS:
        return f"'ocean_proximity' must be one of {OCEAN_PROXIMITY_OPTIONS}"

    if not (-125.0 <= float(payload["longitude"]) <= -113.0):
        return "longitude looks out of range for California (-125 to -113)"
    if not (32.0 <= float(payload["latitude"]) <= 42.5):
        return "latitude looks out of range for California (32 to 42.5)"
    if float(payload["total_bedrooms"]) > float(payload["total_rooms"]):
        return "total_bedrooms cannot exceed total_rooms"
    if float(payload["households"]) <= 0:
        return "households must be greater than 0"

    return None


@app.route("/")
def index():
    return render_template(
        "index.html",
        ocean_options=OCEAN_PROXIMITY_OPTIONS,
        metrics=metrics,
    )


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_loaded": model_pipeline is not None})


@app.route("/api/stats")
def stats():
    """Dataset + model stats the frontend uses to draw charts and to give
    the user context (e.g. price distribution, feature importance)."""
    price_series = raw_df["median_house_value"]
    return jsonify({
        "metrics": metrics,
        "feature_importance": feature_importance,
        "price_distribution": {
            "min": float(price_series.min()),
            "max": float(price_series.max()),
            "mean": float(price_series.mean()),
            "median": float(price_series.median()),
        },
        "ocean_proximity_options": OCEAN_PROXIMITY_OPTIONS,
        "inflation_multiplier": INFLATION_MULTIPLIER_1990_TO_TODAY,
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Request body must be JSON"}), 400

    error = validate_input(payload)
    if error:
        return jsonify({"error": error}), 400

    row = {f: float(payload[f]) for f in REQUIRED_FIELDS if f != "ocean_proximity"}
    row["ocean_proximity"] = payload["ocean_proximity"]
    X = pd.DataFrame([row])

    # Point prediction from the RandomForest pipeline.
    point_prediction = float(model_pipeline.predict(X)[0])

    # RandomForest gives us a free uncertainty estimate: ask every tree in
    # the forest individually and look at how much they disagree. Wide
    # disagreement = the model is less confident about this particular
    # combination of inputs (e.g. it's unusual / under-represented in
    # training data). This is a genuinely useful real-world technique,
    # not a fake "loading bar" confidence number.
    rf_model = model_pipeline.named_steps["model"]
    transformed = model_pipeline.named_steps["preprocessor"].transform(
        model_pipeline.named_steps["feature_engineer"].transform(X)
    )
    tree_predictions = np.array([tree.predict(transformed)[0] for tree in rf_model.estimators_])
    std_dev = float(tree_predictions.std())

    today_value = point_prediction * INFLATION_MULTIPLIER_1990_TO_TODAY
    today_low = (point_prediction - std_dev) * INFLATION_MULTIPLIER_1990_TO_TODAY
    today_high = (point_prediction + std_dev) * INFLATION_MULTIPLIER_1990_TO_TODAY

    # Context: how does this compare to similar districts in the raw data?
    nearby = raw_df[
        (raw_df["longitude"].between(row["longitude"] - 0.5, row["longitude"] + 0.5)) &
        (raw_df["latitude"].between(row["latitude"] - 0.5, row["latitude"] + 0.5))
    ]
    nearby_avg = float(nearby["median_house_value"].mean()) if len(nearby) else None

    return jsonify({
        "prediction_1990_dollars": round(point_prediction, 2),
        "prediction_today_estimate": round(today_value, 2),
        "range_today_estimate": {
            "low": round(max(today_low, 0), 2),
            "high": round(today_high, 2),
        },
        "model_uncertainty_std_1990_dollars": round(std_dev, 2),
        "nearby_district_count": int(len(nearby)),
        "nearby_avg_1990_dollars": round(nearby_avg, 2) if nearby_avg else None,
        "inflation_multiplier_used": INFLATION_MULTIPLIER_1990_TO_TODAY,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)
