"""
train_model.py
================
Trains the house-price prediction model on the California Housing Prices
dataset (1990 US Census, 20,640 districts — the same dataset used in
Aurelien Geron's "Hands-On Machine Learning" book).

This script is the "offline" half of the project: it does EDA-driven
feature engineering, builds a scikit-learn Pipeline (preprocessing +
model fused together), trains a RandomForestRegressor, evaluates it
honestly on a held-out test set, and serializes the whole pipeline to
disk with joblib. That serialized file is the "pretrained model" the
Flask API loads at request time — in production you almost never train
on every request, you train once (often on a schedule / in a notebook)
and ship the artifact.

Run:  python train_model.py
Outputs:
    model/house_price_model.pkl   <- the pretrained sklearn Pipeline
    model/metrics.json            <- honest test-set evaluation
    model/feature_importance.json <- what the model actually weighs
    model/linear_weights.json     <- a tiny linear model (for the
                                      browser-side "offline demo" mode
                                      in the frontend, see script.js)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import joblib

from feature_engineering import FeatureEngineer


ROOT = Path(__file__).parent
DATA_PATH = ROOT / "data" / "housing.csv"
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print(f"Loaded {len(df):,} rows, columns: {list(df.columns)}")

# total_bedrooms has ~207 missing values in the real data — this is a real
# data-quality issue you handle with an imputer inside the pipeline (never
# by hand on the whole dataset, that would leak test info into training).
print(f"Missing values:\n{df.isna().sum()[df.isna().sum() > 0]}")

# --------------------------------------------------------------------------
# 2. STRATIFIED TRAIN/TEST SPLIT
# --------------------------------------------------------------------------
# A plain random split can, by chance, under-represent high-income
# districts in the test set (income is the strongest price driver here).
# We stratify on an income bracket so train/test both reflect the real
# distribution of the data — a classic real-world sampling fix.
df["income_cat"] = pd.cut(
    df["median_income"],
    bins=[0, 1.5, 3.0, 4.5, 6.0, np.inf],
    labels=[1, 2, 3, 4, 5],
)

train_set, test_set = train_test_split(
    df, test_size=0.2, stratify=df["income_cat"], random_state=RANDOM_STATE
)
train_set = train_set.drop(columns=["income_cat"])
test_set = test_set.drop(columns=["income_cat"])

X_train = train_set.drop(columns=["median_house_value"])
y_train = train_set["median_house_value"].copy()
X_test = test_set.drop(columns=["median_house_value"])
y_test = test_set["median_house_value"].copy()

print(f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows")


# --------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------------------------------
# FeatureEngineer is imported from feature_engineering.py (see that file's
# docstring for why a custom transformer used inside a pickled pipeline
# must live in its own importable module).
NUMERIC_FEATURES = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
    "rooms_per_household", "bedrooms_per_room", "population_per_household",
]
CATEGORICAL_FEATURES = ["ocean_proximity"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, NUMERIC_FEATURES),
    ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
])

full_pipeline = Pipeline([
    ("feature_engineer", FeatureEngineer()),
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=3,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )),
])

# --------------------------------------------------------------------------
# 4. TRAIN
# --------------------------------------------------------------------------
print("Training RandomForestRegressor (this is the 'pretrained model')...")
full_pipeline.fit(X_train, y_train)

# --------------------------------------------------------------------------
# 5. EVALUATE HONESTLY (held-out test set the model never saw)
# --------------------------------------------------------------------------
preds = full_pipeline.predict(X_test)
rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
mae = float(mean_absolute_error(y_test, preds))
r2 = float(r2_score(y_test, preds))

cv_scores = cross_val_score(
    full_pipeline, X_train, y_train,
    scoring="neg_root_mean_squared_error", cv=5, n_jobs=-1,
)
cv_rmse_mean = float(-cv_scores.mean())
cv_rmse_std = float(cv_scores.std())

metrics = {
    "test_rmse": round(rmse, 2),
    "test_mae": round(mae, 2),
    "test_r2": round(r2, 4),
    "cv_rmse_mean": round(cv_rmse_mean, 2),
    "cv_rmse_std": round(cv_rmse_std, 2),
    "n_train": len(X_train),
    "n_test": len(X_test),
    "model": "RandomForestRegressor(n_estimators=150, max_depth=16)",
    "dataset": "California Housing Prices (1990 US Census, 20,640 districts)",
}
print("\n=== Test set performance ===")
for k, v in metrics.items():
    print(f"  {k}: {v}")

(MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

# --------------------------------------------------------------------------
# 6. FEATURE IMPORTANCE (for the frontend chart + for explainability)
# --------------------------------------------------------------------------
ohe = full_pipeline.named_steps["preprocessor"].named_transformers_["cat"].named_steps["onehot"]
cat_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
all_feature_names = NUMERIC_FEATURES + cat_names

importances = full_pipeline.named_steps["model"].feature_importances_
importance_pairs = sorted(
    zip(all_feature_names, importances), key=lambda p: p[1], reverse=True
)
feature_importance = [
    {"feature": name, "importance": round(float(score), 4)}
    for name, score in importance_pairs
]
(MODEL_DIR / "feature_importance.json").write_text(json.dumps(feature_importance, indent=2))
print("\nTop 5 features by importance:")
for f in feature_importance[:5]:
    print(f"  {f['feature']}: {f['importance']}")

# --------------------------------------------------------------------------
# 7. SAVE THE PRETRAINED MODEL
# --------------------------------------------------------------------------
joblib.dump(full_pipeline, MODEL_DIR / "house_price_model.pkl", compress=3)
print(f"\nSaved pretrained pipeline -> {MODEL_DIR / 'house_price_model.pkl'}")

# --------------------------------------------------------------------------
# 8. A TINY LINEAR MODEL FOR THE BROWSER-SIDE DEMO MODE
# --------------------------------------------------------------------------
# The frontend works two ways: (a) calling the real Flask /api/predict
# endpoint, which runs the full RandomForest pipeline above, or (b), if no
# backend is reachable (e.g. you're just previewing index.html as a static
# file), a lightweight client-side estimate so the page is never dead on
# arrival. That demo estimate is powered by these linear weights, fit on
# the same engineered features after scaling, so a JS function can
# replicate it with a simple dot product. It is intentionally much
# weaker than the real model — the UI always labels it "Demo estimate".
lin_pipeline = Pipeline([
    ("feature_engineer", FeatureEngineer()),
    ("preprocessor", preprocessor),
])
X_train_transformed = lin_pipeline.fit_transform(X_train)
lin_model = LinearRegression()
lin_model.fit(X_train_transformed, y_train)

scaler = preprocessor.named_transformers_["num"].named_steps["scaler"]
imputer_num = preprocessor.named_transformers_["num"].named_steps["imputer"]

linear_weights = {
    "feature_order": NUMERIC_FEATURES + cat_names,
    "coefficients": [round(float(c), 4) for c in lin_model.coef_],
    "intercept": round(float(lin_model.intercept_), 4),
    "scaler_mean": [round(float(m), 6) for m in scaler.mean_],
    "scaler_scale": [round(float(s), 6) for s in scaler.scale_],
    "numeric_features": NUMERIC_FEATURES,
    "ocean_categories": list(ohe.categories_[0]),
    "imputer_median": [round(float(m), 4) for m in imputer_num.statistics_],
}
(MODEL_DIR / "linear_weights.json").write_text(json.dumps(linear_weights, indent=2))
print(f"Saved linear demo weights -> {MODEL_DIR / 'linear_weights.json'}")

print("\nDone. Run 'python app.py' to start the API + frontend.")
