# hemu.aidev.California house price predictor

# Parcel — California House Price Predictor

A complete, real-world house price prediction project: a real dataset, an
actual trained model, a Flask API, and a frontend that talks to it. Built
so you can read every file and understand exactly how a model goes from
"a CSV on disk" to "a number in a browser."

## What's actually real here

- **Dataset**: California Housing Prices — 20,640 census districts from the
  1990 US Census (`data/housing.csv`). This is a genuine, widely-used
  benchmark dataset, not synthetic data.
- **Model**: a `RandomForestRegressor` (300 trees) trained on that data,
  wrapped in a scikit-learn `Pipeline` that also handles missing values,
  scaling, one-hot encoding, and feature engineering. Test-set R² ≈ 0.82,
  RMSE ≈ $48,000 — solid, honest performance for this dataset (it tops
  out around R² 0.80–0.85 in most published work, since the data lacks
  things like square footage or bedroom count per house — it's
  *district-level* aggregate data, a real-world limitation worth knowing).
- **The "pretrained model"**: `model/house_price_model.pkl`, produced by
  `train_model.py` and loaded once at Flask startup — never retrained
  per-request, which is how production ML services actually work.

## Project structure

```
hpp/
├── data/
│   └── housing.csv              # the raw dataset
├── model/
│   ├── house_price_model.pkl    # the pretrained sklearn Pipeline
│   ├── metrics.json             # honest test-set evaluation
│   ├── feature_importance.json  # what the model weighs most
│   └── linear_weights.json      # small linear model for the JS demo fallback
├── feature_engineering.py       # custom transformer, shared by train + serve
├── train_model.py               # OFFLINE: trains and saves the model
├── app.py                       # ONLINE: Flask API that serves predictions
├── templates/
│   └── index.html               # the page Flask serves
├── static/
│   ├── css/style.css            # the "blueprint / land-survey" visual design
│   └── js/script.js             # form logic, live map, API calls, demo fallback
└── requirements.txt
```

## Running it

```bash
pip install -r requirements.txt

# Train the model (takes ~10 seconds). This regenerates everything in model/.
python train_model.py

# Start the API + frontend
python app.py
```

Then open **http://127.0.0.1:5000**.

You don't strictly need to re-run `train_model.py` — the trained
`house_price_model.pkl` is already included — but running it yourself is
the best way to see the training process end to end and watch the metrics
print out.

## How the pieces fit together (the part worth learning)

**1. Training is separate from serving.** `train_model.py` is a script you
run once, by hand, when you want a new model. It does not run inside the
web server. This separation — train offline, deploy a frozen artifact —
is how almost every real ML system works, from a startup's recommendation
engine to a bank's credit model. Mixing them (retraining on every request)
is a beginner mistake that's slow and non-reproducible.

**2. The model is a single serialized Pipeline, not just an algorithm.**
`house_price_model.pkl` doesn't just contain a `RandomForestRegressor` —
it contains the *entire* preprocessing chain: imputing missing
`total_bedrooms` values, scaling numeric features, one-hot encoding
`ocean_proximity`, and deriving the engineered ratio features
(`rooms_per_household`, etc.). That means `app.py` can hand it raw,
unprocessed user input and get a prediction back — it never has to
remember "oh right, I need to scale this first." This is the single
biggest thing that breaks naive ML demos: training-serving skew, where
the preprocessing in the notebook doesn't exactly match the preprocessing
in production. Bundling it into one `Pipeline` object eliminates that
class of bug entirely.

**3. Custom transformers need their own module.** `feature_engineer.py`
exists as a separate file — not defined inline in `train_model.py` —
specifically so that `app.py` can `import` the same class and successfully
unpickle the model. This bit us during development (see the comment at
the top of `feature_engineering.py`); it's a real gotcha, not a
hypothetical one.

**4. Uncertainty isn't fake.** The `/api/predict` response includes a
range, computed by asking each of the 300 trees in the forest for its own
individual prediction and looking at how much they disagree
(`app.py`, in the `predict()` function). Wide disagreement among the
trees means the input looks unusual relative to what the model was
trained on — a legitimate, free-of-charge confidence signal that doesn't
require a separate model.

**5. The frontend degrades gracefully.** `script.js` tries the real
`/api/predict` endpoint first. If that fails to connect — say you're
previewing `index.html` without `app.py` running — it falls back to a
small embedded linear model (`DEMO_WEIGHTS`) so the page still does
*something* useful, clearly labeled "Demo estimate." This pattern
(graceful degradation instead of a dead page) shows up constantly in
real products.

**6. The dataset's limits are stated, not hidden.** Prices are in 1990
census dollars; the API applies a simple inflation multiplier
(`INFLATION_MULTIPLIER_1990_TO_TODAY` in `app.py`) to give a present-day
estimate, and says so explicitly in the response. Every real model has a
"as-of" date and a domain it was trained on — silently presenting stale
numbers as current is how trust in a model erodes.

## Ways to extend this (good next steps for learning)

- Swap `RandomForestRegressor` for `GradientBoostingRegressor` or
  `xgboost.XGBRegressor` in `train_model.py` and compare `model/metrics.json`
  before/after.
- Add `GridSearchCV` or `RandomizedSearchCV` around the model step to tune
  `n_estimators`, `max_depth`, `min_samples_leaf`.
- Replace the synthetic inflation multiplier with a real lookup (e.g. CPI
  data by year) for a more honest present-day estimate.
- Add authentication and rate limiting to `/api/predict` before deploying
  it publicly — this demo has neither.
- Containerize with a `Dockerfile` and swap Flask's dev server for
  `gunicorn` (the app already warns you about this — read the console
  output when you run `python app.py`).
- Try the dataset's other natural target: predict `ocean_proximity`
  category from the other features as a classification exercise instead.

## A note on accuracy

This dataset is genuinely about 30+ years old and describes California
specifically — it will not generalize to other states or to 2026 home
prices without real adjustment (the inflation multiplier here is a rough
approximation, not a rigorous one). Treat this as a learning project and
a solid architectural template, not a tool for actually pricing a real
home — for that, you'd want current comparable sales data and likely a
licensed appraiser.
