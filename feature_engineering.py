"""
feature_engineering.py
=======================
The custom FeatureEngineer transformer lives in its OWN module, imported
by both train_model.py and app.py.

Why this matters (a real gotcha worth learning): joblib/pickle saves a
*reference* to a custom class's module path, not the class's code. If
FeatureEngineer were defined inline inside train_model.py's "__main__"
script, the pickle would point to "__main__.FeatureEngineer" — which
only exists while train_model.py is running. Load that same .pkl from
app.py (a different __main__) and unpickling fails with
"Can't get attribute 'FeatureEngineer'". Putting shared classes in their
own importable module avoids this entirely.
"""

from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Derives ratio features that are far more predictive than raw counts.

    total_rooms / total_bedrooms / population are only meaningful relative
    to how many households share them — a district with 2000 rooms across
    50 households looks very different from one with 2000 rooms across
    500 households.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["rooms_per_household"] = X["total_rooms"] / X["households"]
        X["bedrooms_per_room"] = X["total_bedrooms"] / X["total_rooms"]
        X["population_per_household"] = X["population"] / X["households"]
        return X
