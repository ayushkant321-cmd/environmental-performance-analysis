"""Shared model definitions and evaluation for the EPI dashboard."""

import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


FEATURE_COLUMNS = [
    "log_GDP",
    "Secondary_enrollment",
    "Urban Population",
    "Employment_rate",
    "Unemployment",
]
TARGET_COLUMN = "EPI.new"


def make_model_pipelines():
    """Return all candidate estimators with preprocessing inside each pipeline."""
    return {
        "Linear Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Ridge Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Support Vector Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", SVR(kernel="rbf", C=10.0, epsilon=2.0)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(random_state=40)),
        ]),
        "Extra Trees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(n_estimators=300, random_state=40, min_samples_leaf=2, n_jobs=-1)),
        ]),
        "Gradient Boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=30)),
        ]),
    }


def train_and_evaluate(data: pd.DataFrame):
    """Evaluate six models on one holdout split and five-fold CV, then fit each on all data."""
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = make_model_pipelines()
    rows = []
    for name, pipeline in models.items():
        holdout_model = clone(pipeline)
        holdout_model.fit(X_train, y_train)
        predictions = holdout_model.predict(X_test)
        cv_scores = cross_val_score(pipeline, X, y, scoring="r2", cv=5, n_jobs=1)
        rows.append({
            "Model": name,
            "Test R²": r2_score(y_test, predictions),
            "Test MAE": mean_absolute_error(y_test, predictions),
            "CV Mean R²": cv_scores.mean(),
            "CV Std R²": cv_scores.std(),
        })
        pipeline.fit(X, y)

    results = pd.DataFrame(rows).sort_values(
        "CV Mean R²", ascending=False, ignore_index=True
    )
    return results, models
