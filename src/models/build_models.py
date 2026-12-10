"""
Model construction for the Network Intrusion Detection System.

Creates Random Forest, Logistic Regression, and XGBoost
pipelines with integrated preprocessing.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    RANDOM_STATE,
    RF_ESTIMATORS,
    LR_MAX_ITER,
)

from src.data.preprocessing import build_preprocessor


def _wrap_classifier(X_train, classifier):
    """Attach a fresh preprocessing pipeline to a classifier estimator."""
    preprocessor = build_preprocessor(X_train)
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )


def _validate_xgb_targets(X_train, y_train):
    """Validate binary {0, 1} targets for computing scale_pos_weight."""
    if y_train is None:
        raise ValueError("y_train cannot be None when building XGBoost.")

    y_arr = (
        y_train.to_numpy()
        if isinstance(y_train, (pd.Series, pd.Index))
        else np.asarray(y_train)
    )
    if y_arr.dtype == bool:
        raise ValueError("y_train must contain integer 0/1 labels, not booleans.")
    if y_arr.ndim != 1 or len(y_arr) == 0:
        raise ValueError("y_train must be a non-empty 1D array.")
    if X_train is not None and len(y_arr) != len(X_train):
        raise ValueError(
            f"X_train ({len(X_train)} rows) and y_train ({len(y_arr)} rows) must match in length."
        )
    if not np.all(np.isfinite(y_arr)):
        raise ValueError("y_train contains non-finite values.")
    if not np.isin(y_arr, [0, 1]).all():
        raise ValueError("y_train must contain only binary labels 0 and 1.")

    y_int = y_arr.astype(int)
    negative_count = int(np.sum(y_int == 0))
    positive_count = int(np.sum(y_int == 1))

    if positive_count == 0:
        raise ValueError("Training data contains no attack samples.")
    if negative_count == 0:
        raise ValueError("Training data contains no normal samples.")

    return negative_count / positive_count


def build_random_forest(X_train):
    """Build a Random Forest classification pipeline."""
    classifier = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return _wrap_classifier(X_train, classifier)


def build_logistic_regression(X_train):
    """Build a Logistic Regression classification pipeline."""
    classifier = LogisticRegression(
        max_iter=LR_MAX_ITER,
        class_weight="balanced",
        solver="lbfgs",
        random_state=RANDOM_STATE,
    )
    return _wrap_classifier(X_train, classifier)


def build_xgboost(X_train, y_train, n_estimators=500):
    """Build an XGBoost classification pipeline."""
    scale_pos_weight = _validate_xgb_targets(X_train, y_train)

    classifier = XGBClassifier(
        n_estimators=int(n_estimators),
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    return _wrap_classifier(X_train, classifier)