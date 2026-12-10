"""
Model training and probability calibration for Network Intrusion Detection.

Splits the training dataset into stratified fit and validation partitions,
then trains calibrated Random Forest, Logistic Regression, and XGBoost
classifiers using `CalibratedClassifierCV` with sigmoid calibration on the
fit subset only.
"""

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.config import (
    RANDOM_STATE,
    VALIDATION_SIZE,
    CV_FOLDS,
)

from src.models.build_models import (
    build_random_forest,
    build_logistic_regression,
    build_xgboost,
)


def _validate_features_and_targets(X, y, context="dataset"):
    """Validate aligned non-empty features and binary {0, 1} targets."""
    if X is None or not isinstance(X, pd.DataFrame) or len(X) == 0:
        raise ValueError(f"{context}: features X must be a non-empty pandas.DataFrame.")

    if y is None:
        raise ValueError(f"{context}: targets y cannot be None.")

    y_raw = y.to_numpy() if isinstance(y, (pd.Series, pd.Index)) else np.asarray(y)
    if y_raw.dtype == bool:
        raise ValueError(f"{context}: binary targets must be integers 0/1, not booleans.")
    if y_raw.ndim != 1 or len(y_raw) != len(X):
        raise ValueError(
            f"{context}: X ({len(X)} rows) and y ({len(y_raw)} rows) must have matching lengths."
        )
    if not np.all(np.isfinite(y_raw)):
        raise ValueError(f"{context}: binary targets contain non-finite values.")
    if not np.isin(y_raw, [0, 1]).all():
        raise ValueError(f"{context}: binary targets must contain only 0 and 1.")

    return X, y_raw.astype(int)


def _calibrate_estimator(estimator, cv):
    """Wrap a base estimator pipeline in sigmoid CalibratedClassifierCV."""
    return CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=cv,
        n_jobs=1,
    )


def split_training_data(X_train, y_train):
    """
    Split the training data into stratified fit and validation subsets.

    Stratification preserves the binary class distribution across both subsets.
    """
    if (
        isinstance(VALIDATION_SIZE, (bool, np.bool_))
        or not isinstance(VALIDATION_SIZE, (float, int, np.floating, np.integer))
        or not np.isfinite(VALIDATION_SIZE)
        or not (0.0 < float(VALIDATION_SIZE) < 1.0)
    ):
        raise ValueError(
            f"VALIDATION_SIZE must lie strictly between 0 and 1, got {VALIDATION_SIZE!r}."
        )

    X_val_ready, y_arr = _validate_features_and_targets(
        X_train,
        y_train,
        context="split_training_data",
    )

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_val_ready,
        y_arr,
        test_size=float(VALIDATION_SIZE),
        random_state=RANDOM_STATE,
        stratify=y_arr,
    )

    return X_fit, X_val, y_fit, y_val


def train_models(X_fit, y_fit):
    """
    Train calibrated Random Forest, Logistic Regression, and XGBoost models.

    Probability calibration is performed using stratified cross-validation
    on the fit subset only.

    Returns
    -------
    calibrated_rf : CalibratedClassifierCV
    calibrated_lr : CalibratedClassifierCV
    calibrated_xgb : CalibratedClassifierCV
    """
    X_fit_ready, y_fit_arr = _validate_features_and_targets(
        X_fit,
        y_fit,
        context="train_models",
    )

    rf_model = build_random_forest(X_fit_ready)
    lr_model = build_logistic_regression(X_fit_ready)
    xgb_model = build_xgboost(X_fit_ready, y_fit_arr)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    calibrated_rf = _calibrate_estimator(rf_model, cv)
    calibrated_lr = _calibrate_estimator(lr_model, cv)
    calibrated_xgb = _calibrate_estimator(xgb_model, cv)

    calibrated_rf.fit(X_fit_ready, y_fit_arr)
    calibrated_lr.fit(X_fit_ready, y_fit_arr)
    calibrated_xgb.fit(X_fit_ready, y_fit_arr)

    return calibrated_rf, calibrated_lr, calibrated_xgb