"""
Ensemble learning for the Network Intrusion Detection System.

Supports equal-weight and validation-optimised weighted probability fusion of:
- Random Forest
- Logistic Regression
- XGBoost

Ensemble weights and classification thresholds are optimised using validation data only.
"""

import itertools
import numpy as np

from sklearn.metrics import (
    matthews_corrcoef,
    f1_score,
    recall_score,
)

from src.config import (
    WEIGHT_GRID,
    THRESHOLD_GRID,
)


def _validate_binary_labels(y):
    """Validate that labels form a non-empty 1D binary {0, 1} integer array."""
    arr = np.asarray(y)
    if arr.dtype == bool:
        raise ValueError("Binary labels must be integer 0/1 values, not booleans.")
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Labels must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Labels contain non-finite values.")
    unique_vals = set(np.unique(arr).tolist())
    if not unique_vals.issubset({0, 1}):
        raise ValueError(f"Binary labels must be in {{0, 1}}, got {unique_vals}.")
    return arr.astype(int)


def _validate_probabilities(probabilities, name="probabilities", expected_len=None):
    """Validate 1D finite probability array within [0, 1]."""
    raw = np.asarray(probabilities)
    if raw.dtype == bool:
        raise ValueError(f"'{name}' must contain numeric probabilities, not booleans.")
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"'{name}' contains non-finite values.")
    if np.any(arr < -1e-9) or np.any(arr > 1.0 + 1e-9):
        raise ValueError(
            f"'{name}' probabilities must lie in [0, 1], "
            f"got [{arr.min():.6f}, {arr.max():.6f}]."
        )
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(
            f"Length mismatch for '{name}': expected {expected_len}, got {len(arr)}."
        )
    return np.clip(arr, 0.0, 1.0)


def _validate_threshold(threshold):
    """Validate scalar prediction threshold in [0, 1]."""
    if isinstance(threshold, (bool, np.bool_)) or np.ndim(threshold) != 0:
        raise ValueError("Prediction threshold must be a numeric scalar value.")
    val = float(threshold)
    if not np.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"Prediction threshold must lie in [0, 1], got {val}.")
    return val


def get_attack_probabilities(model, X):
    """
    Extract and validate predicted probabilities for attack class (1).
    """
    probabilities = model.predict_proba(X)
    classes = np.asarray(model.classes_)

    attack_indices = np.where(classes == 1)[0]

    if len(attack_indices) == 0:
        raise ValueError(
            "The model has no probability column for attack class 1."
        )

    return _validate_probabilities(
        probabilities[:, attack_indices[0]],
        name="model_probabilities",
    )


def get_model_probabilities(models, X):
    """
    Obtain and validate attack probabilities from multiple calibrated models.
    """
    if not models:
        raise ValueError("At least one model must be provided.")

    probabilities = {}
    expected_len = None

    for name, model in models.items():
        probs = get_attack_probabilities(model, X)
        probs = _validate_probabilities(
            probs,
            name=name,
            expected_len=expected_len,
        )
        expected_len = len(probs)
        probabilities[name] = probs

    return probabilities


def fuse_probabilities(probabilities_by_model, weights):
    """
    Combine model probabilities using validated weighted probability fusion.
    """
    if not probabilities_by_model:
        raise ValueError("probabilities_by_model cannot be empty.")

    if set(probabilities_by_model) != set(weights):
        raise ValueError(
            "Probability and weight dictionaries must contain "
            "the same model names."
        )

    weight_values = np.asarray(
        list(weights.values()),
        dtype=float,
    )

    if not np.all(np.isfinite(weight_values)):
        raise ValueError("Ensemble weights must be finite.")

    if np.any(weight_values < 0.0):
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(weight_values.sum(), 1.0, atol=1e-9):
        raise ValueError(
            f"Ensemble weights must sum to 1.0, got {weight_values.sum():.6f}."
        )

    first_probs = _validate_probabilities(
        next(iter(probabilities_by_model.values())),
        name="first_model",
    )
    n_samples = len(first_probs)
    fused_probabilities = np.zeros(n_samples, dtype=float)

    for name, probabilities in probabilities_by_model.items():
        validated_probs = _validate_probabilities(
            probabilities,
            name=name,
            expected_len=n_samples,
        )
        fused_probabilities += float(weights[name]) * validated_probs

    return _validate_probabilities(
        fused_probabilities,
        name="fused_probabilities",
        expected_len=n_samples,
    )


def generate_weight_combinations(model_names):
    """
    Generate valid weight combinations from WEIGHT_GRID.

    All weights are non-negative and sum to 1.
    """
    model_names = list(model_names)
    number_of_models = len(model_names)

    if number_of_models == 0:
        raise ValueError("At least one model name must be provided.")

    weight_grid = sorted(
        set(float(weight) for weight in WEIGHT_GRID)
    )

    if number_of_models == 1:
        yield {model_names[0]: 1.0}
        return

    if not weight_grid:
        raise ValueError("WEIGHT_GRID cannot be empty.")

    if not np.isclose(weight_grid[0], 0.0):
        raise ValueError("WEIGHT_GRID must include 0.0.")

    if not np.isclose(weight_grid[-1], 1.0):
        raise ValueError("WEIGHT_GRID must include 1.0.")

    tolerance = 1e-9

    for partial_weights in itertools.product(
        weight_grid,
        repeat=number_of_models - 1,
    ):
        remaining_weight = 1.0 - sum(partial_weights)

        if remaining_weight < -tolerance:
            continue

        if not any(
            np.isclose(remaining_weight, weight, atol=tolerance)
            for weight in weight_grid
        ):
            continue

        weights = {
            name: float(weight)
            for name, weight in zip(
                model_names[:-1],
                partial_weights,
            )
        }

        weights[model_names[-1]] = round(
            float(max(0.0, remaining_weight)),
            12,
        )

        yield weights


def optimize_threshold(y_true, probabilities):
    """
    Find the classification threshold that optimises
    MCC, with F1-score and recall as tie-breakers.

    Uses validation data only.
    """
    y_arr = _validate_binary_labels(y_true)
    probs = _validate_probabilities(
        probabilities,
        name="probabilities",
        expected_len=len(y_arr),
    )

    best_score = None
    best_parameters = None

    for raw_threshold in THRESHOLD_GRID:
        threshold = _validate_threshold(raw_threshold)

        predictions = (
            probs >= threshold
        ).astype(int)

        mcc = matthews_corrcoef(
            y_arr,
            predictions,
        )

        f1 = f1_score(
            y_arr,
            predictions,
            zero_division=0,
        )

        recall = recall_score(
            y_arr,
            predictions,
            zero_division=0,
        )

        current_score = (
            mcc,
            f1,
            recall,
        )

        if (
            best_score is None
            or current_score > best_score
        ):
            best_score = current_score

            best_parameters = {
                "threshold": float(threshold),
                "validation_mcc": float(mcc),
                "validation_f1": float(f1),
                "validation_recall": float(recall),
            }

    if best_parameters is None:
        raise RuntimeError("No valid threshold was evaluated.")

    return best_parameters


def optimize_equal_weight_ensemble(
    models,
    X_val,
    y_val,
    probabilities_by_model=None,
):
    """
    Evaluate an equal-weight probability ensemble baseline (w_m = 1 / M)
    using the exact same validation threshold optimisation objective
    (MCC -> F1 -> recall) as the weighted ensemble.
    """
    if not models:
        raise ValueError("At least one model must be provided.")

    y_true = _validate_binary_labels(y_val)

    if probabilities_by_model is None:
        probabilities_by_model = get_model_probabilities(
            models,
            X_val,
        )
    else:
        missing = set(models) - set(probabilities_by_model)
        if missing:
            raise ValueError(
                f"probabilities_by_model is missing required models: {sorted(missing)}."
            )
        probabilities_by_model = {
            name: _validate_probabilities(
                probabilities_by_model[name],
                name=name,
                expected_len=len(y_true),
            )
            for name in models.keys()
        }

    model_names = list(models.keys())
    equal_weight = 1.0 / len(model_names)
    weights = {name: float(equal_weight) for name in model_names}

    fused_probabilities = fuse_probabilities(
        probabilities_by_model,
        weights,
    )

    threshold_params = optimize_threshold(
        y_true,
        fused_probabilities,
    )

    return {
        "weights": weights,
        "threshold": threshold_params["threshold"],
        "validation_mcc": threshold_params["validation_mcc"],
        "validation_f1": threshold_params["validation_f1"],
        "validation_recall": threshold_params["validation_recall"],
    }


def optimize_ensemble(
    models,
    X_val,
    y_val,
    probabilities_by_model=None,
):
    """
    Optimise model weights and classification threshold
    using validation data only.

    Optimisation priority:
    1. Highest MCC
    2. Highest F1-score
    3. Highest attack recall
    """
    if not models:
        raise ValueError("At least one model must be provided.")

    y_true = _validate_binary_labels(y_val)

    if probabilities_by_model is None:
        probabilities_by_model = get_model_probabilities(
            models,
            X_val,
        )
    else:
        missing = set(models) - set(probabilities_by_model)
        if missing:
            raise ValueError(
                f"probabilities_by_model is missing required models: {sorted(missing)}."
            )
        probabilities_by_model = {
            name: _validate_probabilities(
                probabilities_by_model[name],
                name=name,
                expected_len=len(y_true),
            )
            for name in models.keys()
        }

    best_score = None
    best_parameters = None

    weight_combinations = generate_weight_combinations(
        models.keys()
    )

    for weights in weight_combinations:
        fused_probabilities = fuse_probabilities(
            probabilities_by_model,
            weights,
        )

        for raw_threshold in THRESHOLD_GRID:
            threshold = _validate_threshold(raw_threshold)

            predictions = (
                fused_probabilities >= threshold
            ).astype(int)

            mcc = matthews_corrcoef(
                y_true,
                predictions,
            )

            f1 = f1_score(
                y_true,
                predictions,
                zero_division=0,
            )

            recall = recall_score(
                y_true,
                predictions,
                zero_division=0,
            )

            current_score = (
                mcc,
                f1,
                recall,
            )

            if (
                best_score is None
                or current_score > best_score
            ):
                best_score = current_score

                best_parameters = {
                    "weights": weights.copy(),
                    "threshold": float(threshold),
                    "validation_mcc": float(mcc),
                    "validation_f1": float(f1),
                    "validation_recall": float(recall),
                }

    if best_parameters is None:
        raise RuntimeError(
            "No valid ensemble configuration was evaluated."
        )

    return best_parameters


def predict_ensemble(
    models,
    X,
    ensemble_parameters,
    probabilities_by_model=None,
):
    """
    Generate ensemble probabilities and binary predictions.
    """
    threshold = _validate_threshold(ensemble_parameters["threshold"])
    weight_keys = set(ensemble_parameters["weights"].keys())

    if models is not None and set(models.keys()) != weight_keys:
        raise ValueError(
            "Model dictionary keys must match ensemble_parameters['weights']."
        )

    if probabilities_by_model is None:
        probabilities_by_model = get_model_probabilities(
            models,
            X,
        )
    else:
        missing = weight_keys - set(probabilities_by_model.keys())
        if missing:
            raise ValueError(
                f"probabilities_by_model is missing required models: {sorted(missing)}."
            )
        probabilities_by_model = {
            name: _validate_probabilities(probabilities_by_model[name], name=name)
            for name in ensemble_parameters["weights"].keys()
        }

    fused_probabilities = fuse_probabilities(
        probabilities_by_model,
        ensemble_parameters["weights"],
    )

    predictions = (
        fused_probabilities >= threshold
    ).astype(int)

    return predictions, fused_probabilities