"""
Generalised error analysis utilities for the Network Intrusion
Detection System.

Supports any number of individual models and ensembles.

Class definitions:
    0 = Normal
    1 = Attack
"""

import hashlib
from itertools import combinations
from pathlib import Path
import re

import numpy as np
import pandas as pd

import src.config as _cfg
from src.config import REPORT_DIR

DEFAULT_DATASET_NAME = getattr(_cfg, "DATASET_NAME", "dataset")

_DERIVED_SUFFIXES = (
    "_Prediction",
    "_Correct",
    "_Error",
    "_Error_Type",
    "_Attack_Probability",
)


def _validate_binary_array(values, name):
    """
    Validate a non-empty 1D binary {0, 1} integer array without accepting
    booleans, strings, NaNs, or fractional floats.
    """
    if isinstance(values, (pd.Series, pd.Index)):
        raw = values.to_numpy()
    else:
        raw = np.asarray(values)

    if raw.dtype == bool:
        raise ValueError(f"'{name}' must contain integer 0/1 labels, not booleans.")
    if raw.ndim != 1 or len(raw) == 0:
        raise ValueError(f"'{name}' must be a non-empty 1D array.")

    try:
        numeric = pd.to_numeric(pd.Series(raw), errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'{name}' contains non-numeric values and cannot be validated as binary labels."
        ) from exc

    if not np.all(np.isfinite(numeric)):
        raise ValueError(f"'{name}' contains non-finite values.")

    if not np.all(np.equal(np.mod(numeric, 1.0), 0.0)):
        raise ValueError(f"'{name}' must contain whole integers in {{0, 1}}, not fractional floats.")

    int_arr = numeric.astype(int)
    if not np.isin(int_arr, [0, 1]).all():
        raise ValueError(f"'{name}' must contain only binary labels 0 and 1.")

    return int_arr


def _validate_probabilities(probabilities, model_name, expected_len):
    """Validate 1D finite numeric probability array within [0, 1]."""
    if isinstance(probabilities, (pd.Series, pd.Index)):
        raw = probabilities.to_numpy()
    else:
        raw = np.asarray(probabilities)

    if raw.dtype == bool:
        raise ValueError(
            f"'{model_name}' probabilities must be numeric, not booleans."
        )
    if raw.ndim != 1 or len(raw) != expected_len:
        raise ValueError(
            f"'{model_name}' probabilities have an invalid shape or length "
            f"(expected 1D length {expected_len})."
        )

    try:
        numeric = pd.to_numeric(pd.Series(raw), errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"'{model_name}' probabilities contain non-numeric entries."
        ) from exc

    if not np.all(np.isfinite(numeric)):
        raise ValueError(
            f"'{model_name}' probabilities contain non-finite values."
        )

    if (numeric < -1e-9).any() or (numeric > 1.0 + 1e-9).any():
        raise ValueError(
            f"'{model_name}' probabilities must lie between 0 and 1 "
            f"(got [{numeric.min():.6f}, {numeric.max():.6f}])."
        )

    return np.clip(numeric, 0.0, 1.0)


def _validate_model_names(model_names, existing_columns):
    """
    Validate model names and ensure generated column names never collide
    with each other or with existing feature columns in X_test.
    """
    seen_names = set()
    seen_generated_cols = {"Actual"}
    existing_set = set(existing_columns)

    for name in model_names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"Model names must be non-empty strings, got {name!r}."
            )
        if name != name.strip():
            raise ValueError(
                f"Model name {name!r} must not have leading or trailing whitespace."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate model name detected: {name!r}.")
        seen_names.add(name)

        for suffix in _DERIVED_SUFFIXES:
            col = f"{name}{suffix}"
            if col in existing_set:
                raise ValueError(
                    f"Generated column '{col}' collides with an existing column in X_test."
                )
            if col in seen_generated_cols:
                raise ValueError(
                    f"Generated column '{col}' collides across model names."
                )
            seen_generated_cols.add(col)


def create_error_dataframe(
    X_test,
    y_test,
    predictions_by_model,
    probabilities_by_model=None,
):
    """
    Create a dataframe containing actual labels, predictions,
    probabilities and model-wise error classifications.
    """
    if not isinstance(X_test, pd.DataFrame):
        raise TypeError("X_test must be a pandas.DataFrame.")

    y_arr = _validate_binary_array(y_test, "y_test")
    n_samples = len(y_arr)

    if len(X_test) != n_samples:
        raise ValueError("X_test and y_test must have equal lengths.")

    if not predictions_by_model:
        raise ValueError("At least one model prediction is required.")

    if "Actual" in X_test.columns:
        raise ValueError("X_test already contains reserved column 'Actual'.")

    _validate_model_names(predictions_by_model.keys(), X_test.columns)

    probabilities_by_model = probabilities_by_model or {}

    unknown_probability_models = (
        set(probabilities_by_model) - set(predictions_by_model)
    )
    if unknown_probability_models:
        raise ValueError(
            "Probabilities supplied for unknown models: "
            f"{sorted(unknown_probability_models)}"
        )

    derived_columns = {"Actual": y_arr}

    for model_name, raw_predictions in predictions_by_model.items():
        predictions = _validate_binary_array(
            raw_predictions,
            f"{model_name} predictions",
        )

        if len(predictions) != n_samples:
            raise ValueError(
                f"{model_name} predictions have an invalid length "
                f"(expected {n_samples}, got {len(predictions)})."
            )

        derived_columns[f"{model_name}_Prediction"] = predictions
        derived_columns[f"{model_name}_Correct"] = (y_arr == predictions)
        derived_columns[f"{model_name}_Error"] = (
            y_arr != predictions
        ).astype(int)
        derived_columns[f"{model_name}_Error_Type"] = np.select(
            [
                (y_arr == 0) & (predictions == 1),
                (y_arr == 1) & (predictions == 0),
            ],
            [
                "False Positive",
                "False Negative",
            ],
            default="Correct",
        )

        if model_name in probabilities_by_model:
            derived_columns[f"{model_name}_Attack_Probability"] = (
                _validate_probabilities(
                    probabilities_by_model[model_name],
                    model_name=model_name,
                    expected_len=n_samples,
                )
            )

    base_df = X_test.reset_index(drop=True)
    derived_df = pd.DataFrame(derived_columns, index=base_df.index)
    return pd.concat([base_df, derived_df], axis=1)


def get_misclassified_samples(
    error_df,
    model_name,
):
    """Return samples misclassified by a specified model."""
    column = f"{model_name}_Error"

    if column not in error_df.columns:
        raise ValueError(f"Unknown model: {model_name}")

    return error_df[error_df[column] == 1].copy()


def split_errors(
    error_df,
    model_name,
):
    """Separate false positives and false negatives."""
    column = f"{model_name}_Error_Type"

    if column not in error_df.columns:
        raise ValueError(f"Unknown model: {model_name}")

    fp = error_df[error_df[column] == "False Positive"].copy()
    fn = error_df[error_df[column] == "False Negative"].copy()

    return fp, fn


def calculate_error_summary(error_df):
    """
    Validate structural and logical consistency of `error_df` and calculate
    model-wise error counts, false positives, false negatives, and error rates.
    """
    if not isinstance(error_df, pd.DataFrame) or len(error_df) == 0:
        raise ValueError("error_df must be a non-empty pandas.DataFrame.")

    if "Actual" not in error_df.columns:
        raise ValueError("error_df is missing required 'Actual' column.")

    y_true = _validate_binary_array(error_df["Actual"], "Actual")
    total_samples = len(error_df)

    model_names = [
        column[:-len("_Prediction")]
        for column in error_df.columns
        if column.endswith("_Prediction")
    ]

    if not model_names:
        raise ValueError("error_df contains no '*_Prediction' columns.")

    valid_error_types = {"Correct", "False Positive", "False Negative"}
    summary = []

    for model_name in model_names:
        pred_col = f"{model_name}_Prediction"
        correct_col = f"{model_name}_Correct"
        error_col = f"{model_name}_Error"
        error_type_col = f"{model_name}_Error_Type"

        missing_cols = [
            col for col in (pred_col, correct_col, error_col, error_type_col)
            if col not in error_df.columns
        ]
        if missing_cols:
            raise ValueError(
                f"Incomplete error information for '{model_name}'; missing {missing_cols}."
            )

        preds = _validate_binary_array(error_df[pred_col], pred_col)
        errors = _validate_binary_array(error_df[error_col], error_col)
        correct_flags = error_df[correct_col].to_numpy()
        if correct_flags.dtype != bool:
            raise ValueError(f"'{correct_col}' must be a boolean column.")

        expected_errors = (y_true != preds).astype(int)
        if not np.array_equal(errors, expected_errors):
            raise ValueError(
                f"Inconsistent '{error_col}' values relative to 'Actual' and '{pred_col}'."
            )
        if not np.array_equal(correct_flags, expected_errors == 0):
            raise ValueError(
                f"Inconsistent '{correct_col}' values relative to '{error_col}'."
            )

        observed_types = set(error_df[error_type_col].dropna().unique())
        if error_df[error_type_col].isna().any() or not observed_types.issubset(valid_error_types):
            raise ValueError(
                f"'{error_type_col}' contains invalid or missing categories: {observed_types}."
            )

        expected_types = np.select(
            [
                (y_true == 0) & (preds == 1),
                (y_true == 1) & (preds == 0),
            ],
            [
                "False Positive",
                "False Negative",
            ],
            default="Correct",
        )
        if not np.array_equal(error_df[error_type_col].to_numpy(dtype=str), expected_types):
            raise ValueError(
                f"Inconsistent '{error_type_col}' labels relative to 'Actual' and '{pred_col}'."
            )

        fp_count = int((error_df[error_type_col] == "False Positive").sum())
        fn_count = int((error_df[error_type_col] == "False Negative").sum())
        error_count = int(errors.sum())

        if fp_count + fn_count != error_count:
            raise ValueError(
                f"Count mismatch for '{model_name}': FP ({fp_count}) + FN ({fn_count}) != Errors ({error_count})."
            )

        summary.append({
            "Model": model_name,
            "Total_Samples": total_samples,
            "Correct_Predictions": total_samples - error_count,
            "Incorrect_Predictions": error_count,
            "False_Positives": fp_count,
            "False_Negatives": fn_count,
            "Error_Rate": error_count / total_samples,
        })

    return pd.DataFrame(summary)


def calculate_error_overlap(error_df):
    """
    Quantify pairwise error overlap and disagreement across evaluated models,
    plus sample-level error multiplicity (how many models misclassify each record).

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        (pairwise_overlap_df, multiplicity_df)
    """
    summary = calculate_error_summary(error_df)
    model_names = summary["Model"].tolist()
    total_samples = len(error_df)

    error_matrix = np.column_stack(
        [error_df[f"{name}_Error"].to_numpy(dtype=int) for name in model_names]
    )

    # Sample-level error multiplicity distribution
    errors_per_sample = error_matrix.sum(axis=1)
    multiplicity_rows = []
    for k in range(len(model_names) + 1):
        count = int((errors_per_sample == k).sum())
        multiplicity_rows.append({
            "Models_Misclassifying_Sample": k,
            "Total_Models": len(model_names),
            "Sample_Count": count,
            "Sample_Share": count / total_samples,
        })
    multiplicity_df = pd.DataFrame(multiplicity_rows)

    # Pairwise model error overlap
    pair_rows = []
    for i, j in combinations(range(len(model_names)), 2):
        err_a = error_matrix[:, i] == 1
        err_b = error_matrix[:, j] == 1

        both_wrong = int(np.logical_and(err_a, err_b).sum())
        only_a_wrong = int(np.logical_and(err_a, ~err_b).sum())
        only_b_wrong = int(np.logical_and(~err_a, err_b).sum())
        either_wrong = both_wrong + only_a_wrong + only_b_wrong
        disagreement = only_a_wrong + only_b_wrong

        pair_rows.append({
            "Model_A": model_names[i],
            "Model_B": model_names[j],
            "Both_Incorrect": both_wrong,
            "Only_Model_A_Incorrect": only_a_wrong,
            "Only_Model_B_Incorrect": only_b_wrong,
            "Disagreement_Count": disagreement,
            "Disagreement_Rate": disagreement / total_samples,
            "Error_Jaccard_Similarity": (
                both_wrong / either_wrong if either_wrong > 0 else 1.0
            ),
        })

    pairwise_df = pd.DataFrame(pair_rows)
    return pairwise_df, multiplicity_df


def _safe_filename(model_name):
    """Convert model names into collision-resistant filesystem-safe filenames."""
    raw = str(model_name)
    slug = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        raw.lower(),
    ).strip("_") or "model"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{digest}"


def _sanitise_dataset_prefix(dataset_name):
    """Convert a dataset name into a safe lowercase filename prefix."""
    raw = str(dataset_name).strip() if dataset_name is not None else ""
    if not raw:
        return "dataset"
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.lower()).strip("_") or "dataset"


def save_error_analysis(
    error_df,
    output_dir=REPORT_DIR,
    dataset_name=DEFAULT_DATASET_NAME,
    include_overlap=False,
):
    """
    Save model-wise error analysis for every evaluated model.

    Outputs
    -------
    {dataset}_error_analysis.csv
    {dataset}_error_summary.csv
    {dataset}_{model}_misclassified.csv
    {dataset}_{model}_false_positives.csv
    {dataset}_{model}_false_negatives.csv
    Optionally (when include_overlap=True):
    {dataset}_error_overlap_pairwise.csv
    {dataset}_error_overlap_multiplicity.csv
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _sanitise_dataset_prefix(dataset_name)

    summary = calculate_error_summary(error_df)

    error_df.to_csv(
        output_dir / f"{prefix}_error_analysis.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / f"{prefix}_error_summary.csv",
        index=False,
    )

    for model_name in summary["Model"].tolist():
        misclassified = get_misclassified_samples(
            error_df,
            model_name,
        )

        fp, fn = split_errors(
            error_df,
            model_name,
        )

        safe_name = _safe_filename(model_name)

        misclassified.to_csv(
            output_dir / f"{prefix}_{safe_name}_misclassified.csv",
            index=False,
        )

        fp.to_csv(
            output_dir / f"{prefix}_{safe_name}_false_positives.csv",
            index=False,
        )

        fn.to_csv(
            output_dir / f"{prefix}_{safe_name}_false_negatives.csv",
            index=False,
        )

    if include_overlap:
        pairwise_df, multiplicity_df = calculate_error_overlap(error_df)
        pairwise_df.to_csv(
            output_dir / f"{prefix}_error_overlap_pairwise.csv",
            index=False,
        )
        multiplicity_df.to_csv(
            output_dir / f"{prefix}_error_overlap_multiplicity.csv",
            index=False,
        )

    print(f"\nModel-wise Error Analysis ({dataset_name})")
    print("-" * 65)
    print(summary.to_string(index=False))

    print(f"\nError analysis saved to: {output_dir}")