"""
Attack-category analysis for the Network Intrusion Detection System.

The classifiers perform binary classification:
    0 = Normal
    1 = Attack

This module evaluates how effectively each model detects samples
belonging to individual attack families across supported datasets
(NSL-KDD, UNSW-NB15), including 95% Wilson score confidence intervals
for rare attack categories, macro-averaged category detection rates,
and dataset-prefixed outputs. It does not perform multiclass classification.
"""

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import REPORT_DIR, PLOT_DIR


NSL_KDD_CATEGORIES = [
    "DoS",
    "Probe",
    "R2L",
    "U2R",
]

UNSW_NB15_CATEGORIES = [
    "Generic",
    "Exploits",
    "Fuzzers",
    "DoS",
    "Reconnaissance",
    "Analysis",
    "Backdoor",
    "Shellcode",
    "Worms",
]

# Backward-compatible default alias
ATTACK_CATEGORIES = NSL_KDD_CATEGORIES


def _normalise_category_names(attack_categories):
    """Normalise category names case-insensitively while preserving canonical display names."""
    category_map = {
        "normal": "Normal",
        "dos": "DoS",
        "probe": "Probe",
        "r2l": "R2L",
        "u2r": "U2R",
        "generic": "Generic",
        "exploits": "Exploits",
        "fuzzers": "Fuzzers",
        "reconnaissance": "Reconnaissance",
        "analysis": "Analysis",
        "backdoor": "Backdoor",
        "shellcode": "Shellcode",
        "worms": "Worms",
    }
    normalised = []
    for category in attack_categories:
        value = str(category).strip()
        key = value.casefold()
        normalised.append(category_map.get(key, value))
    return np.asarray(normalised, dtype=str)


def _sanitise_dataset_prefix(dataset_name):
    """Convert a dataset name into a safe, non-empty lowercase filename prefix."""
    if dataset_name is None or isinstance(dataset_name, (bool, np.bool_)):
        raise ValueError(
            f"dataset_name must be a non-empty string, got {dataset_name!r}."
        )
    raw = str(dataset_name).strip()
    if not raw:
        raise ValueError("dataset_name cannot be empty.")
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.lower()).strip("_") or "dataset"


def _wilson_confidence_interval(successes, totals, confidence_level=0.95):
    """
    Compute Wilson score confidence intervals for binomial proportions.

    Handles boundary counts (k = 0 and k = n) cleanly without collapsing to
    zero width or exceeding [0, 1], making it well suited for rare attack
    categories such as U2R and Worms.
    """
    if (
        isinstance(confidence_level, (bool, np.bool_))
        or not isinstance(confidence_level, (float, int, np.floating, np.integer))
        or not np.isfinite(confidence_level)
        or confidence_level <= 0.0
        or confidence_level >= 1.0
    ):
        raise ValueError(
            f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}."
        )

    k_raw = np.asarray(successes)
    n_raw = np.asarray(totals)
    if k_raw.dtype == bool or n_raw.dtype == bool:
        raise ValueError("successes and totals must be integer counts, not booleans.")

    k = np.asarray(k_raw, dtype=np.float64)
    n = np.asarray(n_raw, dtype=np.float64)

    if k.shape != n.shape:
        raise ValueError("successes and totals must have identical shapes.")
    if not np.isfinite(k).all() or not np.isfinite(n).all():
        raise ValueError("successes and totals must contain finite values.")
    if np.any(k < 0) or np.any(n < 0):
        raise ValueError("successes and totals cannot be negative.")
    if np.any(k > n):
        raise ValueError("successes cannot exceed totals.")
    if np.any(k != np.floor(k)) or np.any(n != np.floor(n)):
        raise ValueError("successes and totals must contain integer counts.")

    z = float(norm.ppf(1.0 - (1.0 - float(confidence_level)) / 2.0))
    z2 = z * z

    ci_low = np.full_like(k, np.nan, dtype=np.float64)
    ci_high = np.full_like(k, np.nan, dtype=np.float64)

    valid = n > 0.0
    if not np.any(valid):
        return ci_low, ci_high

    p_hat = np.divide(k, n, out=np.zeros_like(k), where=valid)
    denom = 1.0 + z2 / n[valid]
    center = p_hat[valid] + z2 / (2.0 * n[valid])
    radius = z * np.sqrt(
        (p_hat[valid] * (1.0 - p_hat[valid]) + z2 / (4.0 * n[valid])) / n[valid]
    )

    ci_low[valid] = np.clip((center - radius) / denom, 0.0, 1.0)
    ci_high[valid] = np.clip((center + radius) / denom, 0.0, 1.0)
    return ci_low, ci_high


def _resolve_attack_categories(attack_categories, categories=None):
    """
    Determine ordered non-Normal attack categories dynamically while
    preserving canonical ordering for NSL-KDD and UNSW-NB15.
    """
    present = set(np.unique(attack_categories)) - {"Normal"}

    if categories is not None:
        normalised_explicit = _normalise_category_names(list(categories))
        ordered = []
        for cat in normalised_explicit:
            if cat != "Normal" and cat not in ordered:
                ordered.append(str(cat))
        if not ordered:
            raise ValueError("categories must contain at least one non-Normal attack family.")
        return ordered

    if not present:
        raise ValueError("attack_categories contains no attack samples.")

    if present.issubset(NSL_KDD_CATEGORIES):
        return list(NSL_KDD_CATEGORIES)

    if present.issubset(UNSW_NB15_CATEGORIES):
        return list(UNSW_NB15_CATEGORIES)

    canonical_order = UNSW_NB15_CATEGORIES + [
        c for c in NSL_KDD_CATEGORIES if c not in UNSW_NB15_CATEGORIES
    ]
    known_present = [c for c in canonical_order if c in present]
    extra_present = sorted(present - set(canonical_order))
    return known_present + extra_present


def _validate_attack_categories_and_predictions(
    attack_categories,
    predictions_by_model,
):
    """Validate and canonicalise attack_categories and model prediction arrays."""
    if not isinstance(predictions_by_model, dict) or not predictions_by_model:
        raise ValueError("predictions_by_model must be a non-empty dictionary.")

    attack_categories = np.asarray(attack_categories)
    if attack_categories.ndim != 1:
        raise ValueError("attack_categories must be one-dimensional.")

    if len(attack_categories) == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    if pd.isna(attack_categories).any():
        raise ValueError("attack_categories contains missing (NaN/None) values.")

    attack_categories = _normalise_category_names(attack_categories)
    invalid_tokens = {"", "nan", "none", "null", "<na>", "na"}
    lower_cats = np.char.lower(attack_categories)
    if np.isin(lower_cats, list(invalid_tokens)).any():
        raise ValueError("attack_categories contains empty or missing values.")

    validated_predictions = {}
    for model_name, predictions in predictions_by_model.items():
        predictions = np.asarray(predictions)

        if predictions.dtype == bool:
            raise ValueError(
                f"{model_name}: predictions must be integer 0/1 labels, not booleans."
            )

        if predictions.ndim != 1:
            raise ValueError(
                f"{model_name}: predictions must be one-dimensional."
            )

        if len(predictions) != len(attack_categories):
            raise ValueError(
                f"{model_name}: prediction length does not match attack_categories."
            )

        if not np.isin(predictions, [0, 1]).all():
            raise ValueError(
                f"{model_name}: predictions must contain only 0 and 1."
            )

        validated_predictions[model_name] = predictions.astype(int)

    return attack_categories, validated_predictions


def _validate_inputs(
    y_true,
    attack_categories,
    predictions_by_model,
    categories=None,
):
    """Validate labels, categories, and model predictions."""
    y_true = np.asarray(y_true)

    if y_true.dtype == bool:
        raise ValueError("y_true must be integer 0/1 labels, not booleans.")

    if y_true.ndim != 1:
        raise ValueError("y_true must be one-dimensional.")

    attack_categories, validated_predictions = (
        _validate_attack_categories_and_predictions(
            attack_categories,
            predictions_by_model,
        )
    )

    if len(y_true) != len(attack_categories):
        raise ValueError(
            "y_true and attack_categories must have equal lengths."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary labels 0 and 1.")

    y_true = y_true.astype(int)

    resolved_categories = _resolve_attack_categories(
        attack_categories,
        categories=categories,
    )

    if categories is not None:
        allowed_categories = {"Normal", *resolved_categories}
        unique_categories = set(np.unique(attack_categories))
        if not unique_categories.issubset(allowed_categories):
            unknown = sorted(unique_categories - allowed_categories)
            raise ValueError(f"Unknown attack categories found: {unknown}")

    if not np.array_equal(
        y_true,
        (attack_categories != "Normal").astype(int),
    ):
        raise ValueError(
            "Binary labels do not match the supplied attack categories."
        )

    return y_true, attack_categories, validated_predictions, resolved_categories


def calculate_attack_category_metrics(
    y_true,
    attack_categories,
    predictions_by_model,
    categories=None,
    confidence_level=0.95,
):
    """
    Calculate attack detection metrics and Wilson score confidence intervals
    for each attack category.

    For each attack family:
        Detection Rate = Detected attacks / Total attacks
        False Negative Rate = Missed attacks / Total attacks
    """
    (
        y_true,
        attack_categories,
        predictions_by_model,
        resolved_categories,
    ) = _validate_inputs(
        y_true,
        attack_categories,
        predictions_by_model,
        categories=categories,
    )

    results = []

    for model_name, predictions in predictions_by_model.items():
        for category in resolved_categories:
            category_mask = attack_categories == category
            total_samples = int(category_mask.sum())

            if total_samples == 0:
                detected = 0
                missed = 0
                detection_rate = np.nan
                false_negative_rate = np.nan
                ci_low = np.nan
                ci_high = np.nan
            else:
                category_predictions = predictions[category_mask]

                detected = int(np.sum(category_predictions == 1))
                missed = int(np.sum(category_predictions == 0))

                detection_rate = detected / total_samples
                false_negative_rate = missed / total_samples
                low_arr, high_arr = _wilson_confidence_interval(
                    [detected],
                    [total_samples],
                    confidence_level=confidence_level,
                )
                ci_low = float(low_arr[0])
                ci_high = float(high_arr[0])

            results.append({
                "Model": model_name,
                "Attack_Category": category,
                "Total_Samples": total_samples,
                "Detected_Attacks": detected,
                "Missed_Attacks": missed,
                "Detection_Rate": detection_rate,
                "Detection_Rate_CI_Lower": ci_low,
                "Detection_Rate_CI_Upper": ci_high,
                "False_Negative_Rate": false_negative_rate,
            })

    return pd.DataFrame(results)


def calculate_normal_traffic_metrics(
    attack_categories,
    predictions_by_model,
    confidence_level=0.95,
):
    """
    Calculate false alarms, normal-traffic rejection rates, and Wilson score
    confidence intervals for normal traffic.

    A false alarm occurs when a normal sample is predicted as attack.
    """
    attack_categories, validated_predictions = (
        _validate_attack_categories_and_predictions(
            attack_categories,
            predictions_by_model,
        )
    )

    normal_mask = attack_categories == "Normal"
    total_normal = int(normal_mask.sum())

    results = []

    for model_name, predictions in validated_predictions.items():
        normal_predictions = predictions[normal_mask]

        false_alarms = int(np.sum(normal_predictions == 1))
        correctly_rejected = int(np.sum(normal_predictions == 0))

        if total_normal > 0:
            false_alarm_rate = false_alarms / total_normal
            normal_rejection_rate = correctly_rejected / total_normal
            low_arr, high_arr = _wilson_confidence_interval(
                [correctly_rejected],
                [total_normal],
                confidence_level=confidence_level,
            )
            ci_low = float(low_arr[0])
            ci_high = float(high_arr[0])
        else:
            false_alarm_rate = np.nan
            normal_rejection_rate = np.nan
            ci_low = np.nan
            ci_high = np.nan

        results.append({
            "Model": model_name,
            "Total_Normal_Samples": total_normal,
            "Correctly_Classified_Normal": correctly_rejected,
            "False_Alarms": false_alarms,
            "False_Alarm_Rate": false_alarm_rate,
            "Normal_Rejection_Rate": normal_rejection_rate,
            "Normal_Rejection_Rate_CI_Lower": ci_low,
            "Normal_Rejection_Rate_CI_Upper": ci_high,
        })

    return pd.DataFrame(results)


def summarize_macro_category_detection(category_results):
    """
    Compute unweighted macro-averaged detection rate across evaluated attack
    categories for each model so rare attack families receive equal weight.
    """
    if not isinstance(category_results, pd.DataFrame):
        raise ValueError(
            f"category_results must be a pandas DataFrame, got {type(category_results).__name__}."
        )

    required_cols = {"Model", "Attack_Category", "Total_Samples", "Detection_Rate"}
    if not required_cols.issubset(category_results.columns):
        missing = sorted(required_cols - set(category_results.columns))
        raise ValueError(f"category_results is missing required columns: {missing}")

    if category_results.empty:
        raise ValueError("category_results cannot be empty.")

    if category_results.duplicated(subset=["Model", "Attack_Category"]).any():
        raise ValueError(
            "category_results contains duplicate (Model, Attack_Category) rows."
        )

    if category_results["Total_Samples"].apply(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("Total_Samples cannot contain boolean values.")

    try:
        samples = pd.to_numeric(category_results["Total_Samples"], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Total_Samples must contain numeric counts.") from exc

    if not np.isfinite(samples).all() or np.any(samples < 0) or np.any(samples != np.floor(samples)):
        raise ValueError("Total_Samples must contain non-negative integer counts.")

    if category_results["Detection_Rate"].apply(lambda x: isinstance(x, (bool, np.bool_))).any():
        raise ValueError("Detection_Rate cannot contain boolean values.")

    try:
        rates_arr = pd.to_numeric(category_results["Detection_Rate"], errors="raise").to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Detection_Rate must contain numeric values or NaN.") from exc

    if np.isinf(rates_arr).any():
        raise ValueError("Detection_Rate cannot contain infinite values.")

    finite_rates = rates_arr[np.isfinite(rates_arr)]
    if np.any((finite_rates < 0.0) | (finite_rates > 1.0)):
        raise ValueError("Detection_Rate values must lie within [0, 1].")

    validated_df = category_results.copy()
    validated_df["Total_Samples"] = samples.astype(int)
    validated_df["Detection_Rate"] = rates_arr

    non_empty = validated_df[validated_df["Total_Samples"] > 0]
    rows = []
    for model_name, grp in non_empty.groupby("Model", sort=False):
        valid_rates = grp["Detection_Rate"].dropna()
        rows.append({
            "Model": model_name,
            "Evaluated_Categories": int(len(valid_rates)),
            "Macro_Detection_Rate": float(valid_rates.mean()) if len(valid_rates) > 0 else np.nan,
            "Min_Category_Detection_Rate": float(valid_rates.min()) if len(valid_rates) > 0 else np.nan,
            "Max_Category_Detection_Rate": float(valid_rates.max()) if len(valid_rates) > 0 else np.nan,
        })

    return pd.DataFrame(rows)


def plot_attack_detection_rates(
    category_results,
    output_dir,
    categories=None,
    dataset_name="dataset",
):
    """Generate a grouped bar chart of category detection rates."""
    if category_results is None or category_results.empty:
        raise ValueError("category_results cannot be empty.")

    prefix = _sanitise_dataset_prefix(dataset_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ordered_categories = (
        list(categories)
        if categories is not None
        else list(category_results["Attack_Category"].drop_duplicates())
    )

    pivot = category_results.pivot(
        index="Attack_Category",
        columns="Model",
        values="Detection_Rate",
    )
    pivot = pivot.reindex(ordered_categories)

    fig_width = max(12, len(ordered_categories) * 1.35)
    rotation = 25 if len(ordered_categories) > 5 else 0
    ha = "right" if rotation > 0 else "center"

    ax = pivot.plot(
        kind="bar",
        figsize=(fig_width, 6),
        width=0.8,
        rot=rotation,
    )
    fig = ax.get_figure()
    try:
        ax.set_title(f"Attack Detection Rate by Category ({dataset_name})")
        ax.set_xlabel("Attack Category")
        ax.set_ylabel("Detection Rate")
        ax.set_ylim(0, 1.05)

        plt.setp(ax.get_xticklabels(), ha=ha)

        ax.legend(
            title="Model",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        output_path = output_dir / f"{prefix}_attack_category_detection_rates.png"
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return output_path


def plot_attack_false_negatives(
    category_results,
    output_dir,
    categories=None,
    dataset_name="dataset",
):
    """Generate a grouped bar chart of missed attacks per category."""
    if category_results is None or category_results.empty:
        raise ValueError("category_results cannot be empty.")

    prefix = _sanitise_dataset_prefix(dataset_name)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ordered_categories = (
        list(categories)
        if categories is not None
        else list(category_results["Attack_Category"].drop_duplicates())
    )

    pivot = category_results.pivot(
        index="Attack_Category",
        columns="Model",
        values="Missed_Attacks",
    )
    pivot = pivot.reindex(ordered_categories)

    fig_width = max(12, len(ordered_categories) * 1.35)
    rotation = 25 if len(ordered_categories) > 5 else 0
    ha = "right" if rotation > 0 else "center"

    ax = pivot.plot(
        kind="bar",
        figsize=(fig_width, 6),
        width=0.8,
        rot=rotation,
    )
    fig = ax.get_figure()
    try:
        ax.set_title(f"False Negatives by Attack Category ({dataset_name})")
        ax.set_xlabel("Attack Category")
        ax.set_ylabel("Number of Missed Attacks")

        plt.setp(ax.get_xticklabels(), ha=ha)

        ax.legend(
            title="Model",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        plt.tight_layout()
        output_path = output_dir / f"{prefix}_attack_category_false_negatives.png"
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return output_path


def analyze_attack_categories(
    y_true,
    attack_categories,
    predictions_by_model,
    report_dir=REPORT_DIR,
    plot_dir=PLOT_DIR,
    categories=None,
    confidence_level=0.95,
    dataset_name="dataset",
):
    """
    Run the complete attack-category analysis across any dataset taxonomy,
    saving dataset-prefixed CSV reports and plots so multi-dataset runs do not
    overwrite one another.
    """
    prefix = _sanitise_dataset_prefix(dataset_name)
    report_dir = Path(report_dir)
    plot_dir = Path(plot_dir)

    report_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    (
        y_true,
        attack_categories,
        predictions_by_model,
        resolved_categories,
    ) = _validate_inputs(
        y_true,
        attack_categories,
        predictions_by_model,
        categories=categories,
    )

    category_results = calculate_attack_category_metrics(
        y_true,
        attack_categories,
        predictions_by_model,
        categories=resolved_categories,
        confidence_level=confidence_level,
    )

    macro_results = summarize_macro_category_detection(category_results)

    normal_results = calculate_normal_traffic_metrics(
        attack_categories,
        predictions_by_model,
        confidence_level=confidence_level,
    )

    category_csv = report_dir / f"{prefix}_attack_category_performance.csv"
    macro_csv = report_dir / f"{prefix}_attack_category_macro_summary.csv"
    normal_csv = report_dir / f"{prefix}_normal_traffic_analysis.csv"

    category_results.to_csv(category_csv, index=False)
    macro_results.to_csv(macro_csv, index=False)
    normal_results.to_csv(normal_csv, index=False)

    detection_plot = plot_attack_detection_rates(
        category_results,
        plot_dir,
        categories=resolved_categories,
        dataset_name=dataset_name,
    )

    false_negative_plot = plot_attack_false_negatives(
        category_results,
        plot_dir,
        categories=resolved_categories,
        dataset_name=dataset_name,
    )

    print("\n" + "=" * 65)
    print(f"ATTACK-CATEGORY ANALYSIS ({dataset_name})")
    print("=" * 65)

    print("\nCategory-wise Detection Performance (with 95% Wilson Score CIs)")
    print("-" * 65)

    print(
        category_results.to_string(
            index=False,
            formatters={
                "Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Detection_Rate_CI_Lower": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Detection_Rate_CI_Upper": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "False_Negative_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
            },
        )
    )

    print("\nMacro-Averaged Category Detection Summary")
    print("-" * 65)

    print(
        macro_results.to_string(
            index=False,
            formatters={
                "Macro_Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Min_Category_Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Max_Category_Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
            },
        )
    )

    print("\nNormal Traffic Analysis")
    print("-" * 65)

    print(
        normal_results.to_string(
            index=False,
            formatters={
                "False_Alarm_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Normal_Rejection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Normal_Rejection_Rate_CI_Lower": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Normal_Rejection_Rate_CI_Upper": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
            },
        )
    )

    print("\nSaved Reports")
    print("-" * 65)
    print(f"Category performance : {category_csv}")
    print(f"Macro summary        : {macro_csv}")
    print(f"Normal traffic       : {normal_csv}")

    print("\nSaved Plots")
    print("-" * 65)
    print(f"Detection rates plot : {detection_plot}")
    print(f"False negatives plot : {false_negative_plot}")

    return category_results, normal_results