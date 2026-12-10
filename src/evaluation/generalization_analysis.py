"""
Generalisation analysis for Network Intrusion Detection (NSL-KDD & UNSW-NB15).

This module compares detection performance on:
1. Known attack types: attack names/families present in the training set.
2. Unseen attack types: attack names/families absent from the training set.
3. Individual attack types.
4. Known/unseen attacks within each broad attack category.

Includes 95% Wilson score confidence intervals on all detection rates, a
known-vs-unseen generalisation gap summary, and dataset-prefixed outputs so
multi-dataset experiments (NSL-KDD and UNSW-NB15) never overwrite one another.
The analysis is descriptive only: it does not train models, tune thresholds,
or modify predictions.
"""

from pathlib import Path
import re
from typing import Dict, Mapping, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm


NSL_KDD_ATTACK_CATEGORIES: Set[str] = {"DOS", "PROBE", "R2L", "U2R"}
UNSW_NB15_ATTACK_CATEGORIES: Set[str] = {
    "GENERIC",
    "EXPLOITS",
    "FUZZERS",
    "DOS",
    "RECONNAISSANCE",
    "ANALYSIS",
    "BACKDOOR",
    "SHELLCODE",
    "WORMS",
}

VALID_ATTACK_CATEGORIES: Set[str] = (
    NSL_KDD_ATTACK_CATEGORIES | UNSW_NB15_ATTACK_CATEGORIES
)


def _normalise_attack_name(value) -> str:
    """Normalise attack labels for reliable train/test membership checks."""
    return str(value).strip().casefold()


def _normalise_category(value) -> str:
    """Normalise category labels while preserving consistent uppercase formatting."""
    return str(value).strip().upper()


def _sanitise_dataset_prefix(dataset_name: str) -> str:
    """Convert a dataset name into a safe, non-empty lowercase filename prefix."""
    if dataset_name is None or isinstance(dataset_name, (bool, np.bool_)):
        raise ValueError(
            f"dataset_name must be a non-empty string, got {dataset_name!r}."
        )
    raw = str(dataset_name).strip()
    if not raw:
        raise ValueError("dataset_name cannot be empty.")
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.lower()).strip("_") or "dataset"


def _wilson_confidence_interval(
    successes: Sequence[int],
    totals: Sequence[int],
    confidence_level: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Wilson score confidence intervals for binomial proportions.

    Returns NaN bounds when `totals == 0` and clips intervals cleanly to [0, 1].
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


def _validate_inputs(
    y_true: Sequence,
    train_attack_labels: Sequence,
    test_attack_labels: Sequence,
    predictions_by_model: Mapping[str, Sequence],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    """Validate labels, attack names, and model predictions."""
    if not isinstance(predictions_by_model, Mapping) or not predictions_by_model:
        raise ValueError(
            "predictions_by_model must contain at least one model."
        )

    y_true_arr = np.asarray(y_true)
    if y_true_arr.dtype == bool:
        raise ValueError("y_true must use integer 0/1 labels, not booleans.")
    y_true = y_true_arr.reshape(-1)

    train_labels = np.asarray(
        train_attack_labels, dtype=object
    ).reshape(-1)

    test_labels = np.asarray(
        test_attack_labels, dtype=object
    ).reshape(-1)

    if len(y_true) == 0:
        raise ValueError("The test arrays are empty.")

    if len(train_labels) == 0:
        raise ValueError("Training attack labels are empty.")

    if len(y_true) != len(test_labels):
        raise ValueError(
            "y_true and test_attack_labels must have the same "
            "number of samples."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "y_true must use binary labels: normal=0 and attack=1."
        )

    y_true = y_true.astype(int)

    for name, labels in (
        ("Training", train_labels),
        ("Test", test_labels),
    ):
        if pd.isna(labels).any():
            raise ValueError(
                f"{name} attack labels contain missing (NaN/None) values."
            )
        normalised = [
            _normalise_attack_name(value)
            for value in labels
        ]

        if any(
            not value or value in {"none", "nan", "null", "<na>", "na"}
            for value in normalised
        ):
            raise ValueError(
                f"{name} attack labels contain missing or empty values."
            )

    test_is_normal = np.array([
        _normalise_attack_name(value) == "normal"
        for value in test_labels
    ])

    expected_labels = (~test_is_normal).astype(int)

    if not np.array_equal(y_true, expected_labels):
        raise ValueError(
            "Binary labels do not match test attack names. "
            "Expected y_true=0 for normal and y_true=1 for attacks. "
            "Check metadata alignment."
        )

    predictions = {}

    for model_name, values in predictions_by_model.items():
        pred_arr = np.asarray(values)
        if pred_arr.dtype == bool:
            raise ValueError(
                f"Predictions for {model_name!r} must use integer 0/1 labels, not booleans."
            )
        pred = pred_arr.reshape(-1)

        if len(pred) != len(y_true):
            raise ValueError(
                f"Predictions for {model_name!r} have {len(pred)} rows; "
                f"expected {len(y_true)}."
            )

        if not np.isin(pred, [0, 1]).all():
            raise ValueError(
                f"Predictions for {model_name!r} must be binary (0 or 1)."
            )

        predictions[str(model_name)] = pred.astype(int)

    return (
        y_true,
        train_labels,
        test_labels,
        predictions,
    )


def _validate_categories(
    y_true: np.ndarray,
    attack_categories: Sequence,
    valid_categories: Optional[Set[str]] = None,
) -> np.ndarray:
    """Validate broad attack categories and their alignment with labels."""
    categories = np.asarray(
        attack_categories, dtype=object
    ).reshape(-1)

    if len(categories) != len(y_true):
        raise ValueError(
            "attack_categories and y_true must have the same "
            "number of samples."
        )

    if pd.isna(categories).any():
        raise ValueError(
            "Attack categories contain missing (NaN/None) values."
        )

    normalised_categories = np.array([
        _normalise_category(value)
        for value in categories
    ], dtype=object)

    if any(
        not value or value in {"NONE", "NAN", "NULL", "<NA>", "NA"}
        for value in normalised_categories
    ):
        raise ValueError(
            "Attack categories contain missing or empty values."
        )

    is_attack = y_true == 1

    allowed_attack_cats = (
        {_normalise_category(c) for c in valid_categories}
        if valid_categories is not None
        else VALID_ATTACK_CATEGORIES
    )

    invalid_attack_categories = (
        set(normalised_categories[is_attack])
        - allowed_attack_cats
    )

    if invalid_attack_categories:
        raise ValueError(
            "Invalid attack categories found: "
            f"{sorted(invalid_attack_categories)}. "
            f"Expected one of {sorted(allowed_attack_cats)}."
        )

    if not np.all(
        normalised_categories[~is_attack] == "NORMAL"
    ):
        raise ValueError(
            "Normal samples must have the category 'Normal'."
        )

    return normalised_categories


def _attack_detection_row(
    model_name: str,
    group_name: str,
    attack_mask: np.ndarray,
    y_pred: np.ndarray,
    confidence_level: float = 0.95,
) -> dict:
    """Calculate detection rate, 95% Wilson score CI, and FNR for an attack-only subset."""
    support = int(attack_mask.sum())

    detected = int(
        ((y_pred == 1) & attack_mask).sum()
    )

    missed = support - detected

    if support > 0:
        detection_rate = detected / support
        false_negative_rate = missed / support
        low_arr, high_arr = _wilson_confidence_interval(
            [detected],
            [support],
            confidence_level=confidence_level,
        )
        ci_low = float(low_arr[0])
        ci_high = float(high_arr[0])
    else:
        detection_rate = np.nan
        false_negative_rate = np.nan
        ci_low = np.nan
        ci_high = np.nan

    return {
        "Model": model_name,
        "Attack_Group": group_name,
        "Attack_Support": support,
        "Detected": detected,
        "Missed": missed,
        "Detection_Rate": detection_rate,
        "Detection_Rate_CI_Lower": ci_low,
        "Detection_Rate_CI_Upper": ci_high,
        "False_Negative_Rate": false_negative_rate,
    }


def _summarize_generalization_gap(known_unseen_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize Known vs Unseen detection rates and the generalisation gap per model."""
    rows = []
    for model_name, grp in known_unseen_df.groupby("Model", sort=False):
        by_group = grp.set_index("Attack_Group")
        known_row = by_group.loc["Known"] if "Known" in by_group.index else None
        unseen_row = by_group.loc["Unseen"] if "Unseen" in by_group.index else None

        known_dr = float(known_row["Detection_Rate"]) if known_row is not None else np.nan
        unseen_dr = float(unseen_row["Detection_Rate"]) if unseen_row is not None else np.nan
        gap = (
            known_dr - unseen_dr
            if np.isfinite(known_dr) and np.isfinite(unseen_dr)
            else np.nan
        )

        rows.append({
            "Model": model_name,
            "Known_Support": int(known_row["Attack_Support"]) if known_row is not None else 0,
            "Known_Detection_Rate": known_dr,
            "Unseen_Support": int(unseen_row["Attack_Support"]) if unseen_row is not None else 0,
            "Unseen_Detection_Rate": unseen_dr,
            "Generalisation_Gap_Known_Minus_Unseen": gap,
        })

    return pd.DataFrame(rows)


def analyze_generalization(
    y_true: Sequence,
    train_attack_labels: Sequence,
    test_attack_labels: Sequence,
    attack_categories: Sequence,
    predictions_by_model: Mapping[str, Sequence],
    output_dir: str = "outputs",
    valid_categories: Optional[Set[str]] = None,
    confidence_level: float = 0.95,
    dataset_name: str = "dataset",
    report_dir: Optional[Path] = None,
    plot_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate dataset-prefixed known/unseen, per-attack, and category-level
    generalisation reports across NSL-KDD and UNSW-NB15.
    """
    prefix = _sanitise_dataset_prefix(dataset_name)

    (
        y_true,
        train_labels,
        test_labels,
        predictions,
    ) = _validate_inputs(
        y_true,
        train_attack_labels,
        test_attack_labels,
        predictions_by_model,
    )

    categories = _validate_categories(
        y_true,
        attack_categories,
        valid_categories=valid_categories,
    )

    train_attack_names = {
        _normalise_attack_name(name)
        for name in train_labels
        if _normalise_attack_name(name) != "normal"
    }

    test_attack_names = np.array([
        _normalise_attack_name(name)
        for name in test_labels
    ], dtype=object)

    is_attack = y_true == 1

    known_mask = (
        is_attack
        & np.isin(test_attack_names, list(train_attack_names))
    )

    unseen_mask = (
        is_attack
        & ~np.isin(test_attack_names, list(train_attack_names))
    )

    if not np.array_equal(
        known_mask | unseen_mask,
        is_attack,
    ):
        raise RuntimeError(
            "Known/unseen masks do not cover all attack samples."
        )

    if np.any(known_mask & unseen_mask):
        raise RuntimeError(
            "Known and unseen attack groups overlap."
        )

    known_rows = []
    individual_rows = []
    category_rows = []

    unique_test_attacks = sorted(set(test_attack_names[is_attack]))
    category_names = sorted(set(categories[is_attack]))

    for model_name, y_pred in predictions.items():
        known_rows.append(
            _attack_detection_row(
                model_name,
                "Known",
                known_mask,
                y_pred,
                confidence_level=confidence_level,
            )
        )

        known_rows.append(
            _attack_detection_row(
                model_name,
                "Unseen",
                unseen_mask,
                y_pred,
                confidence_level=confidence_level,
            )
        )

        for attack_name in unique_test_attacks:
            attack_mask = (
                is_attack
                & (test_attack_names == attack_name)
            )

            row = _attack_detection_row(
                model_name,
                attack_name,
                attack_mask,
                y_pred,
                confidence_level=confidence_level,
            )

            row["Seen_in_Training"] = (
                attack_name in train_attack_names
            )

            individual_rows.append(row)

        for category_name in category_names:
            category_mask = (
                is_attack
                & (categories == category_name)
            )

            for familiarity, familiarity_mask in (
                ("Known", known_mask),
                ("Unseen", unseen_mask),
            ):
                combined_mask = (
                    category_mask & familiarity_mask
                )

                category_rows.append(
                    _attack_detection_row(
                        model_name,
                        f"{category_name} - {familiarity}",
                        combined_mask,
                        y_pred,
                        confidence_level=confidence_level,
                    )
                )

    known_unseen_df = pd.DataFrame(known_rows)
    gap_summary_df = _summarize_generalization_gap(known_unseen_df)
    individual_attack_df = pd.DataFrame(individual_rows)
    category_generalization_df = pd.DataFrame(category_rows)

    output_path = Path(output_dir)
    reports_dir = Path(report_dir) if report_dir is not None else (output_path / "reports")
    plots_dir = Path(plot_dir) if plot_dir is not None else (output_path / "plots")

    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    known_unseen_csv = reports_dir / f"{prefix}_known_vs_unseen_performance.csv"
    gap_summary_csv = reports_dir / f"{prefix}_generalization_gap_summary.csv"
    individual_csv = reports_dir / f"{prefix}_individual_attack_performance.csv"
    category_gen_csv = reports_dir / f"{prefix}_category_generalization_performance.csv"

    known_unseen_df.to_csv(known_unseen_csv, index=False)
    gap_summary_df.to_csv(gap_summary_csv, index=False)
    individual_attack_df.to_csv(individual_csv, index=False)
    category_generalization_df.to_csv(category_gen_csv, index=False)

    known_plot = _plot_known_vs_unseen(
        known_unseen_df,
        plots_dir,
        dataset_name=dataset_name,
    )

    individual_plot = _plot_individual_attack_detection(
        individual_attack_df,
        plots_dir,
        dataset_name=dataset_name,
    )

    print("\n" + "=" * 65)
    print(f"GENERALISATION ANALYSIS ({dataset_name})")
    print("=" * 65)

    print(
        f"\nKnown attack samples:  {int(known_mask.sum()):,}"
    )

    print(
        f"Unseen attack samples: {int(unseen_mask.sum()):,}"
    )

    print(
        "Unique unseen attack types: "
        f"{len(set(test_attack_names[unseen_mask]))}"
    )

    print(
        "Unique known attack types: "
        f"{len(set(test_attack_names[known_mask]))}"
    )

    if int(unseen_mask.sum()) == 0:
        print(
            "Note: All test attack labels appear in the training label set "
            "(e.g., family-level labels in UNSW-NB15); unseen-attack metrics are N/A."
        )

    print("\nKnown vs Unseen Detection Performance (with 95% Wilson Score CIs)")
    print("-" * 65)

    print(
        known_unseen_df.to_string(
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

    print("\nGeneralisation Gap Summary (Known - Unseen)")
    print("-" * 65)

    print(
        gap_summary_df.to_string(
            index=False,
            formatters={
                "Known_Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Unseen_Detection_Rate": lambda x: (
                    f"{x:.4f}" if pd.notna(x) else "N/A"
                ),
                "Generalisation_Gap_Known_Minus_Unseen": lambda x: (
                    f"{x:+.4f}" if pd.notna(x) else "N/A"
                ),
            },
        )
    )

    unseen_names = sorted(
        set(test_attack_names[unseen_mask])
    )

    if unseen_names:
        print("\nUnseen attack types:")
        print(", ".join(unseen_names))

    print("\nReports saved to:")
    print(f"  Known vs unseen      : {known_unseen_csv}")
    print(f"  Generalisation gap   : {gap_summary_csv}")
    print(f"  Individual attacks   : {individual_csv}")
    print(f"  Category breakdown   : {category_gen_csv}")

    print("\nPlots saved to:")
    print(f"  Known vs unseen plot : {known_plot}")
    if individual_plot is not None:
        print(f"  Individual plot      : {individual_plot}")

    return (
        known_unseen_df,
        individual_attack_df,
        category_generalization_df,
    )


def _plot_known_vs_unseen(
    df: pd.DataFrame,
    plots_dir: Path,
    dataset_name: str = "dataset",
) -> Optional[Path]:
    """Plot attack detection rates for known and unseen attack samples."""
    if df is None or df.empty:
        return None

    prefix = _sanitise_dataset_prefix(dataset_name)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(
        index="Model",
        columns="Attack_Group",
        values="Detection_Rate",
    )

    ax = pivot.reindex(
        columns=["Known", "Unseen"]
    ).plot(
        kind="bar",
        figsize=(10, 6),
        ylim=(0, 1.05),
        width=0.8,
        rot=35,
    )
    fig = ax.get_figure()
    try:
        ax.set_title(
            f"Detection Rate: Known vs Unseen Attack Types ({dataset_name})"
        )
        ax.set_xlabel("Model")
        ax.set_ylabel("Attack Detection Rate")

        plt.setp(ax.get_xticklabels(), ha="right")

        ax.legend(title="Attack Group")
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()
        output_path = plots_dir / f"{prefix}_known_vs_unseen_detection.png"
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return output_path


def _plot_individual_attack_detection(
    df: pd.DataFrame,
    plots_dir: Path,
    dataset_name: str = "dataset",
) -> Optional[Path]:
    """Plot per-attack detection rate, with one series per model."""
    if df is None or df.empty:
        return None

    prefix = _sanitise_dataset_prefix(dataset_name)
    plots_dir = Path(plots_dir)
    plots_dir.mkdir(parents=True, exist_ok=True)

    pivot = df.pivot(
        index="Attack_Group",
        columns="Model",
        values="Detection_Rate",
    ).sort_index()

    width = max(
        12,
        min(22, 0.45 * len(pivot.index) + 6),
    )

    ax = pivot.plot(
        kind="bar",
        figsize=(width, 6),
        ylim=(0, 1.05),
        width=0.8,
        rot=65,
    )
    fig = ax.get_figure()
    try:
        ax.set_title(
            f"Detection Rate by Individual Attack Type ({dataset_name})"
        )
        ax.set_xlabel("Attack Type")
        ax.set_ylabel("Attack Detection Rate")

        plt.setp(ax.get_xticklabels(), ha="right")

        ax.legend(
            title="Model",
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()
        output_path = plots_dir / f"{prefix}_individual_attack_detection.png"
        fig.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight",
        )
    finally:
        plt.close(fig)

    return output_path


if __name__ == "__main__":
    raise SystemExit(
        "Import analyze_generalization() from main.py and pass the "
        "aligned labels, metadata, and predictions."
    )