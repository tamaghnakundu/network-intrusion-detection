"""
Evaluation utilities for the Network Intrusion Detection System.

Provides binary classification metrics, probability calibration metrics
(Brier score, log loss, Expected Calibration Error, Maximum Calibration Error,
and reliability diagram bins), classification reports, confusion matrices,
prediction exports, statistical significance testing (McNemar's test with Holm
correction), stratified and paired bootstrap confidence intervals (including
calibration CIs for Brier score, log loss, and ECE), and separated amortised
batch / single-sample inference latency benchmarking.

Class definitions:
    0 = Normal
    1 = Attack
"""

import hashlib
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2, rankdata

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
)

import src.config as _cfg

REPORT_DIR = getattr(_cfg, "REPORTS_DIR", getattr(_cfg, "REPORT_DIR", None))
DEFAULT_BOOTSTRAP_ITERATIONS = getattr(_cfg, "BOOTSTRAP_ITERATIONS", 5000)
DEFAULT_BOOTSTRAP_CI_LEVEL = getattr(_cfg, "BOOTSTRAP_CI_LEVEL", 0.95)
DEFAULT_BOOTSTRAP_BATCH_SIZE = getattr(_cfg, "BOOTSTRAP_BATCH_SIZE", 10)
DEFAULT_CALIBRATION_BINS = getattr(_cfg, "CALIBRATION_N_BINS", 10)
DEFAULT_LATENCY_REPETITIONS = getattr(_cfg, "LATENCY_REPETITIONS", 30)

_SAFE_FILENAME_REGISTRY = {}


def _is_bool(value):
    """Return True if value is a Python or NumPy boolean."""
    return isinstance(value, (bool, np.bool_))


def _validate_positive_int(value, name):
    """Validate that value is a positive integer and not a boolean."""
    if _is_bool(value) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(
            f"{name} must be a positive integer (booleans are not allowed), got {value!r}."
        )
    return int(value)


def _validate_confidence_level(confidence_level):
    """Validate that confidence_level is a finite scalar strictly in (0, 1)."""
    if (
        _is_bool(confidence_level)
        or not isinstance(confidence_level, (float, int, np.floating, np.integer))
        or not np.isfinite(confidence_level)
        or confidence_level <= 0.0
        or confidence_level >= 1.0
    ):
        raise ValueError(
            f"confidence_level must lie strictly in (0, 1), got {confidence_level!r}."
        )
    return float(confidence_level)


def _validate_alpha(alpha):
    """Validate that significance level alpha is a finite scalar strictly in (0, 1)."""
    if (
        _is_bool(alpha)
        or not isinstance(alpha, (float, int, np.floating, np.integer))
        or not np.isfinite(alpha)
        or alpha <= 0.0
        or alpha >= 1.0
    ):
        raise ValueError(
            f"alpha must lie strictly in (0, 1), got {alpha!r}."
        )
    return float(alpha)


def _validate_random_state(random_state):
    """
    Validate random_state and resolve it into a concrete integer seed so
    paired bootstrap calls share identical resampled indices.
    """
    if _is_bool(random_state):
        raise ValueError("random_state cannot be a boolean.")

    if random_state is None:
        return int(np.random.SeedSequence().entropy % (2**63 - 1))

    if isinstance(random_state, (int, np.integer)):
        if random_state < 0:
            raise ValueError(
                f"random_state must be a non-negative integer, got {random_state!r}."
            )
        return int(random_state)

    if isinstance(random_state, np.random.Generator):
        return int(random_state.integers(0, 2**63 - 1))

    if isinstance(random_state, np.random.RandomState):
        return int(random_state.randint(0, 2**31 - 1))

    raise ValueError(
        "random_state must be None, a non-negative integer, "
        f"np.random.Generator, or np.random.RandomState, got {type(random_state).__name__}."
    )


def _validate_binary_labels(y_true, y_pred=None):
    """Validate binary labels and optional matching prediction array lengths."""
    y_true = np.asarray(y_true)

    if y_true.ndim != 1:
        raise ValueError("y_true must be one-dimensional.")

    if len(y_true) == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only 0 and 1.")

    y_true_int = y_true.astype(int)

    if y_pred is None:
        return y_true_int

    y_pred = np.asarray(y_pred)

    if y_pred.ndim != 1:
        raise ValueError("y_pred must be one-dimensional.")

    if len(y_true_int) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal lengths.")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("y_pred must contain only 0 and 1.")

    return y_true_int, y_pred.astype(int)


def _validate_probabilities(y_prob, expected_length, name="y_prob"):
    """Validate predicted probabilities for the positive class (Attack)."""
    try:
        y_prob = np.asarray(y_prob, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric probabilities.") from exc

    if y_prob.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")

    if len(y_prob) != expected_length:
        raise ValueError(f"{name} and y_true must have equal lengths.")

    if not np.isfinite(y_prob).all():
        raise ValueError(f"{name} contains non-finite values.")

    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise ValueError(f"{name} must contain probabilities between 0 and 1.")

    return y_prob


def _validate_bootstrap_params(
    y_true,
    n_bootstraps,
    confidence_level,
    random_state,
    batch_size=DEFAULT_BOOTSTRAP_BATCH_SIZE,
):
    """
    Validate stratified bootstrap parameters, batch_size, random_state, and ensure
    both binary classes (0 and 1) are present in y_true.
    """
    n_boot = _validate_positive_int(n_bootstraps, "n_bootstraps")
    ci_level = _validate_confidence_level(confidence_level)
    seed = _validate_random_state(random_state)
    chunk_size = _validate_positive_int(batch_size, "batch_size")

    unique_classes = set(np.unique(y_true).tolist())
    if unique_classes != {0, 1}:
        raise ValueError(
            "Stratified bootstrap requires both binary classes (0 and 1) in y_true, "
            f"got {sorted(unique_classes)}."
        )

    return n_boot, ci_level, seed, chunk_size


def _safe_filename(model_name, registry=None):
    """
    Convert a model name into a deterministic, order-independent filename slug
    by always appending an 8-character SHA-256 hash of the original `model_name`.
    """
    reg = _SAFE_FILENAME_REGISTRY if registry is None else registry
    raw_name = str(model_name)

    base = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        raw_name.strip().lower(),
    ).strip("_")
    base = base or "model"

    digest = hashlib.sha256(raw_name.encode("utf-8")).hexdigest()[:8]
    candidate = f"{base}_{digest}"
    counter = 1
    while candidate in reg and reg[candidate] != raw_name:
        candidate = f"{base}_{digest}_{counter}"
        counter += 1

    reg[candidate] = raw_name
    return candidate


def format_p_value(p_value):
    """Format p-values for reporting, displaying extremely small values as '< 0.001'."""
    if p_value is None or not np.isfinite(p_value):
        return "N/A"
    if p_value < 0.001:
        return "< 0.001"
    return f"{float(p_value):.4f}"


def compute_calibration_diagnostics(y_true, y_prob, n_bins=DEFAULT_CALIBRATION_BINS):
    """
    Compute probability calibration metrics and reliability diagram bins.

    Binning procedure:
        Partitions [0.0, 1.0] into `n_bins` equal-width intervals
        [0, 1/M), [1/M, 2/M), ..., [(M-1)/M, 1.0] (left-closed, right-open
        except the final bin which includes 1.0). Expected Calibration Error (ECE)
        is the sample-weighted average of |acc(B_m) - conf(B_m)| across non-empty
        bins, and Maximum Calibration Error (MCE) is the worst-case bin gap.
    """
    y_true = _validate_binary_labels(y_true)
    y_prob = _validate_probabilities(y_prob, len(y_true))
    n_bins = _validate_positive_int(n_bins, "n_bins")
    if n_bins < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}.")

    brier = float(brier_score_loss(y_true, y_prob))
    eps = 1e-15
    y_prob_clipped = np.clip(y_prob, eps, 1.0 - eps)
    logloss = float(log_loss(y_true, y_prob_clipped, labels=[0, 1]))

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    n_total = len(y_true)
    bins_records = []

    for b in range(n_bins):
        low = float(bin_edges[b])
        high = float(bin_edges[b + 1])
        if b < n_bins - 1:
            mask = (y_prob >= low) & (y_prob < high)
        else:
            mask = (y_prob >= low) & (y_prob <= high)

        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(y_prob[mask]))
            emp_freq = float(np.mean(y_true[mask]))
            abs_gap = abs(emp_freq - mean_conf)
            ece += (count / n_total) * abs_gap
            mce = max(mce, abs_gap)
        else:
            mean_conf = np.nan
            emp_freq = np.nan
            abs_gap = np.nan

        bins_records.append(
            {
                "bin_index": b,
                "bin_lower": low,
                "bin_upper": high,
                "count": count,
                "fraction_of_samples": count / n_total,
                "mean_predicted_prob": mean_conf,
                "empirical_positive_rate": emp_freq,
                "abs_calibration_error": abs_gap,
            }
        )

    return {
        "brier_score": brier,
        "log_loss": logloss,
        "ece": float(ece),
        "mce": float(mce),
        "n_bins": int(n_bins),
        "reliability_bins": pd.DataFrame(bins_records),
    }


def evaluate_model(
    model_name,
    y_true,
    y_pred,
    y_prob=None,
    save_report=True,
    n_calibration_bins=DEFAULT_CALIBRATION_BINS,
):
    """
    Evaluate a binary classification model across thresholded, ranking,
    and probability-calibration metrics (Brier score, log loss, ECE, MCE).
    """
    y_true, y_pred = _validate_binary_labels(y_true, y_pred)

    accuracy = accuracy_score(y_true, y_pred)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    false_positive_rate = fp / (fp + tn) if (fp + tn) > 0 else np.nan
    false_negative_rate = fn / (fn + tp) if (fn + tp) > 0 else np.nan
    mcc = matthews_corrcoef(y_true, y_pred)

    roc_auc = None
    average_precision = None
    brier_score = None
    logloss = None
    ece = None
    mce = None

    if y_prob is not None:
        y_prob = _validate_probabilities(y_prob, len(y_true))

        if len(np.unique(y_true)) == 2:
            roc_auc = roc_auc_score(y_true, y_prob)
            average_precision = average_precision_score(y_true, y_prob)

        cal_diag = compute_calibration_diagnostics(
            y_true,
            y_prob,
            n_bins=n_calibration_bins,
        )
        brier_score = cal_diag["brier_score"]
        logloss = cal_diag["log_loss"]
        ece = cal_diag["ece"]
        mce = cal_diag["mce"]

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Normal", "Attack"],
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(specificity),
        "false_positive_rate": float(false_positive_rate),
        "false_negative_rate": float(false_negative_rate),
        "mcc": float(mcc),
        "roc_auc": float(roc_auc) if roc_auc is not None else None,
        "average_precision": float(average_precision) if average_precision is not None else None,
        "brier_score": float(brier_score) if brier_score is not None else None,
        "log_loss": float(logloss) if logloss is not None else None,
        "ece": float(ece) if ece is not None else None,
        "mce": float(mce) if mce is not None else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    print("\n" + "=" * 65)
    print(str(model_name).upper())
    print("=" * 65)

    for name in [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "false_positive_rate",
        "false_negative_rate",
        "mcc",
        "roc_auc",
        "average_precision",
        "brier_score",
        "log_loss",
        "ece",
        "mce",
    ]:
        value = metrics[name]
        display_name = name.replace("_", " ").title()
        if value is None or pd.isna(value):
            print(f"{display_name:<25}: N/A")
        else:
            print(f"{display_name:<25}: {value:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    print("\nClassification Report\n")
    print(report)

    if save_report:
        if REPORT_DIR is None:
            raise RuntimeError("REPORT_DIR is not configured; cannot save evaluation report.")

        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = _safe_filename(model_name)
        report_path = REPORT_DIR / f"{safe_name}_report.txt"

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(f"Model: {model_name}\n\n")
            file.write("Evaluation Metrics\n")
            file.write("-" * 40 + "\n")
            for name, value in metrics.items():
                if value is None or pd.isna(value):
                    file.write(f"{name}: N/A\n")
                elif isinstance(value, (float, np.floating)):
                    file.write(f"{name}: {value:.6f}\n")
                else:
                    file.write(f"{name}: {value}\n")
            file.write("\nConfusion Matrix\n")
            file.write(str(cm))
            file.write("\n\nClassification Report\n")
            file.write(report)

        if y_prob is not None:
            cal_diag["reliability_bins"].to_csv(
                REPORT_DIR / f"{safe_name}_reliability_bins.csv",
                index=False,
            )

    return metrics


def save_predictions(
    filename,
    y_true,
    y_pred,
    y_prob=None,
    overwrite=False,
):
    """
    Save actual labels, predictions, and optional attack probabilities.

    Validates that `filename` is a plain basename (rejecting '..' and directory
    separators), checks that `REPORT_DIR` is configured, requires `overwrite`
    to be an explicit boolean, and prevents accidental overwriting unless
    `overwrite=True`.
    """
    if not _is_bool(overwrite):
        raise ValueError(
            f"overwrite must be a Python or NumPy boolean, got {overwrite!r}."
        )

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("filename must be a non-empty string.")

    if (
        ".." in filename
        or "/" in filename
        or "\\" in filename
        or Path(filename).name != filename
    ):
        raise ValueError(
            f"Unsafe filename '{filename}': must be a plain filename without "
            "directory separators or '..' path components."
        )

    if REPORT_DIR is None:
        raise RuntimeError("REPORT_DIR is not configured; cannot save predictions.")

    y_true, y_pred = _validate_binary_labels(y_true, y_pred)

    data = {
        "Actual": y_true,
        "Prediction": y_pred,
    }

    if y_prob is not None:
        y_prob = _validate_probabilities(y_prob, len(y_true))
        data["Attack_Probability"] = y_prob

    df = pd.DataFrame(data)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORT_DIR / filename

    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing prediction file '{output_path}'. "
            "Pass overwrite=True to replace it explicitly."
        )

    df.to_csv(output_path, index=False)
    print(f"Predictions saved to: {output_path}")
    return output_path


def mcnemar_significance_test(
    y_true,
    y_pred_a,
    y_pred_b,
    name_a="Model A",
    name_b="Model B",
    alpha=0.05,
):
    """
    Perform McNemar's paired test to determine whether two classifiers
    have statistically significant differences in error rates.

    Uses the exact binomial test when discordant pairs < 25 (`statistic` is
    set to None since no chi-square statistic is computed), and Edwards'
    continuity-corrected chi-square statistic otherwise. Significance is
    evaluated via `p_value <= alpha`.
    """
    alpha = _validate_alpha(alpha)
    y_true, y_pred_a = _validate_binary_labels(y_true, y_pred_a)
    _, y_pred_b = _validate_binary_labels(y_true, y_pred_b)

    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true

    # n01: A wrong, B right | n10: A right, B wrong
    n01 = int(np.sum((~correct_a) & correct_b))
    n10 = int(np.sum(correct_a & (~correct_b)))
    discordant = n01 + n10

    if discordant == 0:
        statistic = None
        statistic_type = "exact_binomial_no_chi2_statistic"
        p_value = 1.0
        method = "exact_binomial"
    elif discordant < 25:
        statistic = None
        statistic_type = "exact_binomial_no_chi2_statistic"
        p_value = float(binomtest(min(n01, n10), discordant, p=0.5).pvalue)
        method = "exact_binomial"
    else:
        statistic = float(max(abs(n01 - n10) - 1, 0) ** 2 / discordant)
        statistic_type = "chi2_continuity_corrected"
        p_value = float(chi2.sf(statistic, df=1))
        method = "chi2_continuity_corrected"

    return {
        "model_a": name_a,
        "model_b": name_b,
        "n_a_wrong_b_right": n01,
        "n_a_right_b_wrong": n10,
        "discordant_pairs": discordant,
        "method": method,
        "statistic_type": statistic_type,
        "statistic": statistic,
        "p_value": p_value,
        "p_value_formatted": format_p_value(p_value),
        "significant_at_alpha": bool(p_value <= alpha),
    }


def apply_holm_correction(mcnemar_results, alpha=0.05):
    """
    Apply step-down Holm-Bonferroni correction across a sequence of McNemar
    result dictionaries, validating `alpha` and every input `p_value`.
    Significance after adjustment is evaluated via `p_value_holm <= alpha`.
    """
    alpha = _validate_alpha(alpha)

    if isinstance(mcnemar_results, (str, bytes)) or not hasattr(mcnemar_results, "__iter__"):
        raise ValueError("mcnemar_results must be an iterable of result dictionaries.")

    raw_list = list(mcnemar_results)
    if not raw_list:
        return []

    results = []
    for idx, item in enumerate(raw_list):
        if not isinstance(item, dict):
            raise ValueError(
                f"Element {idx} in mcnemar_results must be a dict, got {type(item).__name__}."
            )
        if "p_value" not in item:
            raise ValueError(f"Element {idx} in mcnemar_results is missing 'p_value'.")

        p_val = item["p_value"]
        if (
            _is_bool(p_val)
            or not isinstance(p_val, (float, int, np.floating, np.integer))
            or not np.isfinite(p_val)
            or p_val < 0.0
            or p_val > 1.0
        ):
            raise ValueError(
                f"Invalid p_value at index {idx}: must be finite in [0, 1], got {p_val!r}."
            )

        copy_item = dict(item)
        copy_item["p_value"] = float(p_val)
        results.append(copy_item)

    m = len(results)
    order = np.argsort([r["p_value"] for r in results])

    running_max = 0.0
    for rank_idx, orig_idx in enumerate(order):
        mult = m - rank_idx
        adj_p = min(1.0, results[orig_idx]["p_value"] * mult)
        running_max = max(running_max, adj_p)
        results[orig_idx]["p_value_holm"] = float(running_max)
        results[orig_idx]["p_value_holm_formatted"] = format_p_value(running_max)
        results[orig_idx]["significant_holm"] = bool(running_max <= alpha)

    return results


def _compute_stratified_bootstrap_arrays(
    y_true,
    y_pred,
    y_prob=None,
    n_bootstraps=DEFAULT_BOOTSTRAP_ITERATIONS,
    seed=42,
    n_calibration_bins=DEFAULT_CALIBRATION_BINS,
    batch_size=DEFAULT_BOOTSTRAP_BATCH_SIZE,
):
    """
    Compute stratified bootstrap replicate arrays using zero-warning `np.divide`
    confusion-matrix arithmetic, exact Mann-Whitney U rank ROC-AUC, and
    vectorized calibration metrics (Brier score, log loss, and equal-width ECE).

    Chunking & Average Precision Replicate Count:
        Resampling draws are processed in small chunks (`batch_size = 10` by
        default) to keep peak working memory low without altering the bootstrap
        distribution. While thresholded metrics, calibration metrics, and rank
        ROC-AUC run for all `n_bootstraps` replicates, `average_precision`
        requires an O(N log N) sort per replicate and is therefore capped at
        `n_ap_boot = min(n_bootstraps, 1000)`, with the exact actual replicate
        count recorded under `'n_bootstraps'` in the returned summary.
    """
    n_calibration_bins = _validate_positive_int(
        n_calibration_bins, "n_calibration_bins"
    )
    if n_calibration_bins < 2:
        raise ValueError("n_calibration_bins must be >= 2.")

    batch_size = _validate_positive_int(batch_size, "batch_size")

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos = len(pos_idx)
    n_neg = len(neg_idx)
    n_total = n_pos + n_neg

    scores = {
        "accuracy": np.empty(n_bootstraps, dtype=np.float64),
        "balanced_accuracy": np.empty(n_bootstraps, dtype=np.float64),
        "f1": np.empty(n_bootstraps, dtype=np.float64),
        "mcc": np.empty(n_bootstraps, dtype=np.float64),
    }
    if y_prob is not None:
        scores["brier_score"] = np.empty(n_bootstraps, dtype=np.float64)
        scores["log_loss"] = np.empty(n_bootstraps, dtype=np.float64)
        scores["ece"] = np.empty(n_bootstraps, dtype=np.float64)
        scores["roc_auc"] = np.empty(n_bootstraps, dtype=np.float64)
        n_ap_boot = min(n_bootstraps, 1000)
        scores["average_precision"] = np.empty(n_ap_boot, dtype=np.float64)
        yt_ap = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
        bin_edges = np.linspace(0.0, 1.0, n_calibration_bins + 1)

    eps = 1e-15
    for start in range(0, n_bootstraps, batch_size):
        end = min(start + batch_size, n_bootstraps)
        b = end - start

        p_draw = pos_idx[rng.integers(0, n_pos, size=(b, n_pos))]
        n_draw = neg_idx[rng.integers(0, n_neg, size=(b, n_neg))]

        tp = y_pred[p_draw].sum(axis=1).astype(np.float64)
        fn = float(n_pos) - tp
        fp = y_pred[n_draw].sum(axis=1).astype(np.float64)
        tn = float(n_neg) - fp

        acc = (tp + tn) / float(n_total)

        tp_fp = tp + fp
        tp_fn = tp + fn
        tn_fp = tn + fp
        tn_fn = tn + fn

        prec = np.divide(
            tp,
            tp_fp,
            out=np.zeros_like(tp, dtype=np.float64),
            where=tp_fp > 0.0,
        )
        rec = np.divide(
            tp,
            tp_fn,
            out=np.zeros_like(tp, dtype=np.float64),
            where=tp_fn > 0.0,
        )
        spec = np.divide(
            tn,
            tn_fp,
            out=np.zeros_like(tn, dtype=np.float64),
            where=tn_fp > 0.0,
        )
        prec_plus_rec = prec + rec
        f1 = np.divide(
            2.0 * prec * rec,
            prec_plus_rec,
            out=np.zeros_like(prec, dtype=np.float64),
            where=prec_plus_rec > 0.0,
        )
        bal_acc = 0.5 * (rec + spec)

        mcc_denom = np.sqrt(tp_fp * tp_fn * tn_fp * tn_fn)
        mcc = np.divide(
            tp * tn - fp * fn,
            mcc_denom,
            out=np.zeros_like(mcc_denom, dtype=np.float64),
            where=mcc_denom > 0.0,
        )

        scores["accuracy"][start:end] = acc
        scores["balanced_accuracy"][start:end] = bal_acc
        scores["f1"][start:end] = f1
        scores["mcc"][start:end] = mcc

        if y_prob is not None:
            pos_probs = y_prob[p_draw]
            neg_probs = y_prob[n_draw]

            brier = (
                np.sum((pos_probs - 1.0) ** 2, axis=1)
                + np.sum(neg_probs ** 2, axis=1)
            ) / float(n_total)
            scores["brier_score"][start:end] = brier

            pos_clipped = np.clip(pos_probs, eps, 1.0 - eps)
            neg_clipped = np.clip(neg_probs, eps, 1.0 - eps)
            scores["log_loss"][start:end] = -(
                np.sum(np.log(pos_clipped), axis=1)
                + np.sum(np.log(1.0 - neg_clipped), axis=1)
            ) / float(n_total)

            ece_batch = np.zeros(b, dtype=np.float64)
            for bin_i in range(n_calibration_bins):
                low = bin_edges[bin_i]
                high = bin_edges[bin_i + 1]
                if bin_i < n_calibration_bins - 1:
                    p_in = (pos_probs >= low) & (pos_probs < high)
                    n_in = (neg_probs >= low) & (neg_probs < high)
                else:
                    p_in = (pos_probs >= low) & (pos_probs <= high)
                    n_in = (neg_probs >= low) & (neg_probs <= high)

                pos_cnt = np.sum(p_in, axis=1)
                sum_conf = np.sum(np.where(p_in, pos_probs, 0.0), axis=1) + np.sum(
                    np.where(n_in, neg_probs, 0.0), axis=1
                )
                ece_batch += np.abs(pos_cnt - sum_conf) / float(n_total)
            scores["ece"][start:end] = ece_batch

            for local_i in range(b):
                global_i = start + local_i
                combined_probs = np.concatenate([pos_probs[local_i], neg_probs[local_i]])
                ranks = rankdata(combined_probs)
                scores["roc_auc"][global_i] = (
                    np.sum(ranks[:n_pos]) - n_pos * (n_pos + 1) / 2.0
                ) / (n_pos * n_neg)
                if global_i < n_ap_boot:
                    scores["average_precision"][global_i] = average_precision_score(
                        yt_ap,
                        combined_probs,
                    )

    return scores


def bootstrap_confidence_intervals(
    y_true,
    y_pred,
    y_prob=None,
    n_bootstraps=DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level=DEFAULT_BOOTSTRAP_CI_LEVEL,
    random_state=42,
    n_calibration_bins=DEFAULT_CALIBRATION_BINS,
    batch_size=DEFAULT_BOOTSTRAP_BATCH_SIZE,
):
    """
    Compute stratified non-parametric bootstrap confidence intervals for key
    classification and calibration metrics.

    Note: `average_precision` uses `min(n_bootstraps, 1000)` stratified replicates
    for computational tractability; the exact replicate count used for each metric
    is recorded under `'n_bootstraps'`.
    """
    y_true, y_pred = _validate_binary_labels(y_true, y_pred)
    n_boot, ci_level, seed, chunk_size = _validate_bootstrap_params(
        y_true=y_true,
        n_bootstraps=n_bootstraps,
        confidence_level=confidence_level,
        random_state=random_state,
        batch_size=batch_size,
    )

    if y_prob is not None:
        y_prob = _validate_probabilities(y_prob, len(y_true))

    alpha = (1.0 - ci_level) / 2.0
    scores = _compute_stratified_bootstrap_arrays(
        y_true=y_true,
        y_pred=y_pred,
        y_prob=y_prob,
        n_bootstraps=n_boot,
        seed=seed,
        n_calibration_bins=n_calibration_bins,
        batch_size=chunk_size,
    )

    summary = {}
    for metric_name, arr in scores.items():
        summary[metric_name] = {
            "mean": float(np.mean(arr)),
            "ci_lower": float(np.quantile(arr, alpha)),
            "ci_upper": float(np.quantile(arr, 1.0 - alpha)),
            "n_bootstraps": int(len(arr)),
        }

    return summary


def paired_bootstrap_confidence_intervals(
    y_true,
    y_pred_a,
    y_pred_b,
    y_prob_a=None,
    y_prob_b=None,
    name_a="Model A",
    name_b="Model B",
    n_bootstraps=DEFAULT_BOOTSTRAP_ITERATIONS,
    confidence_level=DEFAULT_BOOTSTRAP_CI_LEVEL,
    random_state=42,
    n_calibration_bins=DEFAULT_CALIBRATION_BINS,
    batch_size=DEFAULT_BOOTSTRAP_BATCH_SIZE,
):
    """
    Compute paired stratified bootstrap confidence intervals for metric differences
    (Metric_A - Metric_B) using identical stratified resampled test indices.

    Both `y_prob_a` and `y_prob_b` must be provided together or both omitted.
    """
    if (y_prob_a is None) != (y_prob_b is None):
        raise ValueError(
            "Both y_prob_a and y_prob_b must be provided together, or both must be None."
        )

    y_true, y_pred_a = _validate_binary_labels(y_true, y_pred_a)
    _, y_pred_b = _validate_binary_labels(y_true, y_pred_b)
    n_boot, ci_level, seed, chunk_size = _validate_bootstrap_params(
        y_true=y_true,
        n_bootstraps=n_bootstraps,
        confidence_level=confidence_level,
        random_state=random_state,
        batch_size=batch_size,
    )

    use_probs = (y_prob_a is not None) and (y_prob_b is not None)
    if use_probs:
        y_prob_a = _validate_probabilities(y_prob_a, len(y_true), name="y_prob_a")
        y_prob_b = _validate_probabilities(y_prob_b, len(y_true), name="y_prob_b")

    scores_a = _compute_stratified_bootstrap_arrays(
        y_true=y_true,
        y_pred=y_pred_a,
        y_prob=y_prob_a if use_probs else None,
        n_bootstraps=n_boot,
        seed=seed,
        n_calibration_bins=n_calibration_bins,
        batch_size=chunk_size,
    )
    scores_b = _compute_stratified_bootstrap_arrays(
        y_true=y_true,
        y_pred=y_pred_b,
        y_prob=y_prob_b if use_probs else None,
        n_bootstraps=n_boot,
        seed=seed,
        n_calibration_bins=n_calibration_bins,
        batch_size=chunk_size,
    )

    alpha = (1.0 - ci_level) / 2.0
    rows = []

    for metric_name in scores_a.keys():
        diff = scores_a[metric_name] - scores_b[metric_name]
        ci_low = float(np.quantile(diff, alpha))
        ci_high = float(np.quantile(diff, 1.0 - alpha))

        rows.append(
            {
                "model_a": name_a,
                "model_b": name_b,
                "metric": metric_name,
                "mean_diff_a_minus_b": float(np.mean(diff)),
                "ci_lower": ci_low,
                "ci_upper": ci_high,
                "excludes_zero": bool((ci_low > 0.0) or (ci_high < 0.0)),
                "n_bootstraps": int(len(diff)),
            }
        )

    return pd.DataFrame(rows)


def benchmark_inference_latency(
    predict_proba_fn,
    X_test,
    n_repeats=DEFAULT_LATENCY_REPETITIONS,
):
    """
    Measure and clearly distinguish:
      1. Amortised batch inference latency & batch throughput across `n_repeats`
         full-test passes (reporting mean, std, median, and IQR).
      2. Single-sample inference latency across `n_repeats` individual 1-row
         `.iloc[[idx]]` calls (reporting mean, std, median, and IQR in microseconds).
    """
    if not callable(predict_proba_fn):
        raise ValueError("predict_proba_fn must be callable.")

    n_repeats = _validate_positive_int(n_repeats, "n_repeats")

    if X_test is None or not hasattr(X_test, "iloc") or not hasattr(X_test, "__len__"):
        raise ValueError("X_test must be a non-empty indexable table supporting .iloc.")

    n_records = len(X_test)
    if n_records == 0:
        raise ValueError("X_test cannot be empty for latency benchmarking.")

    # Warm-up pass
    _ = predict_proba_fn(X_test.iloc[: min(100, n_records)])

    # 1. Full-batch timing across n_repeats
    batch_durations = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        _ = predict_proba_fn(X_test)
        elapsed = time.perf_counter() - start
        if not np.isfinite(elapsed) or elapsed < 0.0:
            raise RuntimeError(f"Invalid non-finite or negative batch timing: {elapsed}")
        batch_durations.append(elapsed)

    batch_arr = np.asarray(batch_durations, dtype=float)
    if not np.all(np.isfinite(batch_arr)):
        raise RuntimeError("Batch latency timings contain non-finite values.")

    mean_sec = float(np.mean(batch_arr))
    std_sec = float(np.std(batch_arr))
    median_sec = float(np.median(batch_arr))
    iqr_sec = float(np.percentile(batch_arr, 75) - np.percentile(batch_arr, 25))

    # 2. Single-sample timing across n_repeats individual 1-row slices
    rng = np.random.default_rng(42)
    sample_indices = rng.integers(0, n_records, size=n_repeats)
    single_us = []
    for idx in sample_indices:
        row_df = X_test.iloc[[int(idx)]]
        start = time.perf_counter()
        _ = predict_proba_fn(row_df)
        elapsed_us = (time.perf_counter() - start) * 1e6
        if not np.isfinite(elapsed_us) or elapsed_us < 0.0:
            raise RuntimeError(
                f"Invalid non-finite or negative single-sample timing: {elapsed_us}"
            )
        single_us.append(elapsed_us)

    single_arr = np.asarray(single_us, dtype=float)
    if not np.all(np.isfinite(single_arr)):
        raise RuntimeError("Single-sample latency timings contain non-finite values.")

    amortised_mean_us = (mean_sec / n_records) * 1e6
    amortised_median_us = (median_sec / n_records) * 1e6
    amortised_iqr_us = (iqr_sec / n_records) * 1e6
    batch_tp_mean = n_records / mean_sec if mean_sec > 0.0 else np.nan
    batch_tp_median = n_records / median_sec if median_sec > 0.0 else np.nan

    return {
        "n_records": int(n_records),
        "n_repeats": int(n_repeats),
        # Amortised batch timing & throughput metrics
        "batch_time_sec_mean": mean_sec,
        "batch_time_sec_std": std_sec,
        "batch_time_sec_median": median_sec,
        "batch_time_sec_iqr": iqr_sec,
        "amortised_batch_per_sample_us_mean": amortised_mean_us,
        "amortised_batch_per_sample_us_median": amortised_median_us,
        "amortised_batch_per_sample_us_iqr": amortised_iqr_us,
        "batch_throughput_flows_per_sec_mean": batch_tp_mean,
        "batch_throughput_flows_per_sec_median": batch_tp_median,
        # Single-sample (1-row) latency metrics
        "single_sample_latency_us_mean": float(np.mean(single_arr)),
        "single_sample_latency_us_std": float(np.std(single_arr)),
        "single_sample_latency_us_median": float(np.median(single_arr)),
        "single_sample_latency_us_iqr": float(
            np.percentile(single_arr, 75) - np.percentile(single_arr, 25)
        ),
        # Backward-compatible aliases
        "total_time_sec_mean": mean_sec,
        "total_time_sec_std": std_sec,
        "per_sample_us": amortised_mean_us,
        "throughput_flows_per_sec": batch_tp_mean,
    }