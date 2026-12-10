import json
import os
import platform
import time

import numpy as np
import pandas as pd
import sklearn

import src.config as _cfg
from src.config import DATASET_NAME, REPORT_DIR

from src.data.loader import load_dataset

from src.models.train import (
    split_training_data,
    train_models,
)

from src.models.ensemble import (
    get_attack_probabilities,
    optimize_ensemble,
    optimize_equal_weight_ensemble,
    predict_ensemble,
    optimize_threshold,
)

from src.evaluation.metrics import (
    evaluate_model,
    save_predictions,
    mcnemar_significance_test,
    apply_holm_correction,
    bootstrap_confidence_intervals,
    paired_bootstrap_confidence_intervals,
    benchmark_inference_latency,
    DEFAULT_BOOTSTRAP_ITERATIONS,
    DEFAULT_BOOTSTRAP_CI_LEVEL,
    DEFAULT_BOOTSTRAP_BATCH_SIZE,
    DEFAULT_CALIBRATION_BINS,
    DEFAULT_LATENCY_REPETITIONS,
)

from src.evaluation.error_analysis import (
    create_error_dataframe,
    save_error_analysis,
)

from src.evaluation.attack_analysis import analyze_attack_categories
from src.evaluation.generalization_analysis import (
    analyze_generalization,
    NSL_KDD_ATTACK_CATEGORIES,
    UNSW_NB15_ATTACK_CATEGORIES,
)
from src.explainability.shap_analysis import SHAPExplainer


PLOT_DIR = getattr(_cfg, "PLOT_DIR", REPORT_DIR.parent / "plots")
BOOTSTRAP_ITERATIONS = getattr(_cfg, "BOOTSTRAP_ITERATIONS", DEFAULT_BOOTSTRAP_ITERATIONS)
BOOTSTRAP_CI_LEVEL = getattr(_cfg, "BOOTSTRAP_CI_LEVEL", DEFAULT_BOOTSTRAP_CI_LEVEL)
BOOTSTRAP_BATCH_SIZE = getattr(_cfg, "BOOTSTRAP_BATCH_SIZE", DEFAULT_BOOTSTRAP_BATCH_SIZE)
CALIBRATION_N_BINS = getattr(_cfg, "CALIBRATION_N_BINS", DEFAULT_CALIBRATION_BINS)
LATENCY_REPETITIONS = getattr(_cfg, "LATENCY_REPETITIONS", DEFAULT_LATENCY_REPETITIONS)
SIGNIFICANCE_ALPHA = getattr(_cfg, "SIGNIFICANCE_ALPHA", 0.05)

DATASET_DISPLAY_NAMES = {
    "nsl_kdd": ("NSL-KDD", "KDDTest+"),
    "unsw_nb15": ("UNSW-NB15", "UNSW-NB15 Test Split"),
}

DATASET_VALID_CATEGORIES = {
    "nsl_kdd": NSL_KDD_ATTACK_CATEGORIES,
    "unsw_nb15": UNSW_NB15_ATTACK_CATEGORIES,
}


def main():
    pipeline_start = time.perf_counter()
    timings_sec = {}

    dataset_key = str(DATASET_NAME).strip().lower()
    dataset_label, test_split_label = DATASET_DISPLAY_NAMES.get(
        dataset_key,
        (DATASET_NAME.upper(), "Test Split"),
    )

    print("=" * 70)
    print(f"NETWORK INTRUSION DETECTION SYSTEM ({dataset_label})")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. LOAD DATASET
    # ---------------------------------------------------------

    print(f"\n[1/9] Loading {dataset_label} dataset...")

    X_train, y_train, X_test, y_test, metadata = load_dataset(
        dataset_name=DATASET_NAME,
        return_metadata=True,
    )

    print(f"Training samples  : {len(X_train)}")
    print(f"Testing samples   : {len(X_test)}")
    print(f"Number of features: {X_train.shape[1]}")

    # ---------------------------------------------------------
    # 2. ATTACK DISTRIBUTION ANALYSIS
    # ---------------------------------------------------------

    print("\n[2/9] Analysing attack distribution...")

    train_labels = (
        metadata["train_attack_labels"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    test_labels = (
        metadata["test_attack_labels"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    train_categories = metadata["train_attack_categories"]
    test_categories = metadata["test_attack_categories"]

    print("\nTraining Category Distribution:")
    print(train_categories.value_counts())

    print("\nTesting Category Distribution:")
    print(test_categories.value_counts())

    train_counts = train_labels.value_counts()
    test_counts = test_labels.value_counts()

    attack_distribution = (
        pd.DataFrame(
            {
                "Train_Samples": train_counts,
                "Test_Samples": test_counts,
            }
        )
        .fillna(0)
        .astype(int)
    )

    attack_distribution["Present_In_Training"] = (
        attack_distribution["Train_Samples"] > 0
    )

    attack_distribution = attack_distribution.sort_values(
        by="Test_Samples",
        ascending=False,
    )

    attack_distribution.to_csv(
        REPORT_DIR / f"{dataset_key}_attack_distribution.csv"
    )

    unseen_attacks = attack_distribution[
        (attack_distribution["Test_Samples"] > 0)
        & (attack_distribution["Train_Samples"] == 0)
    ]

    print("\nUnseen Attack Types:")
    print(unseen_attacks.to_string())

    print(
        f"\nNumber of unseen attack types: "
        f"{len(unseen_attacks)}"
    )

    # ---------------------------------------------------------
    # 3. SPLIT TRAINING DATA
    # ---------------------------------------------------------

    print("\n[3/9] Creating training and validation partitions...")

    X_fit, X_val, y_fit, y_val = split_training_data(
        X_train,
        y_train,
    )

    print(f"Model training samples: {len(X_fit)}")
    print(f"Validation samples    : {len(X_val)}")

    # ---------------------------------------------------------
    # 4. TRAIN MODELS
    # ---------------------------------------------------------

    print("\n[4/9] Training calibrated models...")
    t0 = time.perf_counter()

    calibrated_rf, calibrated_lr, calibrated_xgb = train_models(
        X_fit,
        y_fit,
    )

    timings_sec["model_training"] = float(time.perf_counter() - t0)

    models = {
        "rf": calibrated_rf,
        "lr": calibrated_lr,
        "xgb": calibrated_xgb,
    }

    print(
        f"Model training completed in {timings_sec['model_training']:.2f}s."
    )

    # ---------------------------------------------------------
    # 5. OPTIMISE INDIVIDUAL MODEL THRESHOLDS
    # ---------------------------------------------------------

    print("\n[5/9] Optimising individual model thresholds...")
    t0 = time.perf_counter()

    individual_parameters = {}
    val_probabilities = {}

    for model_name, model in models.items():
        probabilities = get_attack_probabilities(
            model,
            X_val,
        )
        val_probabilities[model_name] = probabilities

        parameters = optimize_threshold(
            y_val,
            probabilities,
        )

        individual_parameters[model_name] = parameters

        print(
            f"{model_name.upper()} threshold: "
            f"{parameters['threshold']:.3f}"
        )

    # ---------------------------------------------------------
    # 6. OPTIMISE ENSEMBLES & EQUAL-WEIGHT ABLATION BASELINE
    # ---------------------------------------------------------

    print("\n[6/9] Optimising ensemble configurations...")

    ensemble_configurations = {
        "RF_LR": ["rf", "lr"],
        "RF_XGB": ["rf", "xgb"],
        "LR_XGB": ["lr", "xgb"],
        "RF_LR_XGB": ["rf", "lr", "xgb"],
    }

    ensemble_parameters = {}
    ensemble_validation_results = {}

    for ensemble_name, model_names in ensemble_configurations.items():
        print(f"\nOptimising {ensemble_name}...")

        selected_models = {
            name: models[name]
            for name in model_names
        }
        selected_val_probs = {
            name: val_probabilities[name]
            for name in model_names
        }

        parameters = optimize_ensemble(
            models=selected_models,
            X_val=X_val,
            y_val=y_val,
            probabilities_by_model=selected_val_probs,
        )

        ensemble_parameters[ensemble_name] = parameters

        ensemble_validation_results[ensemble_name] = {
            "validation_mcc": parameters["validation_mcc"],
            "validation_f1": parameters["validation_f1"],
            "validation_recall": parameters["validation_recall"],
        }

        print("Selected weights:", parameters["weights"])
        print(
            f"Selected threshold: "
            f"{parameters['threshold']:.3f}"
        )
        print(
            f"Validation MCC: "
            f"{parameters['validation_mcc']:.4f}"
        )

    # Select the best weighted ensemble using validation results only.
    best_ensemble_name = max(
        ensemble_validation_results,
        key=lambda name: (
            ensemble_validation_results[name]["validation_mcc"],
            ensemble_validation_results[name]["validation_f1"],
            ensemble_validation_results[name]["validation_recall"],
        ),
    )

    print("\nBest ensemble selected using validation data:")
    print(best_ensemble_name)

    # Equal-weight 3-model ensemble ablation baseline (threshold tuned on X_val)
    equal_ensemble_params = optimize_equal_weight_ensemble(
        models=models,
        X_val=X_val,
        y_val=y_val,
        probabilities_by_model=val_probabilities,
    )

    timings_sec["threshold_and_ensemble_optimisation"] = float(
        time.perf_counter() - t0
    )

    # ---------------------------------------------------------
    # SAVE OPTIMISATION PARAMETERS
    # ---------------------------------------------------------

    all_parameters = {
        "dataset": DATASET_NAME,
        "individual_models": individual_parameters,
        "ensembles": ensemble_parameters,
        "equal_weight_rf_lr_xgb": equal_ensemble_params,
        "best_ensemble": best_ensemble_name,
        "validation_results": ensemble_validation_results,
    }

    parameters_path = REPORT_DIR / f"{dataset_key}_optimisation_parameters.json"

    with open(parameters_path, "w", encoding="utf-8") as file:
        json.dump(
            all_parameters,
            file,
            indent=4,
            default=lambda value: (
                value.item()
                if isinstance(value, np.generic)
                else str(value)
            ),
        )

    print(f"\nParameters saved to: {parameters_path}")

    # ---------------------------------------------------------
    # 7. EVALUATE ON UNTOUCHED TEST SET
    # ---------------------------------------------------------

    print(f"\n[7/9] Evaluating models on {test_split_label}...")

    raw_test_probabilities = {}
    predictions_by_model = {}
    probabilities_by_model = {}
    results_by_model = {}

    model_display_names = {
        "rf": "Random Forest",
        "lr": "Logistic Regression",
        "xgb": "XGBoost",
    }

    for model_name, model in models.items():
        probabilities = get_attack_probabilities(
            model,
            X_test,
        )
        raw_test_probabilities[model_name] = probabilities

        threshold = individual_parameters[model_name]["threshold"]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        display_name = model_display_names[model_name]

        probabilities_by_model[display_name] = probabilities
        predictions_by_model[display_name] = predictions

        results_by_model[display_name] = evaluate_model(
            display_name,
            y_test,
            predictions,
            probabilities,
            n_calibration_bins=CALIBRATION_N_BINS,
        )

        save_predictions(
            f"{dataset_key}_{model_name}_predictions.csv",
            y_test,
            predictions,
            probabilities,
            overwrite=True,
        )

    for ensemble_name, model_names in ensemble_configurations.items():
        selected_models = {
            name: models[name]
            for name in model_names
        }
        selected_test_probs = {
            name: raw_test_probabilities[name]
            for name in model_names
        }

        predictions, probabilities = predict_ensemble(
            models=selected_models,
            X=X_test,
            ensemble_parameters=ensemble_parameters[ensemble_name],
            probabilities_by_model=selected_test_probs,
        )

        display_name = f"{ensemble_name} Ensemble"

        predictions_by_model[display_name] = predictions
        probabilities_by_model[display_name] = probabilities

        results_by_model[display_name] = evaluate_model(
            display_name,
            y_test,
            predictions,
            probabilities,
            n_calibration_bins=CALIBRATION_N_BINS,
        )

        save_predictions(
            f"{dataset_key}_{ensemble_name.lower()}_predictions.csv",
            y_test,
            predictions,
            probabilities,
            overwrite=True,
        )

    # Evaluate Equal-Weight RF_LR_XGB ablation baseline on X_test
    equal_display_name = "Equal-Weight RF_LR_XGB"
    eq_preds, eq_probs = predict_ensemble(
        models=models,
        X=X_test,
        ensemble_parameters=equal_ensemble_params,
        probabilities_by_model=raw_test_probabilities,
    )
    predictions_by_model[equal_display_name] = eq_preds
    probabilities_by_model[equal_display_name] = eq_probs
    results_by_model[equal_display_name] = evaluate_model(
        equal_display_name,
        y_test,
        eq_preds,
        eq_probs,
        n_calibration_bins=CALIBRATION_N_BINS,
    )
    save_predictions(
        f"{dataset_key}_equal_weight_rf_lr_xgb_predictions.csv",
        y_test,
        eq_preds,
        eq_probs,
        overwrite=True,
    )

    # ---------------------------------------------------------
    # 8. SAVE MODEL COMPARISON & STATISTICAL BENCHMARKS
    # ---------------------------------------------------------

    print("\n[8/9] Saving model comparison and running statistical benchmarks...")

    comparison_rows = []
    for model_name, results in results_by_model.items():
        comparison_rows.append(
            {
                "Model": model_name,
                **results,
            }
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(
        REPORT_DIR / f"{dataset_key}_model_comparison.csv",
        index=False,
    )

    print("\nFinal Test Performance:")
    print(comparison.to_string(index=False))

    # McNemar paired significance tests + Holm-Bonferroni correction
    best_ensemble_display_name = f"{best_ensemble_name} Ensemble"
    comparator_names = [
        "Random Forest",
        "Logistic Regression",
        "XGBoost",
        equal_display_name,
    ]

    raw_sig_rows = []
    for comp_name in comparator_names:
        raw_sig_rows.append(
            mcnemar_significance_test(
                y_true=y_test,
                y_pred_a=predictions_by_model[best_ensemble_display_name],
                y_pred_b=predictions_by_model[comp_name],
                name_a=best_ensemble_display_name,
                name_b=comp_name,
                alpha=SIGNIFICANCE_ALPHA,
            )
        )

    adjusted_sig_rows = apply_holm_correction(raw_sig_rows, alpha=SIGNIFICANCE_ALPHA)
    sig_df = pd.DataFrame(adjusted_sig_rows)
    sig_df.to_csv(
        REPORT_DIR / f"{dataset_key}_statistical_significance.csv",
        index=False,
    )
    print("\nMcNemar Statistical Significance Tests (Holm-Bonferroni Adjusted):")
    print(sig_df.to_string(index=False))

    # Stratified Bootstrap 95% Confidence Intervals
    print(
        f"\nComputing stratified bootstrap {int(BOOTSTRAP_CI_LEVEL * 100)}% CIs "
        f"(n_bootstraps={BOOTSTRAP_ITERATIONS}, batch_size={BOOTSTRAP_BATCH_SIZE})..."
    )
    t0 = time.perf_counter()

    ci_rows = []
    for display_name, preds in predictions_by_model.items():
        ci = bootstrap_confidence_intervals(
            y_true=y_test,
            y_pred=preds,
            y_prob=probabilities_by_model.get(display_name),
            n_bootstraps=BOOTSTRAP_ITERATIONS,
            confidence_level=BOOTSTRAP_CI_LEVEL,
            random_state=42,
            n_calibration_bins=CALIBRATION_N_BINS,
            batch_size=BOOTSTRAP_BATCH_SIZE,
        )
        row = {"Model": display_name}
        for metric_key, stats_dict in ci.items():
            row[f"{metric_key}_mean"] = stats_dict["mean"]
            row[f"{metric_key}_ci_lower"] = stats_dict["ci_lower"]
            row[f"{metric_key}_ci_upper"] = stats_dict["ci_upper"]
            row[f"{metric_key}_n_bootstraps"] = stats_dict["n_bootstraps"]
        ci_rows.append(row)

    timings_sec["individual_bootstrap_ci"] = float(time.perf_counter() - t0)

    pd.DataFrame(ci_rows).to_csv(
        REPORT_DIR / f"{dataset_key}_bootstrap_confidence_intervals.csv",
        index=False,
    )
    print(
        f"Individual bootstrap CIs saved ({timings_sec['individual_bootstrap_ci']:.2f}s)."
    )

    # Paired Stratified Bootstrap Differences (Selected Ensemble vs Comparators)
    print("\nComputing paired stratified bootstrap metric differences...")
    t0 = time.perf_counter()

    paired_dfs = []
    for comp_name in comparator_names:
        paired_df = paired_bootstrap_confidence_intervals(
            y_true=y_test,
            y_pred_a=predictions_by_model[best_ensemble_display_name],
            y_pred_b=predictions_by_model[comp_name],
            y_prob_a=probabilities_by_model[best_ensemble_display_name],
            y_prob_b=probabilities_by_model[comp_name],
            name_a=best_ensemble_display_name,
            name_b=comp_name,
            n_bootstraps=BOOTSTRAP_ITERATIONS,
            confidence_level=BOOTSTRAP_CI_LEVEL,
            random_state=42,
            n_calibration_bins=CALIBRATION_N_BINS,
            batch_size=BOOTSTRAP_BATCH_SIZE,
        )
        paired_dfs.append(paired_df)

    timings_sec["paired_bootstrap_ci"] = float(time.perf_counter() - t0)

    paired_all_df = pd.concat(paired_dfs, ignore_index=True)
    paired_all_df.to_csv(
        REPORT_DIR / f"{dataset_key}_paired_bootstrap_differences.csv",
        index=False,
    )
    print(
        f"Paired bootstrap differences saved ({timings_sec['paired_bootstrap_ci']:.2f}s):"
    )
    print(paired_all_df.to_string(index=False))

    # Inference Latency Benchmark (Batch Amortised vs Single-Sample, uncached)
    print(
        f"\nBenchmarking inference latency (n_repeats={LATENCY_REPETITIONS})..."
    )
    t0 = time.perf_counter()

    latency_rows = []
    for key, display_name in model_display_names.items():
        lat = benchmark_inference_latency(
            predict_proba_fn=lambda X_in, m=models[key]: get_attack_probabilities(m, X_in),
            X_test=X_test,
            n_repeats=LATENCY_REPETITIONS,
        )
        latency_rows.append({"Model": display_name, **lat})

    best_model_names = ensemble_configurations[best_ensemble_name]
    best_models_dict = {name: models[name] for name in best_model_names}
    best_params = ensemble_parameters[best_ensemble_name]

    ens_lat = benchmark_inference_latency(
        predict_proba_fn=lambda X_in: predict_ensemble(
            models=best_models_dict,
            X=X_in,
            ensemble_parameters=best_params,
        )[1],
        X_test=X_test,
        n_repeats=LATENCY_REPETITIONS,
    )
    latency_rows.append({"Model": best_ensemble_display_name, **ens_lat})

    eq_lat = benchmark_inference_latency(
        predict_proba_fn=lambda X_in: predict_ensemble(
            models=models,
            X=X_in,
            ensemble_parameters=equal_ensemble_params,
        )[1],
        X_test=X_test,
        n_repeats=LATENCY_REPETITIONS,
    )
    latency_rows.append({"Model": equal_display_name, **eq_lat})

    timings_sec["latency_benchmark"] = float(time.perf_counter() - t0)

    latency_df = pd.DataFrame(latency_rows)
    latency_df.to_csv(
        REPORT_DIR / f"{dataset_key}_inference_latency.csv",
        index=False,
    )
    print("\nInference Latency Benchmark:")
    print(latency_df.to_string(index=False))

    # ---------------------------------------------------------
    # ERROR ANALYSIS
    # ---------------------------------------------------------

    error_df = create_error_dataframe(
        X_test=X_test,
        y_test=y_test,
        predictions_by_model=predictions_by_model,
        probabilities_by_model=probabilities_by_model,
    )

    save_error_analysis(
        error_df,
        output_dir=REPORT_DIR,
    )

    print("\nError analysis completed.")

    # ---------------------------------------------------------
    # ATTACK-CATEGORY ANALYSIS
    # ---------------------------------------------------------

    print("\nPerforming attack-category analysis...")

    analyze_attack_categories(
        y_true=y_test,
        attack_categories=test_categories,
        predictions_by_model=predictions_by_model,
        report_dir=REPORT_DIR,
        plot_dir=PLOT_DIR,
        confidence_level=BOOTSTRAP_CI_LEVEL,
        dataset_name=dataset_key,
    )

    print("Attack-category analysis completed.")

    # ---------------------------------------------------------
    # KNOWN-VERSUS-UNSEEN GENERALISATION ANALYSIS
    # ---------------------------------------------------------

    print(
        "\nPerforming known-versus-unseen "
        "generalisation analysis..."
    )

    analyze_generalization(
        y_true=y_test,
        train_attack_labels=metadata["train_attack_labels"],
        test_attack_labels=metadata["test_attack_labels"],
        attack_categories=test_categories,
        predictions_by_model=predictions_by_model,
        output_dir=REPORT_DIR.parent,
        valid_categories=DATASET_VALID_CATEGORIES.get(dataset_key),
        confidence_level=BOOTSTRAP_CI_LEVEL,
        dataset_name=dataset_key,
        report_dir=REPORT_DIR,
        plot_dir=PLOT_DIR,
    )

    print("Generalisation analysis completed.")

    # ---------------------------------------------------------
    # SHAP EXPLAINABILITY (FULL WEIGHTED ENSEMBLE)
    # ---------------------------------------------------------

    print(f"\nGenerating SHAP explanations for {best_ensemble_name}...")
    t0 = time.perf_counter()

    shap_completed = False

    try:
        raw_weights = ensemble_parameters[best_ensemble_name]["weights"]

        if isinstance(raw_weights, dict):
            best_weights = [raw_weights[name] for name in best_model_names]
        else:
            best_weights = list(raw_weights)

        known_train_set = set(train_labels.unique()) - {"normal"}
        is_attack = np.asarray(y_test) == 1
        is_known_attack = is_attack & test_labels.isin(known_train_set).to_numpy()
        is_unseen_attack = is_attack & (~test_labels.isin(known_train_set)).to_numpy()

        X_known_attacks = X_test.loc[is_known_attack]
        X_unseen_attacks = X_test.loc[is_unseen_attack]

        explainer = SHAPExplainer(
            model=best_models_dict,
            X_train=X_fit,
            weights=best_weights,
            dataset_name=dataset_key,
        )

        explainer.generate_all(
            X_test=X_test,
            X_known_attacks=X_known_attacks,
            X_unseen_attacks=X_unseen_attacks,
        )

        shap_completed = True
        print("Ensemble SHAP analysis completed.")

    except Exception as error:
        print(f"SHAP analysis failed: {error}")

        with open(
            REPORT_DIR / f"{dataset_key}_shap_error.log",
            "w",
            encoding="utf-8",
        ) as file:
            file.write(repr(error))

    timings_sec["shap_analysis"] = float(time.perf_counter() - t0)
    timings_sec["total_pipeline"] = float(time.perf_counter() - pipeline_start)

    # ---------------------------------------------------------
    # SAVE EXPERIMENT ENVIRONMENT & RUNTIME LOG
    # ---------------------------------------------------------

    experiment_log = {
        "dataset": dataset_key,
        "dataset_display": dataset_label,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
        },
        "dataset_dimensions": {
            "n_train_total": int(len(X_train)),
            "n_fit": int(len(X_fit)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "n_features": int(X_train.shape[1]),
        },
        "evaluation_configuration": {
            "bootstrap_iterations": int(BOOTSTRAP_ITERATIONS),
            "bootstrap_ci_level": float(BOOTSTRAP_CI_LEVEL),
            "bootstrap_batch_size": int(BOOTSTRAP_BATCH_SIZE),
            "calibration_n_bins": int(CALIBRATION_N_BINS),
            "latency_repetitions": int(LATENCY_REPETITIONS),
            "significance_alpha": float(SIGNIFICANCE_ALPHA),
        },
        "measured_runtimes_sec": timings_sec,
    }

    with open(
        REPORT_DIR / f"{dataset_key}_experiment_log.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(experiment_log, file, indent=4)

    # ---------------------------------------------------------
    # 9. FINAL SUMMARY
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print(f"EXPERIMENT COMPLETED ({dataset_label})")
    print("=" * 70)

    print("\nBest ensemble selected using validation data:")
    print(best_ensemble_name)

    print("\nValidation metrics:")
    print(ensemble_validation_results[best_ensemble_name])

    print("\nTest metrics for selected ensemble:")
    print(results_by_model[best_ensemble_display_name])

    print(
        "\nSHAP analysis status:",
        "Completed" if shap_completed else "Failed",
    )

    print(f"Total elapsed time  : {timings_sec['total_pipeline']:.2f}s")
    print(f"Reports saved in    : {REPORT_DIR}")
    print("\nDone!")


if __name__ == "__main__":
    main()