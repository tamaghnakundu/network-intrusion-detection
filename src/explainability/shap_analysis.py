"""
SHAP Explainability Module for Network Intrusion Detection.

Computes probability-space SHAP explanations directly on calibrated
classifiers and weighted probability ensembles using a categorical-preserving
independent background masker, with built-in masker validation, independent
prediction parity verification, evaluation-budget convergence testing,
and multi-seed attribution stability analysis.

Background and Perturbation Assumptions:
- Explanations are estimated via SHAP's model-agnostic permutation
      explainer paired with `CategoricalPreservingMasker` (subclassing
      `shap.maskers.Masker`), using a reproducible subsample of training
      records (`background_size`) as the reference baseline distribution.
- Feature absence is simulated by marginalizing over empirical background
      values (interventional / off-manifold feature replacement) rather than
      conditional distributions. Correlated network flow features are
      perturbed independently.
- Categorical features (`protocol_type`, `service`, `flag`, `proto`, `state`)
      are preserved as discrete Python strings (`object` dtype) while genuine
      missing values (`pd.isna`) are retained as `np.nan`—never converted into
      literal `"nan"` or `"None"` strings or ordinal integers—so each model's
      fitted `SimpleImputer` and `OneHotEncoder` handle missing and unseen
      values identically to raw data.
- Attributions are computed in calibrated probability space
      P(Attack | x) in [0, 1] and verified against an independent ensemble
      inference pass on untouched input DataFrames.
"""

from itertools import combinations
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import shap

import src.config as _cfg
from src.config import (
    PLOT_DIR,
    REPORT_DIR,
    SHAP_SAMPLE_SIZE,
    RANDOM_STATE,
)

DEFAULT_DATASET_NAME = getattr(_cfg, "DATASET_NAME", "dataset")


def _sanitise_dataset_prefix(dataset_name):
    """Convert a dataset name into a safe, non-empty lowercase filename prefix."""
    raw = str(dataset_name).strip() if dataset_name is not None else ""
    if not raw:
        return "dataset"
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.lower()).strip("_") or "dataset"


class CategoricalPreservingMasker(shap.maskers.Masker):
    """
    Pure-NumPy independent background masker that preserves discrete string
    categories and genuine missing values (np.nan) without ordinal encoding
    and disables SHAP's delta-masking path so boolean feature masks are always
    passed directly.
    """

    def __init__(self, data_df, max_samples=25, cat_cols=None):
        super().__init__()
        if len(data_df) > max_samples:
            data_df = data_df.iloc[:max_samples]
        self.feature_names = list(data_df.columns)
        self.data = data_df.to_numpy(dtype=object)
        self.clustering = None
        self.output_names = None
        # Must be a boolean attribute (not a method) so SHAP's MaskedModel
        # uses full boolean masks instead of delta indices with noop_code=2147483647.
        self.supports_delta_masking = False

        self.cat_cols = set(cat_cols or [])
        self.cat_indices = [
            i for i, col in enumerate(self.feature_names) if col in self.cat_cols
        ]
        self.num_indices = [
            i for i, col in enumerate(self.feature_names) if col not in self.cat_cols
        ]

        # Precompute static background columns so invariants() avoids per-call Series overhead
        self._num_bg_cols = {
            idx: pd.to_numeric(pd.Series(self.data[:, idx]), errors="coerce").to_numpy(dtype=float)
            for idx in self.num_indices
        }
        self._cat_bg_na = {}
        self._cat_bg_str = {}
        for idx in self.cat_indices:
            bg_col = self.data[:, idx]
            is_na = pd.isna(bg_col)
            str_col = np.empty(len(bg_col), dtype=object)
            str_col[~is_na] = bg_col[~is_na].astype(str)
            self._cat_bg_na[idx] = is_na
            self._cat_bg_str[idx] = str_col

    def shape(self, x):
        return self.data.shape

    def invariants(self, x):
        """
        Compute boolean invariance matrix (n_background, n_features) comparing
        background rows against foreground sample `x` using exact string/NaN
        equality for categorical columns and `np.isclose` for numeric columns.
        """
        x_arr = np.asarray(x, dtype=object).reshape(-1)
        inv = np.zeros(self.data.shape, dtype=bool)

        for idx in self.cat_indices:
            x_val = x_arr[idx]
            is_na = self._cat_bg_na[idx]
            if pd.isna(x_val):
                inv[:, idx] = is_na
            else:
                non_na = ~is_na
                matches = np.zeros(len(is_na), dtype=bool)
                matches[non_na] = self._cat_bg_str[idx][non_na] == str(x_val)
                inv[:, idx] = matches

        for idx in self.num_indices:
            bg_col = self._num_bg_cols[idx]
            x_val = float(x_arr[idx]) if not pd.isna(x_arr[idx]) else np.nan
            if np.isnan(x_val):
                inv[:, idx] = np.isnan(bg_col)
            else:
                inv[:, idx] = np.isclose(bg_col, x_val, rtol=1e-7, atol=1e-7, equal_nan=True)

        return inv

    def __call__(self, mask, x):
        x_arr = np.asarray(x, dtype=object).reshape(-1)
        n_features = self.data.shape[1]
        mask_arr = np.asarray(mask)

        if mask_arr.dtype == bool:
            bool_mask = mask_arr.reshape(-1)
        else:
            bool_mask = np.zeros(n_features, dtype=bool)
            valid_idx = mask_arr[(mask_arr >= 0) & (mask_arr < n_features)]
            bool_mask[valid_idx] = True

        return (np.where(bool_mask, x_arr, self.data),)


class SHAPExplainer:
    """
    Categorical-preserving, probability-space SHAP explainer for calibrated
    classifiers and weighted probability ensembles.
    """

    def __init__(
        self,
        model,
        X_train=None,
        weights=None,
        background_size=25,
        max_evals=500,
        random_state=RANDOM_STATE,
        dataset_name=DEFAULT_DATASET_NAME,
    ):
        if X_train is None or not isinstance(X_train, pd.DataFrame) or len(X_train) == 0:
            raise ValueError(
                "X_train must be a non-empty pandas.DataFrame to construct the SHAP background reference."
            )

        if background_size <= 0:
            raise ValueError("background_size must be greater than zero.")

        if max_evals <= 0:
            raise ValueError("max_evals must be greater than zero.")

        self.dataset_name = str(dataset_name)
        self.dataset_prefix = _sanitise_dataset_prefix(dataset_name)
        self.feature_names = list(X_train.columns)
        self.dtypes = X_train.dtypes.to_dict()
        self.max_evals = int(max_evals)
        self.random_state = int(random_state)

        # Identify string/categorical columns
        self.cat_cols = [
            col for col in self.feature_names
            if pd.api.types.is_object_dtype(X_train[col])
            or pd.api.types.is_string_dtype(X_train[col])
            or isinstance(X_train[col].dtype, pd.CategoricalDtype)
        ]

        self.X_train = self._prepare_dataframe(X_train)

        # Normalize and validate model collection
        if isinstance(model, dict):
            if len(model) == 0:
                raise ValueError("Model dictionary cannot be empty.")
            self.model_names = list(model.keys())
            self.models = list(model.values())
        elif isinstance(model, (list, tuple)):
            if len(model) == 0:
                raise ValueError("Model sequence cannot be empty.")
            self.model_names = [f"model_{i}" for i in range(len(model))]
            self.models = list(model)
        else:
            if model is None:
                raise ValueError("model cannot be None.")
            self.model_names = ["model"]
            self.models = [model]

        for name, clf in zip(self.model_names, self.models):
            if not hasattr(clf, "predict_proba"):
                raise TypeError(f"Model '{name}' must implement predict_proba.")

        # Validate weights for finiteness, dimensionality, and strictly positive sum
        if weights is None:
            self.weights = np.ones(len(self.models), dtype=float) / len(self.models)
        else:
            try:
                self.weights = np.asarray(weights, dtype=float)
            except (TypeError, ValueError) as exc:
                raise ValueError("weights must be convertible to a numeric array.") from exc

            if self.weights.ndim != 1 or len(self.weights) != len(self.models):
                raise ValueError("weights must be a 1D sequence matching the number of models.")
            if not np.isfinite(self.weights).all():
                raise ValueError("weights must contain only finite values (no NaN or inf).")
            if np.any(self.weights < 0) or np.isclose(self.weights.sum(), 0.0):
                raise ValueError("weights must be non-negative and have a strictly positive sum.")
            self.weights = self.weights / self.weights.sum()

        # Avoid joblib thread-pool thrashing on small SHAP micro-batches
        self._set_inner_n_jobs(1)

        bg_n = min(int(background_size), len(self.X_train))
        self.X_background = (
            self.X_train.sample(n=bg_n, random_state=self.random_state)
            .reset_index(drop=True)
        )

        # Categorical-preserving Independent masker
        self.masker = CategoricalPreservingMasker(
            self.X_background,
            max_samples=bg_n,
            cat_cols=self.cat_cols,
        )
        self.explainer = shap.Explainer(
            self._predict_attack_proba,
            self.masker,
            seed=self.random_state,
        )

        # Run startup validations: masker output/invariants + independent prediction parity
        self.validate_masker_behavior(self.X_background.iloc[: min(3, bg_n)])
        self.verify_prediction_parity(self.X_background)

    def _set_inner_n_jobs(self, n_jobs=1):
        """Avoid joblib thread-pool overhead during repeated SHAP micro-batches."""
        for clf in self.models:
            for member in getattr(clf, "calibrated_classifiers_", []):
                est = getattr(member, "estimator", None) or getattr(member, "base_estimator", None)
                if est is not None and hasattr(est, "named_steps"):
                    inner = est.named_steps.get("classifier")
                    if hasattr(inner, "n_jobs"):
                        inner.n_jobs = n_jobs

    def _prepare_dataframe(self, X):
        """
        Normalize DataFrame schema while preserving genuine missing values (np.nan)
        and discrete string categories (`object` dtype) without converting NaNs
        into literal 'nan' or 'None' strings.
        """
        if not isinstance(X, pd.DataFrame):
            df = pd.DataFrame(X, columns=self.feature_names)
        else:
            df = X[self.feature_names].copy()

        for col in self.feature_names:
            if col in self.cat_cols:
                series = df[col].astype(object)
                missing_mask = pd.isna(series)
                cleaned = series.where(missing_mask, series.astype(str))
                cleaned = cleaned.where(~missing_mask, np.nan)
                df[col] = cleaned.astype(object)
            else:
                num_series = pd.to_numeric(df[col], errors="raise")
                target_dtype = self.dtypes[col]
                if pd.isna(num_series).any() and pd.api.types.is_integer_dtype(target_dtype):
                    df[col] = num_series.astype(float)
                else:
                    df[col] = num_series.astype(target_dtype)

        return df

    def _predict_attack_proba(self, X):
        """Prediction callable passed to SHAP."""
        X_df = self._prepare_dataframe(X)
        fused_proba = np.zeros(len(X_df), dtype=float)

        for clf, w in zip(self.models, self.weights):
            if np.isclose(w, 0.0):
                continue
            proba = clf.predict_proba(X_df)
            classes = getattr(clf, "classes_", np.array([0, 1]))
            attack_indices = np.where(classes == 1)[0]
            if len(attack_indices) == 0:
                raise ValueError("Classifier classes_ does not contain positive attack class 1.")
            fused_proba += w * proba[:, int(attack_indices[0])]

        return fused_proba

    def validate_masker_behavior(self, X_sample):
        """
        Explicitly invoke the SHAP masker and `invariants()` on sample rows
        with partial feature masks and verify that:
        1. `invariants()` returns a valid boolean matrix without string subtraction errors.
        2. Categorical columns retain valid string categories or np.nan
           (never numeric codes or literal 'nan' strings).
        3. Numeric columns remain finite numeric types without corruption.
        4. Masked outputs pass cleanly through ensemble inference.
        """
        X_prepared = self._prepare_dataframe(X_sample)
        n_features = len(self.feature_names)

        mask = np.array([i % 2 == 0 for i in range(n_features)], dtype=bool)

        for row_idx in range(len(X_prepared)):
            row_values = X_prepared.iloc[row_idx].to_numpy(dtype=object)

            inv_matrix = self.masker.invariants(row_values)
            if inv_matrix.dtype != bool or inv_matrix.shape[1] != n_features:
                raise ValueError("Masker invariants() returned unexpected shape or dtype.")

            masked_output = self.masker(mask, row_values)
            masked_batch = masked_output[0] if isinstance(masked_output, tuple) else masked_output
            masked_df = self._prepare_dataframe(masked_batch)

            for col in self.cat_cols:
                non_null_vals = masked_df[col].dropna()
                if not all(isinstance(v, str) for v in non_null_vals):
                    raise TypeError(
                        f"Masker corrupted categorical column '{col}' into non-string values."
                    )
                if any(v.lower() in {"nan", "none", "<na>"} for v in non_null_vals):
                    raise ValueError(
                        f"Categorical column '{col}' contains literal missing-value string."
                    )

            for col in self.feature_names:
                if col not in self.cat_cols:
                    if not pd.api.types.is_numeric_dtype(masked_df[col]):
                        raise TypeError(
                            f"Masker corrupted numeric column '{col}' dtype to {masked_df[col].dtype}."
                        )

            probs = self._predict_attack_proba(masked_df)
            if probs.shape != (len(masked_df),) or not np.isfinite(probs).all():
                raise ValueError(
                    "Ensemble inference failed or returned non-finite probabilities on masked data."
                )

    def verify_prediction_parity(self, X_raw, rtol=1e-6, atol=1e-6):
        """
        Verify that the SHAP prediction wrapper reproduces the exact ensemble
        probabilities computed by an independent reference pass directly on the
        untouched raw DataFrame and normalized weights.
        """
        if not isinstance(X_raw, pd.DataFrame):
            raise TypeError(
                "X_raw must be an untouched pandas.DataFrame for independent parity verification."
            )

        shap_model_probs = np.asarray(self.explainer.model(X_raw), dtype=float).reshape(-1)

        weight_arr = np.asarray(self.weights, dtype=float)
        weight_arr = weight_arr / np.sum(weight_arr)

        ref_probs = np.zeros(len(X_raw), dtype=float)
        for clf, w in zip(self.models, weight_arr):
            if w == 0.0:
                continue
            raw_proba = clf.predict_proba(X_raw)
            classes = list(getattr(clf, "classes_", [0, 1]))
            pos_col = classes.index(1)
            ref_probs += w * np.asarray(raw_proba[:, pos_col], dtype=float)

        if not np.allclose(shap_model_probs, ref_probs, rtol=rtol, atol=atol):
            max_diff = float(np.max(np.abs(shap_model_probs - ref_probs)))
            raise AssertionError(
                f"SHAP wrapper probabilities diverged from independent ensemble reference "
                f"(max abs diff = {max_diff:.3e})."
            )

    def compute_shap_values(
        self,
        X_test,
        sample_size=100,
        group_label="Test",
        max_evals=None,
    ):
        """Compute probability-space SHAP values on a reproducible subset."""
        if sample_size <= 0:
            raise ValueError("sample_size must be greater than zero.")
        if X_test is None or len(X_test) == 0:
            raise ValueError(f"{group_label} dataset cannot be empty.")

        eval_budget = int(self.max_evals if max_evals is None else max_evals)
        n_available = len(X_test)
        n_samples = min(int(sample_size), n_available, int(SHAP_SAMPLE_SIZE))

        X_sample = (
            X_test.sample(n=n_samples, random_state=self.random_state)
            .reset_index(drop=True)
        )

        # Verify parity against untouched sample before masking
        self.verify_prediction_parity(X_sample)
        X_prepared = self._prepare_dataframe(X_sample)

        shap_explanation = self.explainer(X_prepared, max_evals=eval_budget)
        shap_explanation.feature_names = self.feature_names

        # Check local additivity: base_values + sum(shap_values) == f(x)
        expected_probs = np.asarray(self.explainer.model(X_sample), dtype=float).reshape(-1)
        reconstructed_probs = np.asarray(shap_explanation.base_values) + np.sum(
            np.asarray(shap_explanation.values), axis=1
        )
        max_additivity_err = float(np.max(np.abs(expected_probs - reconstructed_probs)))
        if max_additivity_err > 1e-3:
            warnings.warn(
                f"SHAP additivity residual on {group_label} is {max_additivity_err:.3e}.",
                RuntimeWarning,
            )

        print(
            f"  [{group_label}] Explained {n_samples}/{n_available} observations "
            f"(bg={len(self.X_background)}, max_evals={eval_budget}, "
            f"additivity_err={max_additivity_err:.2e})."
        )

        return X_sample, shap_explanation

    def _build_numeric_display_explanation(self, shap_values):
        """
        Create a visualization-only Explanation copy where categorical string
        columns are factorized into float codes strictly for matplotlib color
        mapping in `shap.plots.beeswarm`, leaving SHAP attribution values intact.
        """
        raw_data = shap_values.data
        if isinstance(raw_data, pd.DataFrame):
            df_disp = raw_data.copy()
        else:
            df_disp = pd.DataFrame(raw_data, columns=self.feature_names)

        for col in self.cat_cols:
            if col in df_disp.columns:
                codes, _ = pd.factorize(df_disp[col], use_na_sentinel=True)
                codes = codes.astype(float)
                codes[codes < 0] = np.nan
                df_disp[col] = codes

        return shap.Explanation(
            values=shap_values.values,
            base_values=shap_values.base_values,
            data=df_disp.to_numpy(dtype=float),
            feature_names=self.feature_names,
        )

    def evaluate_convergence(
        self,
        X_test,
        eval_budgets=(250, 500, 1000, 2000),
        sample_size=30,
        top_k=10,
        save=True,
    ):
        """
        Benchmark SHAP attribution convergence across increasing permutation
        evaluation budgets against the highest budget as reference.
        """
        budgets = sorted(int(b) for b in eval_budgets)
        if len(budgets) < 2:
            raise ValueError("Provide at least two evaluation budgets to test convergence.")

        explanations = {}
        for budget in budgets:
            _, exp = self.compute_shap_values(
                X_test,
                sample_size=sample_size,
                group_label=f"Convergence@{budget}",
                max_evals=budget,
            )
            explanations[budget] = exp

        ref_budget = budgets[-1]
        ref_vals = np.asarray(explanations[ref_budget].values)
        ref_mean_abs = np.abs(ref_vals).mean(axis=0)
        ref_top_k = set(np.argsort(ref_mean_abs)[::-1][:top_k])

        rows = []
        for budget in budgets:
            vals = np.asarray(explanations[budget].values)
            mean_abs = np.abs(vals).mean(axis=0)
            top_k_set = set(np.argsort(mean_abs)[::-1][:top_k])

            rho, _ = spearmanr(mean_abs, ref_mean_abs)
            jaccard = len(top_k_set & ref_top_k) / len(top_k_set | ref_top_k)
            mae_vs_ref = float(np.mean(np.abs(vals - ref_vals)))

            rows.append({
                "max_evals": budget,
                "reference_budget": ref_budget,
                "n_observations": len(vals),
                "spearman_rank_corr": float(rho),
                f"top_{top_k}_jaccard": float(jaccard),
                "mean_abs_attribution_diff": mae_vs_ref,
            })

        conv_df = pd.DataFrame(rows)
        if save:
            REPORT_DIR.mkdir(parents=True, exist_ok=True)
            conv_df.to_csv(
                REPORT_DIR / f"{self.dataset_prefix}_shap_convergence_validation.csv",
                index=False,
            )

        return conv_df

    def evaluate_stability(
        self,
        X_test,
        seeds=(42, 100, 2026),
        background_sizes=(25, 50),
        sample_size=30,
        top_k=10,
        save=True,
    ):
        """
        Assess global feature-ranking stability across different background
        subsamples and random seeds using pairwise Spearman rank correlation
        and Top-k Jaccard similarity.
        """
        model_dict = dict(zip(self.model_names, self.models))
        n_obs = min(int(sample_size), len(X_test), int(SHAP_SAMPLE_SIZE))
        X_fixed_eval = (
            X_test.sample(n=n_obs, random_state=self.random_state)
            .reset_index(drop=True)
        )

        configs = []
        for bg_size in background_sizes:
            for seed in seeds:
                temp_explainer = SHAPExplainer(
                    model=model_dict,
                    X_train=self.X_train,
                    weights=self.weights,
                    background_size=bg_size,
                    max_evals=self.max_evals,
                    random_state=seed,
                    dataset_name=self.dataset_name,
                )
                exp = temp_explainer.explainer(
                    temp_explainer._prepare_dataframe(X_fixed_eval),
                    max_evals=self.max_evals,
                )
                mean_abs = np.abs(np.asarray(exp.values)).mean(axis=0)
                top_set = set(np.argsort(mean_abs)[::-1][:top_k])
                configs.append({
                    "label": f"bg={bg_size}_seed={seed}",
                    "background_size": bg_size,
                    "seed": seed,
                    "mean_abs": mean_abs,
                    "top_k_set": top_set,
                })

        pair_rows = []
        for c1, c2 in combinations(configs, 2):
            rho, _ = spearmanr(c1["mean_abs"], c2["mean_abs"])
            jaccard = len(c1["top_k_set"] & c2["top_k_set"]) / len(
                c1["top_k_set"] | c2["top_k_set"]
            )
            pair_rows.append({
                "config_a": c1["label"],
                "config_b": c2["label"],
                "n_observations": n_obs,
                "spearman_rank_corr": float(rho),
                f"top_{top_k}_jaccard": float(jaccard),
            })

        stab_df = pd.DataFrame(pair_rows)
        if save:
            REPORT_DIR.mkdir(parents=True, exist_ok=True)
            stab_df.to_csv(
                REPORT_DIR / f"{self.dataset_prefix}_shap_stability_validation.csv",
                index=False,
            )

        return stab_df

    def _save_plot(self, filename, save=True):
        try:
            if save:
                PLOT_DIR.mkdir(parents=True, exist_ok=True)
                plt.savefig(
                    PLOT_DIR / f"{self.dataset_prefix}_{filename}",
                    dpi=300,
                    bbox_inches="tight",
                )
        finally:
            plt.close("all")

    def summary_bar(self, X_test=None, shap_values=None, filename="shap_bar.png", save=True):
        if shap_values is None:
            _, shap_values = self.compute_shap_values(X_test, group_label="Global Test")
        shap.plots.bar(shap_values, max_display=20, show=False)
        self._save_plot(filename, save=save)

    def beeswarm(self, X_test=None, shap_values=None, filename="shap_beeswarm.png", save=True):
        if shap_values is None:
            _, shap_values = self.compute_shap_values(X_test, group_label="Global Test")
        display_exp = self._build_numeric_display_explanation(shap_values)
        shap.plots.beeswarm(display_exp, max_display=20, show=False)
        self._save_plot(filename, save=save)

    def waterfall(
        self,
        X_test=None,
        shap_values=None,
        sample_index=0,
        filename="shap_waterfall.png",
        save=True,
    ):
        if shap_values is None:
            X_sample, shap_values = self.compute_shap_values(X_test, group_label="Global Test")
            n_avail = len(X_sample)
        else:
            n_avail = len(shap_values)

        if not 0 <= sample_index < n_avail:
            raise IndexError("sample_index is outside the selected SHAP sample.")

        shap.plots.waterfall(
            shap_values[sample_index],
            max_display=20,
            show=False,
        )
        self._save_plot(filename, save=save)

    def compare_known_vs_unseen(
        self,
        X_known_attacks,
        X_unseen_attacks,
        sample_size=100,
        save=True,
    ):
        """
        Compare mean |SHAP| feature importance between known and unseen
        attack subtypes and export both a CSV table and comparison plot.
        Safely handles empty subsets without raising an exception.
        """
        n_known_avail = 0 if X_known_attacks is None else len(X_known_attacks)
        n_unseen_avail = 0 if X_unseen_attacks is None else len(X_unseen_attacks)

        if n_known_avail == 0 or n_unseen_avail == 0:
            warnings.warn(
                f"Skipping Known-vs-Unseen SHAP comparison due to empty subset "
                f"(known={n_known_avail}, unseen={n_unseen_avail}).",
                RuntimeWarning,
            )
            return None

        _, exp_known = self.compute_shap_values(
            X_known_attacks,
            sample_size=sample_size,
            group_label="Known Attacks",
        )
        _, exp_unseen = self.compute_shap_values(
            X_unseen_attacks,
            sample_size=sample_size,
            group_label="Unseen Attacks",
        )

        n_known_explained = len(exp_known)
        n_unseen_explained = len(exp_unseen)

        mean_known = np.abs(exp_known.values).mean(axis=0)
        mean_unseen = np.abs(exp_unseen.values).mean(axis=0)

        comparison_df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap_known": mean_known,
            "mean_abs_shap_unseen": mean_unseen,
            "n_known_explained": n_known_explained,
            "n_known_total": n_known_avail,
            "n_unseen_explained": n_unseen_explained,
            "n_unseen_total": n_unseen_avail,
        })
        comparison_df["rank_known"] = comparison_df["mean_abs_shap_known"].rank(ascending=False)
        comparison_df["rank_unseen"] = comparison_df["mean_abs_shap_unseen"].rank(ascending=False)
        comparison_df["rank_shift"] = comparison_df["rank_known"] - comparison_df["rank_unseen"]
        comparison_df = comparison_df.sort_values("mean_abs_shap_unseen", ascending=False)

        if save:
            REPORT_DIR.mkdir(parents=True, exist_ok=True)
            comparison_df.to_csv(
                REPORT_DIR / f"{self.dataset_prefix}_shap_known_vs_unseen_comparison.csv",
                index=False,
            )

        top = comparison_df.head(15).iloc[::-1]
        y = np.arange(len(top))
        height = 0.38

        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh(
            y - height / 2,
            top["mean_abs_shap_known"],
            height,
            label=f"Known Attacks (n={n_known_explained}/{n_known_avail})",
        )
        ax.barh(
            y + height / 2,
            top["mean_abs_shap_unseen"],
            height,
            label=f"Unseen Attacks (n={n_unseen_explained}/{n_unseen_avail})",
        )
        ax.set_yticks(y)
        ax.set_yticklabels(top["feature"])
        ax.set_xlabel("Mean |SHAP Value| (Attack Probability Impact)")
        ax.set_title(
            f"Ensemble Feature Attribution: Known vs. Unseen Attacks ({self.dataset_name})"
        )
        ax.legend()
        plt.tight_layout()

        self._save_plot("shap_known_vs_unseen.png", save=save)
        return comparison_df

    def generate_all(
        self,
        X_test,
        X_known_attacks=None,
        X_unseen_attacks=None,
        run_validation_diagnostics=True,
    ):
        print(f"\nGenerating probability-space SHAP explanations ({self.dataset_name})...")
        print(
            f"  Assumptions: CategoricalPreservingMasker (n={len(self.X_background)}), "
            f"categorical strings & NaNs preserved, max_evals={self.max_evals}."
        )

        _, shared_shap_values = self.compute_shap_values(X_test, group_label="Global Test")

        self.summary_bar(shap_values=shared_shap_values)
        self.beeswarm(shap_values=shared_shap_values)
        self.waterfall(shap_values=shared_shap_values, sample_index=0)

        if X_known_attacks is not None or X_unseen_attacks is not None:
            df = self.compare_known_vs_unseen(X_known_attacks, X_unseen_attacks)
            if df is not None:
                print("Top 5 features driving unseen attack detection:")
                print(
                    df[
                        [
                            "feature",
                            "mean_abs_shap_known",
                            "mean_abs_shap_unseen",
                            "rank_known",
                            "rank_unseen",
                            "rank_shift",
                        ]
                    ]
                    .head(5)
                    .to_string(index=False)
                )

        if run_validation_diagnostics:
            print("\nRunning SHAP convergence & stability validation...")
            conv_df = self.evaluate_convergence(X_test)
            print("Convergence summary:")
            print(conv_df.to_string(index=False))

            stab_df = self.evaluate_stability(X_test)
            print("Stability summary (mean across background/seed pairs):")
            print(stab_df[["spearman_rank_corr", "top_10_jaccard"]].mean().to_string())

        print(f"SHAP plots and validation reports saved to: {PLOT_DIR} and {REPORT_DIR}")