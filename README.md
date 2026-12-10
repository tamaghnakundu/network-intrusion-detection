# Calibrated and Explainable Ensembles for Network Intrusion Detection Under Dataset Shift

A modular, leakage-free, and explainable Network Intrusion Detection System (NIDS) evaluation framework that combines probability-calibrated machine learning classifiers through validation-tuned ensemble fusion across the **NSL-KDD** and **UNSW-NB15** benchmark datasets.

The system combines **Random Forest**, **Logistic Regression**, and **XGBoost** via stratified cross-validated sigmoid probability calibration and validation-selected ensemble weighting and thresholding. **SHAP (SHapley Additive exPlanations)** is used to analyze global feature attributions, beeswarm distributions, known-versus-unseen attack shifts, and explanation stability.

---

## Features

- Leakage-free `fit` / `validation` / `test` splitting and strict per-split preprocessing
- Probability-calibrated Random Forest, Logistic Regression, and XGBoost classifiers
- Pairwise ensembles (`RF+LR`, `LR+XGB`, `RF+XGB`), equal-weight ensemble, and validation-weighted ensemble (`RF+LR+XGB`)
- Validation-tuned ensemble weight and decision threshold selection
- Evaluation on NSL-KDD (`KDDTest+`) and UNSW-NB15 (with Backdoor, Shellcode, and Worms withheld from training)
- 95% bootstrap confidence intervals (5,000 iterations), paired bootstrap differences, and Holm-corrected McNemar statistical significance tests ($\alpha = 0.05$)
- 10-bin probability calibration reliability analysis
- 30-repetition batch and single-flow inference latency and throughput benchmarking
- SHAP global feature importance, beeswarm plots, known-vs.-unseen attribution comparison, and stability/convergence validation
- Five-seed variability runs and UNSW-NB15 Time-to-Live (`TTL`) feature ablation (`run_ablations_and_seeds.py`)
- Automated figure generation, error analysis, and structured JSON/CSV reporting

---

## Dataset

This project uses the **NSL-KDD** and **UNSW-NB15** benchmark datasets for binary network intrusion detection.

The raw datasets are **not included** in this repository.

Download the required benchmark files and place them inside the `data/` directory configured in `config.py`:

```text
data/nsl_kdd/KDDTrain+.txt
data/nsl_kdd/KDDTest+.txt
data/unsw_nb15/
```

Dataset partitioning used in the pipeline:

- **NSL-KDD:** `KDDTrain+.txt` (125,973 flows) is stratified into 100,778 fit and 25,195 validation flows across 41 features; `KDDTest+.txt` (22,544 flows) serves as the official test set containing novel attack types absent from training.
- **UNSW-NB15:** Official splits configured with **Backdoor**, **Shellcode**, and **Worms** attack families withheld from the training partition to evaluate unseen-attack generalization.

The system performs binary classification:

- `0` — Normal
- `1` — Attack

---

# Methodology

The evaluation pipeline consists of four major components.

## 1. Leakage-Free Data Preprocessing

The preprocessing pipeline includes:

- Stratifying the training data into disjoint `fit` and `validation` splits
- Handling categorical features and missing values strictly within the `fit` split
- Mapping multi-class labels to binary intrusion targets (`0` = Normal, `1` = Attack)
- Fitting feature scalers (such as standardization for Logistic Regression) exclusively on the `fit` split and applying transformations without refitting to validation and official test sets

---

## 2. Calibrated Machine Learning Models

### Random Forest

A Random Forest classifier (`scikit-learn`) serves as a non-linear tree-ensemble base learner, calibrated via stratified cross-validation with sigmoid (Platt) scaling.

### Logistic Regression

Logistic Regression (`scikit-learn`) provides a complementary linear probability model trained on standardized features and calibrated via stratified cross-validation with sigmoid scaling.

### XGBoost

XGBoost (`xgboost`) provides gradient-boosted decision trees as a third diverse base classifier, calibrated via stratified cross-validation with sigmoid scaling.

---

## 3. Ensemble Fusion & Threshold Selection

The calibrated probability outputs from the base models are combined across pairwise combinations (`RF+LR`, `LR+XGB`, `RF+XGB`), an equal-weight baseline (`Equal-Weight RF+LR+XGB`), and a validation-weighted three-model ensemble (`RF+LR+XGB`).

- Ensemble weights and binary operating thresholds are selected solely on the held-out **validation** split.
- Each official test set (`KDDTest+` and UNSW-NB15 test) is evaluated strictly once using the validation-selected parameters.

---

## 4. Statistical, Calibration & Robustness Evaluation

To evaluate reliability beyond single headline accuracy scores, the pipeline conducts:

- **Uncertainty & Significance Testing:** 5,000-iteration bootstrap confidence intervals, paired bootstrap differences, and Holm-corrected McNemar tests ($\alpha = 0.05$).
- **Calibration & Inference Efficiency:** 10-bin reliability diagrams alongside 30-repetition batch and single-flow latency and throughput benchmarks (preceded by a warm-up pass).
- **Sensitivity & Seed Stability (`run_ablations_and_seeds.py`):** Five-seed variability runs across both datasets and UNSW-NB15 TTL feature ablation (`sttl`, `dttl`, `ct_state_ttl`).

---

# Results

The calibrated individual models and ensembles were evaluated on **NSL-KDD (`KDDTest+`, 22,544 test flows)** and **UNSW-NB15**.

### Key Empirical Findings

- **Probability Fusion vs. Split Variability:** Across both datasets, probability fusion does not consistently outperform strong individual classifiers, and modest point improvements are outweighed by split-to-split variability.
- **Threshold Transfer Failure Under Shift:** Decision thresholds selected on random validation partitions fail to transfer reliably—yielding high precision with missed attacks on NSL-KDD (`KDDTest+`), and high attack recall alongside elevated false alarms on UNSW-NB15.
- **Unseen Attack Detection & TTL Ablation:** Novel test attacks on NSL-KDD remain harder to detect than seen families, whereas withheld UNSW-NB15 attack families (**Backdoor**, **Shellcode**, and **Worms**) remain well detected even after ablating TTL features.
- **Inference Overhead:** Fusing three calibrated models requires approximately 1.6–7× the batch inference time of a single base classifier and roughly 30× the single-flow latency of Logistic Regression or XGBoost.

Tracked summary tables (`*_model_comparison.csv`, `*_bootstrap_confidence_intervals.csv`, `*_statistical_significance.csv`, `*_known_vs_unseen_performance.csv`, `*_reliability_bins.csv`, and `*_inference_latency.csv`) are saved in `results/`.

---

## Error Analysis

Error analysis is used to examine false-positive, false-negative, and attack-category generalization behavior across known and unseen attack families.

Tracked summary reports in `results/` include:

- `*_error_summary.csv` & `*_error_analysis.csv` — Aggregate false-positive and false-negative breakdowns across models and ensembles
- `*_known_vs_unseen_performance.csv` & `*_generalization_gap_summary.csv` — Detection performance separated across seen vs. unseen attack regimes
- `*_attack_category_performance.csv` & `*_individual_attack_performance.csv` — Per-category and per-attack detection rates

---

## Calibration & Reliability

10-bin reliability diagnostics (`*_reliability_bins.csv`) evaluate agreement between predicted attack probabilities and empirical attack frequencies before and after sigmoid probability calibration.

---

# Explainability

The project integrates **SHAP (SHapley Additive exPlanations)** to quantify feature contributions across known and unseen attack traffic and verify attribution stability.

### SHAP Feature Attribution: Known vs. Unseen Attacks

![NSL-KDD SHAP Known vs Unseen Attribution](https://github.com/tamaghnakundu/network-intrusion-detection/blob/main/results/nsl_kdd/figures/nsl_kdd_shap_known_vs_unseen.png)

![UNSW-NB15 SHAP Known vs Unseen Attribution](https://github.com/tamaghnakundu/network-intrusion-detection/blob/main/results/unsw_nb15/figures/unsw_nb15_shap_known_vs_unseen.png)

### SHAP Feature Impact (Beeswarm Plots)

![NSL-KDD SHAP Beeswarm Plot](https://github.com/tamaghnakundu/network-intrusion-detection/blob/main/results/nsl_kdd/figures/nsl_kdd_shap_beeswarm.png)

![UNSW-NB15 SHAP Beeswarm Plot](https://github.com/tamaghnakundu/network-intrusion-detection/blob/main/results/unsw_nb15/figures/unsw_nb15_shap_beeswarm.png)

Tracked validation logs (`*_shap_known_vs_unseen_comparison.csv`, `*_shap_stability_validation.csv`, and `*_shap_convergence_validation.csv`) verify ranking consistency across runs.

---

# Installation

Clone the repository:

```bash
git clone [https://github.com/tamaghnakundu/network-intrusion-detection.git](https://github.com/tamaghnakundu/network-intrusion-detection.git)
cd network-intrusion-detection
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Reference Environment

- **CPU:** 12th Gen Intel(R) Core(TM) i5-12450HX (12 CPU cores)
- **RAM:** 28 GB (27.7 GB usable)
- **OS:** Linux (`x86_64`)
- **Python & Libraries:** Python `3.13.16`, `scikit-learn` `1.8.0`, `NumPy` `2.2.6`, `pandas` `2.3.1`, `XGBoost`, `SHAP`, `Matplotlib`

---

# Usage

After downloading the NSL-KDD and UNSW-NB15 datasets and placing the required files in the `data/` directory, run:

```bash
python main.py
```

The main pipeline:

1. Loads the benchmark datasets and applies stratified `fit` / `validation` / `test` splitting
2. Preprocesses features strictly on the `fit` split
3. Trains Random Forest, Logistic Regression, and XGBoost classifiers
4. Calibrates model probabilities via stratified cross-validated sigmoid scaling
5. Selects ensemble weights and decision thresholds on the validation split
6. Evaluates individual and ensemble models once on the official test sets
7. Computes bootstrap confidence intervals and Holm-corrected McNemar tests
8. Benchmarks batch and single-flow inference latency and throughput
9. Performs known-vs.-unseen error analysis and reliability binning
10. Computes SHAP attributions and stability/convergence checks
11. Saves structured JSON/CSV reports to `results/`

To run the five-seed variability experiments and UNSW-NB15 TTL feature ablation:

```bash
python run_ablations_and_seeds.py
```

---

# Technologies Used

- Python (`3.13.16`)
- `scikit-learn` (`1.8.0`)
- `XGBoost`
- `SHAP`
- `pandas` (`2.3.1`)
- `NumPy` (`2.2.6`)
- `Matplotlib`

---

# Future Improvements

- Evaluation on additional modern network intrusion detection datasets and live packet captures
- Investigation of domain-adaptive threshold calibration methods under covariate and label shift
- Extended multi-seed attribution stability analysis across alternative tree and neural tabular architectures
- Real-time streaming inference evaluation using lightweight packet/flow feature extractors