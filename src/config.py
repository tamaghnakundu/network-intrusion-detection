import os
from pathlib import Path
import numpy as np

# Project directories
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# Active dataset selector: "nsl_kdd" or "unsw_nb15"
# Can also be overridden via terminal: NIDS_DATASET=unsw_nb15 python main.py
SUPPORTED_DATASETS = ("nsl_kdd", "unsw_nb15")
DATASET_NAME = os.getenv("NIDS_DATASET", "unsw_nb15").strip().lower()

if DATASET_NAME not in SUPPORTED_DATASETS:
    raise ValueError(
        f"Unsupported DATASET_NAME='{DATASET_NAME}'. "
        f"Expected one of {SUPPORTED_DATASETS}."
    )

# Dataset-isolated output directories
OUTPUT_DIR = ROOT / "outputs" / DATASET_NAME
PLOT_DIR = OUTPUT_DIR / "plots"
MODEL_DIR = OUTPUT_DIR / "models"
REPORT_DIR = OUTPUT_DIR / "reports"
LOG_DIR = OUTPUT_DIR / "logs"

# NSL-KDD dataset paths
NSL_KDD_TRAIN = DATA_DIR / "KDDTrain+.txt"
NSL_KDD_TEST = DATA_DIR / "KDDTest+.txt"
NSL_KDD_FEATURES = DATA_DIR / "feature_names.txt"

# UNSW-NB15 dataset paths (official pre-partitioned CSVs)
UNSW_NB15_DIR = DATA_DIR / "unsw_nb15"
UNSW_NB15_TRAIN = UNSW_NB15_DIR / "UNSW_NB15_training-set.csv"
UNSW_NB15_TEST = UNSW_NB15_DIR / "UNSW_NB15_testing-set.csv"

# Attack families withheld from UNSW-NB15 training to evaluate zero-day generalization
UNSW_UNSEEN_ATTACKS = ["Backdoor", "Shellcode", "Worms"]

# Active dataset aliases (preserved for backward compatibility)
if DATASET_NAME == "nsl_kdd":
    TRAIN_DATA = NSL_KDD_TRAIN
    TEST_DATA = NSL_KDD_TEST
else:
    TRAIN_DATA = UNSW_NB15_TRAIN
    TEST_DATA = UNSW_NB15_TEST

# Automatically create output directories
for directory in [OUTPUT_DIR, PLOT_DIR, MODEL_DIR, REPORT_DIR, LOG_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_STATE = 42

# Validation configuration
VALIDATION_SIZE = 0.20
CV_FOLDS = 3

# Random Forest
RF_ESTIMATORS = 500

# Logistic Regression
LR_MAX_ITER = 5000

# SHAP explainability
SHAP_SAMPLE_SIZE = 300

# Ensemble weight optimization
WEIGHT_GRID = [round(x, 1) for x in np.arange(0.0, 1.01, 0.1)]

# Classification threshold optimization
THRESHOLD_GRID = np.round(np.arange(0.10, 0.91, 0.02), 2)

# Statistical evaluation, calibration, and latency benchmarking
BOOTSTRAP_ITERATIONS = 5000
BOOTSTRAP_CI_LEVEL = 0.95
BOOTSTRAP_BATCH_SIZE = 10
CALIBRATION_N_BINS = 10
LATENCY_REPETITIONS = 30
SIGNIFICANCE_ALPHA = 0.05