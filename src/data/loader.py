"""
Multi-Dataset Loader for Network Intrusion Detection System.

Supports:
1. NSL-KDD (41 features; DoS, Probe, R2L, U2R categories)
2. UNSW-NB15 (42 flow features; Generic, Exploits, Fuzzers, DoS,
       Reconnaissance, Analysis, Backdoor, Shellcode, Worms categories)

Binary classes:
    0 = Normal
    1 = Attack
"""

import numpy as np
import pandas as pd

from src.config import (
    DATASET_NAME,
    NSL_KDD_TRAIN,
    NSL_KDD_TEST,
    UNSW_NB15_TRAIN,
    UNSW_NB15_TEST,
    UNSW_UNSEEN_ATTACKS,
)


# ---------------------------------------------------------
# NSL-KDD Schema & Category Mapping
# ---------------------------------------------------------

NSL_KDD_FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

# Backward-compatible alias
FEATURE_COLUMNS = NSL_KDD_FEATURE_COLUMNS

LABEL_COLUMN = "label"
DIFFICULTY_COLUMN = "difficulty"

ALL_COLUMNS = (
    NSL_KDD_FEATURE_COLUMNS
    + [LABEL_COLUMN, DIFFICULTY_COLUMN]
)

ATTACK_CATEGORY_MAPPING = {
    # Denial of Service (DoS)
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "apache2": "DoS",
    "udpstorm": "DoS",
    "processtable": "DoS",
    "mailbomb": "DoS",
    "worm": "DoS",

    # Probe
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "satan": "Probe",
    "mscan": "Probe",
    "saint": "Probe",

    # Remote to Local (R2L)
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "snmpguess": "R2L",
    "snmpgetattack": "R2L",
    "httptunnel": "R2L",
    "sendmail": "R2L",
    "named": "R2L",

    # User to Root (U2R)
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
    "ps": "U2R",
}


# ---------------------------------------------------------
# UNSW-NB15 Schema & Category Normalization
# ---------------------------------------------------------

UNSW_CATEGORICAL_COLUMNS = ["proto", "service", "state"]
UNSW_NON_FEATURE_COLUMNS = ["id", "attack_cat", "label"]

UNSW_CANONICAL_CATEGORIES = {
    "normal": "Normal",
    "generic": "Generic",
    "exploits": "Exploits",
    "fuzzers": "Fuzzers",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "shellcode": "Shellcode",
    "worms": "Worms",
}


def _clean_categorical_series(series):
    """
    Strip and lowercase string categories while preserving genuine missing
    values as `np.nan` rather than turning them into literal `'nan'` strings.
    """
    obj = series.astype(object)
    is_missing = pd.isna(obj)
    cleaned = obj.where(is_missing, obj.astype(str).str.strip().str.lower())
    cleaned = cleaned.where(~(cleaned.isin({"", "nan", "none", "null", "<na>"})), np.nan)
    return cleaned.astype(object)


def _align_feature_dtypes(X_train, X_test, cat_cols):
    """Ensure train and test feature DataFrames have identical columns and dtypes."""
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Train and test feature column names or order do not match.")

    cat_set = set(cat_cols)
    for col in X_train.columns:
        if col in cat_set:
            X_train[col] = _clean_categorical_series(X_train[col])
            X_test[col] = _clean_categorical_series(X_test[col])
        else:
            X_train[col] = pd.to_numeric(X_train[col], errors="raise")
            X_test[col] = pd.to_numeric(X_test[col], errors="raise")
            if X_train[col].dtype != X_test[col].dtype:
                common_dtype = np.result_type(X_train[col].dtype, X_test[col].dtype)
                X_train[col] = X_train[col].astype(common_dtype)
                X_test[col] = X_test[col].astype(common_dtype)

    return X_train, X_test


# ---------------------------------------------------------
# NSL-KDD Helpers & Loader
# ---------------------------------------------------------

def _load_nsl_kdd_file(file_path):
    """Load and clean a single NSL-KDD split file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(
        file_path,
        header=None,
        names=ALL_COLUMNS,
    )

    for column in ["protocol_type", "service", "flag"]:
        df[column] = _clean_categorical_series(df[column])

    if df[LABEL_COLUMN].isna().any():
        raise ValueError(f"Missing target labels detected in {file_path}.")

    df[LABEL_COLUMN] = (
        df[LABEL_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    return df


def _convert_labels(labels):
    """Convert NSL-KDD text labels into binary classes (0=Normal, 1=Attack)."""
    labels = (
        labels.astype(str)
        .str.strip()
        .str.lower()
    )
    return (labels != "normal").astype(int)


def _convert_attack_categories(labels):
    """Map NSL-KDD attack subtypes into DoS, Probe, R2L, U2R, or Normal."""
    labels = (
        labels.astype(str)
        .str.strip()
        .str.lower()
    )
    categories = labels.map(ATTACK_CATEGORY_MAPPING).fillna("Unknown")
    categories = categories.where(labels != "normal", "Normal")
    unknown_labels = sorted(set(labels[categories == "Unknown"]))
    if unknown_labels:
        raise ValueError(
            f"Unmapped NSL-KDD attack labels found: {unknown_labels}"
        )
    return categories


def load_nsl_kdd(return_metadata=False):
    """Load and prepare NSL-KDD training and testing datasets."""
    train_df = _load_nsl_kdd_file(NSL_KDD_TRAIN)
    test_df = _load_nsl_kdd_file(NSL_KDD_TEST)

    train_attack_labels = train_df[LABEL_COLUMN].copy()
    test_attack_labels = test_df[LABEL_COLUMN].copy()

    train_difficulty = train_df[DIFFICULTY_COLUMN].copy()
    test_difficulty = test_df[DIFFICULTY_COLUMN].copy()

    X_train = train_df[NSL_KDD_FEATURE_COLUMNS].copy()
    X_test = test_df[NSL_KDD_FEATURE_COLUMNS].copy()

    X_train, X_test = _align_feature_dtypes(
        X_train,
        X_test,
        cat_cols=["protocol_type", "service", "flag"],
    )

    y_train = _convert_labels(train_attack_labels)
    y_test = _convert_labels(test_attack_labels)

    if not return_metadata:
        return X_train, y_train, X_test, y_test

    metadata = {
        "dataset_name": "nsl_kdd",
        "train_attack_labels": train_attack_labels,
        "test_attack_labels": test_attack_labels,
        "train_attack_categories": _convert_attack_categories(train_attack_labels),
        "test_attack_categories": _convert_attack_categories(test_attack_labels),
        "train_difficulty": train_difficulty,
        "test_difficulty": test_difficulty,
    }

    return X_train, y_train, X_test, y_test, metadata


# ---------------------------------------------------------
# UNSW-NB15 Helpers & Loader
# ---------------------------------------------------------

def _load_unsw_file(file_path):
    """Load and clean a single official UNSW-NB15 CSV split file."""
    if not file_path.exists():
        raise FileNotFoundError(f"UNSW-NB15 file not found: {file_path}")

    df = pd.read_csv(file_path)

    for col in UNSW_CATEGORICAL_COLUMNS:
        if col in df.columns:
            df[col] = _clean_categorical_series(df[col])

    if df["attack_cat"].isna().any() or df["label"].isna().any():
        raise ValueError(f"Missing attack_cat or label entries detected in {file_path}.")

    raw_cats = df["attack_cat"].astype(str).str.strip().str.lower()
    df["attack_cat"] = raw_cats.map(UNSW_CANONICAL_CATEGORIES).fillna(
        df["attack_cat"].astype(str).str.strip()
    )
    # Ensure binary label consistency (0 = Normal, 1 = Attack)
    df["label"] = (df["label"].astype(int) != 0).astype(int)
    df.loc[df["label"] == 0, "attack_cat"] = "Normal"

    return df


def load_unsw_nb15(
    return_metadata=False,
    unseen_attacks=UNSW_UNSEEN_ATTACKS,
):
    """
    Load and prepare the official UNSW-NB15 training and testing splits.

    Drops the sequential `id` column to prevent capture-block leakage and
    optionally withholds `unseen_attacks` categories from the training set
    to evaluate zero-day attack generalization on the full test split.
    """
    train_df = _load_unsw_file(UNSW_NB15_TRAIN)
    test_df = _load_unsw_file(UNSW_NB15_TEST)

    # Withhold designated zero-day attack categories from training split
    if unseen_attacks:
        unseen_normalized = {
            UNSW_CANONICAL_CATEGORIES.get(str(c).strip().lower(), str(c).strip())
            for c in unseen_attacks
        }
        keep_mask = ~train_df["attack_cat"].isin(unseen_normalized)
        train_df = train_df.loc[keep_mask].reset_index(drop=True)

    feature_cols = [
        col for col in train_df.columns
        if col not in UNSW_NON_FEATURE_COLUMNS
    ]

    if list(feature_cols) != [
        col for col in test_df.columns if col not in UNSW_NON_FEATURE_COLUMNS
    ]:
        raise ValueError("Feature columns do not match between UNSW-NB15 train and test files.")

    X_train = train_df[feature_cols].copy()
    X_test = test_df[feature_cols].copy()

    X_train, X_test = _align_feature_dtypes(
        X_train,
        X_test,
        cat_cols=UNSW_CATEGORICAL_COLUMNS,
    )

    y_train = train_df["label"].astype(int).copy()
    y_test = test_df["label"].astype(int).copy()

    if not return_metadata:
        return X_train, y_train, X_test, y_test

    train_attack_categories = train_df["attack_cat"].copy()
    test_attack_categories = test_df["attack_cat"].copy()

    metadata = {
        "dataset_name": "unsw_nb15",
        "train_attack_labels": train_attack_categories.str.lower(),
        "test_attack_labels": test_attack_categories.str.lower(),
        "train_attack_categories": train_attack_categories,
        "test_attack_categories": test_attack_categories,
        "train_difficulty": None,
        "test_difficulty": None,
    }

    return X_train, y_train, X_test, y_test, metadata


# ---------------------------------------------------------
# Unified Dataset Dispatcher
# ---------------------------------------------------------

def load_dataset(dataset_name=None, return_metadata=False):
    """
    Load the configured benchmark dataset (`nsl_kdd` or `unsw_nb15`).
    """
    selected = (dataset_name or DATASET_NAME).strip().lower()

    if selected == "nsl_kdd":
        return load_nsl_kdd(return_metadata=return_metadata)
    if selected == "unsw_nb15":
        return load_unsw_nb15(return_metadata=return_metadata)

    raise ValueError(
        f"Unsupported dataset '{selected}'. Expected 'nsl_kdd' or 'unsw_nb15'."
    )