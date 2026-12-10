from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, matthews_corrcoef, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import UNSW_UNSEEN_ATTACKS
from src.data.loader import UNSW_CANONICAL_CATEGORIES, load_dataset

SEEDS = [42, 100, 202, 303, 404]
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]


def _build_familiarity_masks(dataset: str, y_test: np.ndarray, metadata: dict):
    """Build boolean masks over test attack rows for known vs. unseen attacks."""
    is_attack = np.asarray(y_test) == 1
    train_labels = set(str(x).strip().lower() for x in metadata["train_attack_labels"].dropna())
    test_labels = metadata["test_attack_labels"].astype(str).str.strip().str.lower().to_numpy()

    if dataset == "unsw_nb15" and UNSW_UNSEEN_ATTACKS:
        unseen_cats = {
            UNSW_CANONICAL_CATEGORIES.get(str(c).strip().lower(), str(c).strip())
            for c in UNSW_UNSEEN_ATTACKS
        }
        test_cats = metadata["test_attack_categories"].astype(str).to_numpy()
        unseen_mask = is_attack & np.isin(test_cats, list(unseen_cats))
    else:
        known_labels = train_labels - {"normal"}
        unseen_mask = is_attack & (~np.isin(test_labels, list(known_labels)))

    known_mask = is_attack & (~unseen_mask)
    return known_mask, unseen_mask


def build_calibrated_models(X_fit, y_fit, seed: int):
    num_cols = X_fit.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_fit.columns if c not in num_cols]

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])

    pos = max(int((y_fit == 1).sum()), 1)
    neg = max(int((y_fit == 0).sum()), 1)

    base = {
        "rf": RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1),
        "lr": LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed),
        "xgb": XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=3, reg_alpha=0.1, reg_lambda=1.0,
            scale_pos_weight=neg / pos, eval_metric="logloss", random_state=seed, n_jobs=-1,
        ),
    }

    cv_splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return {
        name: CalibratedClassifierCV(Pipeline([("pre", pre), ("clf", est)]), method="sigmoid", cv=cv_splitter).fit(X_fit, y_fit)
        for name, est in base.items()
    }


def tune_ensemble(val_probs, y_val):
    grid = np.linspace(0.0, 1.0, 11)
    candidates = []
    for w_rf in grid:
        for w_lr in grid:
            w_xgb = round(1.0 - float(w_rf) - float(w_lr), 4)
            if w_xgb >= -1e-9 and abs(float(w_rf) + float(w_lr) + max(0.0, w_xgb) - 1.0) < 1e-6:
                candidates.append((round(float(w_rf), 2), round(float(w_lr), 2), round(max(0.0, w_xgb), 2)))

    best = (-1.0, -1.0, -1.0, candidates[0], 0.40)
    thresholds = np.round(np.arange(0.10, 0.91, 0.02), 2)
    for w_rf, w_lr, w_xgb in candidates:
        p_val = w_rf * val_probs["rf"] + w_lr * val_probs["lr"] + w_xgb * val_probs["xgb"]
        for thr in thresholds:
            pred = (p_val >= thr).astype(int)
            mcc = matthews_corrcoef(y_val, pred)
            f1 = f1_score(y_val, pred, zero_division=0)
            rec = recall_score(y_val, pred, zero_division=0)
            if (mcc, f1, rec) > (best[0], best[1], best[2]):
                best = (mcc, f1, rec, (w_rf, w_lr, w_xgb), float(thr))
    return best[3], best[4]


def run_one(dataset: str, seed: int, drop_ttl: bool = False):
    X_train, y_train, X_test, y_test, metadata = load_dataset(dataset_name=dataset, return_metadata=True)
    y_train_arr = np.asarray(y_train)
    y_test_arr = np.asarray(y_test)
    known_mask, unseen_mask = _build_familiarity_masks(dataset, y_test_arr, metadata)

    if drop_ttl:
        cols_to_drop = [c for c in TTL_COLS if c in X_train.columns]
        X_train = X_train.drop(columns=cols_to_drop)
        X_test = X_test.drop(columns=[c for c in cols_to_drop if c in X_test.columns])

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train_arr, test_size=0.20, stratify=y_train_arr, random_state=seed
    )
    models = build_calibrated_models(X_fit, y_fit, seed=seed)
    val_probs = {k: m.predict_proba(X_val)[:, 1] for k, m in models.items()}
    test_probs = {k: m.predict_proba(X_test)[:, 1] for k, m in models.items()}

    (w_rf, w_lr, w_xgb), thr = tune_ensemble(val_probs, y_val)
    p_test = w_rf * test_probs["rf"] + w_lr * test_probs["lr"] + w_xgb * test_probs["xgb"]
    y_pred = (p_test >= thr).astype(int)

    return {
        "dataset": dataset,
        "setting": "no_ttl" if drop_ttl else "full_features",
        "seed": seed,
        "weights": f"{w_rf}/{w_lr}/{w_xgb}",
        "threshold": thr,
        "mcc": matthews_corrcoef(y_test_arr, y_pred),
        "f1": f1_score(y_test_arr, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test_arr, p_test),
        "known_recall": recall_score(y_test_arr[known_mask], y_pred[known_mask], zero_division=0) if known_mask.any() else np.nan,
        "unseen_recall": recall_score(y_test_arr[unseen_mask], y_pred[unseen_mask], zero_division=0) if unseen_mask.any() else np.nan,
    }


def main():
    out_dir = Path("outputs/ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "multiseed_and_ttl_ablation.csv"

    configs = [
        ("nsl_kdd", False),
        ("unsw_nb15", False),
        ("unsw_nb15", True),
    ]
    rows = []
    total_runs = len(SEEDS) * len(configs)
    idx = 0

    for s in SEEDS:
        for dataset, drop_ttl in configs:
            idx += 1
            label = "no_ttl" if drop_ttl else "full_features"
            print(f"[{idx}/{total_runs}] Starting {dataset} ({label}, seed={s})...", flush=True)
            res = run_one(dataset=dataset, seed=s, drop_ttl=drop_ttl)
            rows.append(res)
            df = pd.DataFrame(rows)
            df.to_csv(out_csv, index=False)
            print(
                f"[{idx}/{total_runs}] Done {dataset} ({label}, seed={s}) -> "
                f"MCC={res['mcc']:.4f}, F1={res['f1']:.4f}, unseen_recall={res['unseen_recall']:.4f}",
                flush=True,
            )

    summary = df.groupby(["dataset", "setting"])[["mcc", "f1", "roc_auc", "known_recall", "unseen_recall"]].agg(["mean", "std"])
    print("\n=== Summary (mean / std) ===", flush=True)
    print(summary.round(4).to_string(), flush=True)
    print(f"\nSaved results to {out_csv}", flush=True)


if __name__ == "__main__":
    main()