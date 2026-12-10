from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import auc, confusion_matrix, roc_curve

DATASETS = ["nsl_kdd", "unsw_nb15"]
DATASET_TITLES = {
    "nsl_kdd": "NSL-KDD (KDDTest+)",
    "unsw_nb15": "UNSW-NB15 (Test Split)",
}


def _find_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def _resolve_report_file(dataset: str, suffix: str) -> Path | None:
    candidates = [
        Path(f"outputs/{dataset}/reports/{dataset}_{suffix}"),
        Path(f"outputs/{dataset}/{dataset}_{suffix}"),
        Path(f"outputs/reports/{dataset}_{suffix}"),
        Path(f"outputs/{suffix}"),
        Path(f"{dataset}_{suffix}"),
        Path(suffix),
    ]
    return _find_first_existing(candidates)


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {stem}.png and {stem}.pdf")


# ---------------------------------------------------------------------------
# 1. Detailed End-to-End Pipeline Schematic (NSL-KDD & UNSW-NB15)
# ---------------------------------------------------------------------------
def plot_pipeline_schematic(out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(16.5, 10.2), dpi=300)
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 10.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        bg: str = "#f3f0ff",
        ec: str = "#6b46c1",
        title_color: str = "#322659",
        body_color: str = "#1a202c",
        title_size: float = 9.2,
        body_size: float = 7.7,
        ls: str = "-",
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor=bg,
            edgecolor=ec,
            linewidth=1.45,
            linestyle=ls,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h - 0.16,
            title,
            ha="center",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h - 0.42,
            body,
            ha="center",
            va="top",
            fontsize=body_size,
            color=body_color,
            linespacing=1.32,
        )

    def draw_stage_label(y_center: float, text: str) -> None:
        ax.text(
            0.18,
            y_center,
            text,
            ha="left",
            va="center",
            fontsize=8.6,
            fontweight="bold",
            color="#2d3748",
        )

    def draw_arrow(
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str = "",
        lx: float | None = None,
        ly: float | None = None,
        rad: float = 0.0,
        color: str = "#4a5568",
        ls: str = "-",
    ) -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color,
            linewidth=1.3,
            linestyle=ls,
        )
        ax.add_patch(arr)
        if label:
            tx = lx if lx is not None else (x1 + x2) / 2
            ty = ly if ly is not None else (y1 + y2) / 2
            ax.text(
                tx,
                ty,
                label,
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="bold",
                color=color,
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.9),
            )

    # Color palette matching pipeline diagram style
    DATA_BG, DATA_EC, DATA_TC = "#f3f0ff", "#7c69ef", "#3b2875"
    PROC_BG, PROC_EC, PROC_TC = "#eefaf3", "#38a169", "#1c4532"
    EVAL_BG, EVAL_EC, EVAL_TC = "#f7fafc", "#718096", "#2d3748"

    # Title
    ax.text(
        8.25,
        9.92,
        "End-to-End Leak-Free Calibrated Probability-Fusion & Evaluation Pipeline",
        ha="center",
        va="center",
        fontsize=13.5,
        fontweight="bold",
        color="#1a202c",
    )

    # --- Stage 1: Data Ingestion & Zero-Day Split ---
    draw_stage_label(8.85, "Stage 1:\nData Ingestion &\nZero-Day Split")
    draw_box(
        2.15, 8.05, 5.85, 1.55,
        "NSL-KDD Benchmark (KDDTrain+ / KDDTest+)",
        "• Train (KDDTrain+): n = 125,973 (41 features: 38 numeric, 3 categorical; 'difficulty' dropped)\n"
        "• Test (KDDTest+): n = 22,544 (18,794 known + 3,750 unseen attack records across 17 novel subtypes)\n"
        "• Target encoding: 0 = Normal, 1 = Attack (natural distribution & unseen-subtype shift)",
        bg=DATA_BG, ec=DATA_EC, title_color=DATA_TC,
    )
    draw_box(
        8.50, 8.05, 7.75, 1.55,
        "UNSW-NB15 Benchmark (Filtered Train / Official Test)",
        "• Raw Train: n = 175,341 (42 features: 39 numeric, 3 categorical; 'id', 'attack_cat', 'label' dropped)\n"
        "• Zero-day withholding: remove Backdoor, Shellcode, Worms (3,009 rows) -> Filtered Train n = 172,332\n"
        "• Official Test: n = 82,332 (81,327 known + 1,005 withheld-family attack rows); 0 = Normal, 1 = Attack",
        bg=DATA_BG, ec=DATA_EC, title_color=DATA_TC,
    )

    # --- Stage 2: Leak-Free Partitioning & Fit-Only Preprocessing ---
    draw_stage_label(6.95, "Stage 2:\nLeak-Free Split &\nPreprocessing")
    draw_box(
        2.15, 6.25, 6.55, 1.35,
        "Stratified 80/20 Split & Fit Partition (Primary Seed 42)",
        "• 80% Fit partition: NSL-KDD n = 100,778 | UNSW-NB15 n = 137,865\n"
        "• Fit-only ColumnTransformer: Median Imputer + StandardScaler (numeric);\n"
        "  Most-Frequent Imputer + OneHotEncoder(handle_unknown='ignore') (categorical)",
        bg=PROC_BG, ec=PROC_EC, title_color=PROC_TC,
    )
    draw_box(
        9.15, 6.25, 7.10, 1.35,
        "20% Disjoint Validation Partition (Never Fitted)",
        "• Validation sizes: NSL-KDD n = 25,195 | UNSW-NB15 n = 34,467\n"
        "• Transformed strictly via fit-partition preprocessor\n"
        "• Used exclusively for ensemble weight grid search and operating threshold selection",
        bg=DATA_BG, ec=DATA_EC, title_color=DATA_TC,
    )

    draw_arrow(5.07, 8.05, 5.07, 7.60, "Stratified 80%", lx=4.42, ly=7.82, color=PROC_TC)
    draw_arrow(12.37, 8.05, 12.37, 7.60, "Stratified 80/20", lx=13.10, ly=7.82, color=PROC_TC)

    # --- Stage 3: Base Learners, Platt Calibration & Validation Search ---
    draw_stage_label(4.80, "Stage 3:\nCalibration &\nVal Optimization")
    draw_box(
        2.15, 3.85, 3.45, 1.90,
        "Base Learners + 3-Fold Platt",
        "• Classifiers on 80% Fit:\n"
        "  Random Forest, Logistic Regression,\n"
        "  XGBoost\n"
        "• 3-fold StratifiedKFold sigmoid\n"
        "  calibration (CalibratedClassifierCV)\n"
        "• Outputs calibrated P(Attack | x)",
        bg=PROC_BG, ec=PROC_EC, title_color=PROC_TC,
    )
    draw_box(
        6.00, 3.85, 5.75, 1.90,
        "Validation Grid Search & Threshold Selection (20% Val Only)",
        "• Simplex weights w in {0.0, 0.1, ..., 1.0} (sum = 1) over 4 ensembles\n"
        "  (RF+LR, RF+XGB, LR+XGB, RF+LR+XGB) + Equal-Weight baseline (1/3 each)\n"
        "• Threshold sweep tau in [0.10, 0.90] (step 0.02); rank by (MCC, F1, Recall)\n"
        "• Frozen selections: NSL-KDD RF+LR+XGB (0.4/0.3/0.3, tau = 0.40);\n"
        "  UNSW-NB15 RF+XGB (0.6/0.0/0.4, tau = 0.48)",
        bg=PROC_BG, ec=PROC_EC, title_color=PROC_TC,
    )
    draw_box(
        12.15, 3.85, 4.10, 1.90,
        "Robustness & TTL Ablation Branch",
        "• 5-seed split & training runs:\n"
        "  Seeds 42, 100, 202, 303, 404\n"
        "  (NSL-KDD & UNSW-NB15)\n"
        "• UNSW-NB15 TTL shortcut ablation:\n"
        "  Drop sttl, dttl, ct_state_ttl\n"
        "  across all 5 seeds",
        bg=PROC_BG, ec=PROC_EC, title_color=PROC_TC, ls="--",
    )

    draw_arrow(4.20, 6.25, 3.88, 5.75, "Fit data", lx=3.55, ly=6.00, color=PROC_TC)
    draw_arrow(5.60, 4.80, 6.00, 4.80, "Cal probs", lx=5.80, ly=5.02, color=PROC_TC)
    draw_arrow(11.40, 6.25, 9.60, 5.75, "20% Val probs", lx=10.82, ly=6.02, color=PROC_TC, ls="--")
    draw_arrow(11.75, 4.80, 12.15, 4.80, "", color=PROC_TC, ls="--")

    # --- Stage 4: Single-Pass Held-Out Test Evaluation ---
    draw_stage_label(3.05, "Stage 4:\nSingle-Pass\nTest Inference")
    draw_box(
        4.30, 2.55, 8.95, 0.95,
        "Single-Pass Held-Out Evaluation (KDDTest+ n = 22,544 | UNSW-NB15 Test n = 82,332)",
        "Official test sets remain untouched until final pass; frozen weights, thresholds, and preprocessors applied once per dataset.",
        bg=EVAL_BG, ec=EVAL_EC, title_color=EVAL_TC,
    )

    # Route held-out test data directly from Stage 1 into Stage 4
    draw_arrow(16.05, 8.05, 13.25, 3.15, "Held-out X_test (untouched)", lx=15.02, ly=6.00, rad=-0.12, color="#b83280", ls="--")
    draw_arrow(8.88, 3.85, 8.88, 3.50, "Frozen w*, tau*", lx=9.55, ly=3.68, color=PROC_TC)

    # --- Stage 5: Six Evaluation & Diagnostic Modules ---
    draw_stage_label(1.15, "Stage 5:\nSix Test\nAudit Modules")
    modules = [
        (
            "1. Performance",
            "Acc, Bal. Acc, Prec,\nRec, F1, Spec, MCC,\nROC-AUC, AP",
        ),
        (
            "2. Significance",
            "5,000 bootstrap CIs\n(1,000 AP), paired diffs,\nHolm-McNemar (a=0.05)",
        ),
        (
            "3. Calibration",
            "Brier score, Log loss,\n10-bin ECE & MCE,\nreliability diagrams",
        ),
        (
            "4. Unseen & Fam.",
            "Per-family & known vs.\nunseen attack recall +\n95% Wilson CIs",
        ),
        (
            "5. Latency",
            "Batch throughput &\nsingle-flow median/P95\n(12-core Linux)",
        ),
        (
            "6. SHAP & Seeds",
            "Prob-space permutation\nSHAP (bg=25), stability,\n5-seed & TTL ablation",
        ),
    ]

    card_w = 2.28
    gap = 0.21
    start_x = 2.15
    for idx, (m_title, m_body) in enumerate(modules):
        mx = start_x + idx * (card_w + gap)
        draw_box(
            mx, 0.42, card_w, 1.48,
            m_title, m_body,
            bg=EVAL_BG, ec=EVAL_EC, title_color=EVAL_TC,
            title_size=8.4, body_size=7.2,
        )
        cx = mx + card_w / 2
        draw_arrow(8.77, 2.55, cx, 1.90, color=EVAL_EC)

    # Bottom legend
    legend_items = [
        (DATA_BG, DATA_EC, "Data & partitions"),
        (PROC_BG, PROC_EC, "Model fitting, calibration & ablations"),
        (EVAL_BG, EVAL_EC, "Held-out test evaluation & audits"),
    ]
    lx_cursor = 2.15
    for bg_c, ec_c, lbl in legend_items:
        patch = FancyBboxPatch(
            (lx_cursor, 0.06), 0.28, 0.20,
            boxstyle="round,pad=0.01,rounding_size=0.04",
            facecolor=bg_c, edgecolor=ec_c, linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(lx_cursor + 0.36, 0.16, lbl, ha="left", va="center", fontsize=7.8, color="#2d3748")
        lx_cursor += 3.55

    _save_fig(fig, out_dir, "fig_pipeline_schematic")


# ---------------------------------------------------------------------------
# 2. Validation vs. Test MCC per Model (Threshold / Split Transfer Gap)
# ---------------------------------------------------------------------------
def plot_val_vs_test_mcc(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=300)
    fig.suptitle("Validation vs. Test MCC Across Models (Threshold Transfer Gap)", fontsize=12.5, fontweight="bold")

    plotted_any = False
    for ax, ds in zip(axes, DATASETS):
        comp_path = _resolve_report_file(ds, "model_comparison.csv")
        opt_path = _resolve_report_file(ds, "optimisation_parameters.json")
        if comp_path is None or opt_path is None:
            ax.text(0.5, 0.5, f"Missing report files for {ds}", ha="center", va="center")
            ax.set_title(DATASET_TITLES[ds])
            continue

        comp_df = pd.read_csv(comp_path)
        with open(opt_path, "r", encoding="utf-8") as f:
            opt_data = json.load(f)

        model_col = "Model" if "Model" in comp_df.columns else "model"
        mcc_col = "mcc" if "mcc" in comp_df.columns else "MCC"

        val_lookup: dict[str, float] = {}
        if isinstance(opt_data, dict):
            for section_key in ("single_models", "models", "ensembles"):
                sec = opt_data.get(section_key)
                if isinstance(sec, dict):
                    for k, v in sec.items():
                        if isinstance(v, dict):
                            for m_key in ("val_mcc", "validation_mcc", "best_mcc", "mcc"):
                                if m_key in v and isinstance(v[m_key], (int, float)):
                                    val_lookup[k.lower()] = float(v[m_key])
                                    break

        labels, val_vals, test_vals = [], [], []
        for _, row in comp_df.iterrows():
            m_name = str(row[model_col])
            test_mcc = float(row[mcc_col])
            norm = m_name.lower().replace(" ensemble", "").replace("+", "_").replace(" ", "_")
            val_mcc = val_lookup.get(norm)
            if val_mcc is None and isinstance(opt_data, dict):
                for k, v in opt_data.items():
                    if isinstance(v, dict) and norm in v and isinstance(v[norm], dict):
                        for m_key in ("val_mcc", "validation_mcc", "best_mcc", "mcc"):
                            if m_key in v[norm] and isinstance(v[norm][m_key], (int, float)):
                                val_mcc = float(v[norm][m_key])
                                break
            if val_mcc is not None:
                labels.append(m_name)
                val_vals.append(val_mcc)
                test_vals.append(test_mcc)

        if not labels:
            labels = comp_df[model_col].astype(str).tolist()
            test_vals = comp_df[mcc_col].astype(float).tolist()
            x = np.arange(len(labels))
            ax.bar(x, test_vals, width=0.5, color="#c53030", label="Test MCC")
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
            ax.set_ylim(0, 1.08)
            ax.set_ylabel("MCC")
            ax.set_title(DATASET_TITLES[ds], fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.4)
            ax.legend(fontsize=8.5)
            plotted_any = True
            continue

        x = np.arange(len(labels))
        w = 0.38
        ax.bar(x - w / 2, val_vals, width=w, label="Validation MCC", color="#2b6cb0")
        ax.bar(x + w / 2, test_vals, width=w, label="Test MCC", color="#c53030")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("MCC")
        ax.set_title(DATASET_TITLES[ds], fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)
        plotted_any = True

    if plotted_any:
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        _save_fig(fig, out_dir, "fig_val_vs_test_mcc")
    else:
        plt.close(fig)
        print("[SKIP] Could not locate model_comparison.csv and optimisation_parameters.json.")


# ---------------------------------------------------------------------------
# 3. Reliability Diagrams from *_reliability_bins.csv
# ---------------------------------------------------------------------------
def plot_reliability_diagrams(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=300)
    fig.suptitle("Test-Set Reliability Diagrams Across Benchmarks", fontsize=12.5, fontweight="bold")

    plotted_any = False
    for ax, ds in zip(axes, DATASETS):
        bins_path = _resolve_report_file(ds, "reliability_bins.csv")
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Perfect calibration")
        if bins_path is None:
            ax.text(0.5, 0.5, f"Missing {ds}_reliability_bins.csv", ha="center", va="center")
            ax.set_title(DATASET_TITLES[ds])
            continue

        bdf = pd.read_csv(bins_path)
        model_col = "model" if "model" in bdf.columns else ("Model" if "Model" in bdf.columns else None)
        conf_col = next((c for c in ["bin_confidence_mean", "avg_confidence", "mean_predicted_prob", "prob_mean", "bin_center"] if c in bdf.columns), None)
        acc_col = next((c for c in ["bin_accuracy", "empirical_accuracy", "fraction_positives", "pos_rate", "bin_acc"] if c in bdf.columns), None)

        if conf_col is None or acc_col is None:
            ax.text(0.5, 0.5, f"Unexpected columns in {bins_path.name}", ha="center", va="center")
            ax.set_title(DATASET_TITLES[ds])
            continue

        if model_col:
            for m_name, grp in bdf.groupby(model_col):
                grp_sorted = grp.sort_values(conf_col)
                ax.plot(grp_sorted[conf_col], grp_sorted[acc_col], marker="o", markersize=4, linewidth=1.5, label=str(m_name))
        else:
            bdf_sorted = bdf.sort_values(conf_col)
            ax.plot(bdf_sorted[conf_col], bdf_sorted[acc_col], marker="o", markersize=4, linewidth=1.5, label=ds)

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean Predicted Attack Probability")
        ax.set_ylabel("Empirical Attack Fraction")
        ax.set_title(DATASET_TITLES[ds], fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="upper left")
        plotted_any = True

    if plotted_any:
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        _save_fig(fig, out_dir, "fig_reliability_diagrams")
    else:
        plt.close(fig)
        print("[SKIP] No *_reliability_bins.csv files found.")


# ---------------------------------------------------------------------------
# 4. 5-Seed MCC & Unseen Recall Instability (Including UNSW TTL Ablation)
# ---------------------------------------------------------------------------
def plot_multiseed_instability(out_dir: Path) -> None:
    seed_path = _find_first_existing([
        Path("outputs/ablations/multiseed_and_ttl_ablation.csv"),
        Path("outputs/unsw_nb15/reports/unsw_nb15_ttl_ablation_5seeds.csv"),
        Path("multiseed_and_ttl_ablation.csv"),
    ])
    if seed_path is None:
        print("[SKIP] multiseed_and_ttl_ablation.csv not found.")
        return

    df = pd.read_csv(seed_path)
    configs = [
        ("nsl_kdd", "full_features", "NSL-KDD (Full)"),
        ("unsw_nb15", "full_features", "UNSW-NB15 (Full)"),
        ("unsw_nb15", "no_ttl", "UNSW-NB15 (No TTL)"),
    ]
    available = [(ds, st, lbl) for ds, st, lbl in configs if not df[(df["dataset"] == ds) & (df["setting"] == st)].empty]
    if not available:
        print("[SKIP] No matching rows in multiseed CSV.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    fig.suptitle("5-Seed Split & Training Variability Across Datasets and TTL Ablation", fontsize=12.5, fontweight="bold")

    for col_idx, metric in enumerate(["mcc", "unseen_recall"]):
        ax = axes[0, col_idx]
        metric_label = "Test MCC" if metric == "mcc" else "Unseen Attack Recall"
        positions = np.arange(len(available))

        for i, (ds, setting, _) in enumerate(available):
            vals = df[(df["dataset"] == ds) & (df["setting"] == setting)][metric].to_numpy(dtype=float)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ax.boxplot(
                [vals], positions=[i], widths=0.34, patch_artist=True,
                boxprops=dict(facecolor="#dce8f5", color="#2b5c8f"),
                medianprops=dict(color="#b22222", linewidth=2),
                whiskerprops=dict(color="#2b5c8f"),
                capprops=dict(color="#2b5c8f"),
            )
            jitter = np.linspace(-0.07, 0.07, len(vals)) if len(vals) > 1 else np.array([0.0])
            ax.scatter(
                np.full_like(vals, i) + jitter, vals,
                color="#1a365d", zorder=4, s=42,
                label="Seed runs" if (i == 0 and col_idx == 0) else "",
            )
            ax.errorbar(
                [i + 0.22], [mean_v], yerr=[std_v],
                fmt="o", color="#d95f02", capsize=4, zorder=5,
                label="Mean ± SD" if (i == 0 and col_idx == 0) else "",
            )

        ax.set_xticks(positions)
        ax.set_xticklabels([c[2] for c in available], rotation=12, ha="right", fontsize=8.5)
        ax.set_ylabel(metric_label, fontsize=9.5)
        ax.set_title(f"{metric_label} Across Seeds", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[0, 0].legend(loc="lower left", fontsize=8)

    styles = [
        ("nsl_kdd", "full_features", "NSL-KDD (full)", "o"),
        ("unsw_nb15", "full_features", "UNSW-NB15 (full)", "s"),
        ("unsw_nb15", "no_ttl", "UNSW-NB15 (no TTL)", "^"),
    ]
    for ax_traj, metric, title, ylabel in [
        (axes[1, 0], "mcc", "Per-Seed Test MCC Trajectory", "Test MCC"),
        (axes[1, 1], "unseen_recall", "Per-Seed Unseen Attack Recall Trajectory", "Unseen Attack Recall"),
    ]:
        for ds, setting, label, marker in styles:
            sub = df[(df["dataset"] == ds) & (df["setting"] == setting)].sort_values("seed")
            if not sub.empty:
                ax_traj.plot(sub["seed"].astype(str), sub[metric], marker=marker, linewidth=1.6, label=label)
        ax_traj.set_title(title, fontsize=10, fontweight="bold")
        ax_traj.set_xlabel("Random Seed", fontsize=9)
        ax_traj.set_ylabel(ylabel, fontsize=9)
        ax_traj.grid(True, linestyle="--", alpha=0.4)
        ax_traj.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    _save_fig(fig, out_dir, "fig_multiseed_instability")


# ---------------------------------------------------------------------------
# 5. ROC Curves with Validation-Selected Operating Points Marked
# ---------------------------------------------------------------------------
def plot_roc_operating_points(out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0), dpi=300)
    fig.suptitle("Test ROC Curves with Validation-Selected Operating Points", fontsize=12.5, fontweight="bold")

    plotted_any = False
    for ax, ds in zip(axes, DATASETS):
        npz_path = _resolve_report_file(ds, "test_predictions.npz")
        ax.plot([0, 1], [0, 1], linestyle=":", color="gray", linewidth=1.1)
        if npz_path is None:
            ax.text(
                0.5, 0.5,
                f"Export {ds}_test_predictions.npz\n(y_test + model probabilities & thresholds)\nto plot ROC curves & operating points.",
                ha="center", va="center", fontsize=8.5,
            )
            ax.set_title(DATASET_TITLES[ds], fontsize=10.5, fontweight="bold")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate (Recall)")
            continue

        data = np.load(npz_path)
        if "y_test" not in data:
            continue
        y_test = data["y_test"]

        prob_keys = [k[:-5] for k in data.files if k.endswith("_prob")]
        for key in prob_keys:
            probs = data[f"{key}_prob"]
            fpr, tpr, _ = roc_curve(y_test, probs)
            roc_val = auc(fpr, tpr)
            ax.plot(fpr, tpr, linewidth=1.6, label=f"{key} (AUC={roc_val:.3f})")

            if f"{key}_thr" in data:
                thr = float(data[f"{key}_thr"][0]) if np.ndim(data[f"{key}_thr"]) > 0 else float(data[f"{key}_thr"])
                preds = (probs >= thr).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_test, preds, labels=[0, 1]).ravel()
                op_fpr = fp / max(fp + tn, 1)
                op_tpr = tp / max(tp + fn, 1)
                ax.scatter([op_fpr], [op_tpr], s=50, zorder=5, label=f"{key} @ thr={thr:.2f} (TPR={op_tpr:.2f})")

        ax.set_title(DATASET_TITLES[ds], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.2, loc="lower right")
        plotted_any = True

    if plotted_any:
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        _save_fig(fig, out_dir, "fig_roc_operating_points")
    else:
        plt.close(fig)
        print("[SKIP] No *_test_predictions.npz found for ROC operating-point curves.")


def main() -> None:
    out_dir = Path("outputs/paper_figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_pipeline_schematic(out_dir)
    plot_multiseed_instability(out_dir)
    plot_val_vs_test_mcc(out_dir)
    plot_reliability_diagrams(out_dir)
    plot_roc_operating_points(out_dir)
    print(f"\nDone. Check {out_dir.resolve()} for generated figures.")


if __name__ == "__main__":
    main()