from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def make_dual_dataset_workflow(out_dir: Path = Path("outputs/paper_figures")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "nids_pipeline_workflow_both.png"
    out_pdf = out_dir / "nids_pipeline_workflow_both.pdf"

    fig, ax = plt.subplots(figsize=(11.5, 11.2), dpi=300)
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, 11.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    DATA_BG, DATA_EC, DATA_TXT = "#eceafe", "#6c63ff", "#3730a3"
    MOD_BG, MOD_EC, MOD_TXT = "#e6f6ef", "#1e8e68", "#065f46"
    EVA_BG, EVA_EC, EVA_TXT = "#f8f9fa", "#cbd5e1", "#1e293b"
    SUB_TXT = "#475569"
    LINE_C = "#64748b"

    def draw_node(x, y, w, h, title, subtitle, bg, ec, title_c, sub_c=SUB_TXT, dashed=False, lw=1.4):
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.0,rounding_size=0.18",
            facecolor=bg,
            edgecolor=ec,
            linewidth=lw,
            linestyle="--" if dashed else "-",
        )
        ax.add_patch(box)
        if subtitle:
            ax.text(
                x + w / 2,
                y + h * 0.63,
                title,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=title_c,
            )
            ax.text(
                x + w / 2,
                y + h * 0.31,
                subtitle,
                ha="center",
                va="center",
                fontsize=8.3,
                color=sub_c,
                linespacing=1.25,
            )
        else:
            ax.text(
                x + w / 2,
                y + h * 0.50,
                title,
                ha="center",
                va="center",
                fontsize=10.5,
                fontweight="bold",
                color=title_c,
            )

    def draw_polyline(pts, color=LINE_C, lw=1.35, ls="-", arrow_end=True):
        for i in range(len(pts) - 1):
            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]
            is_last = (i == len(pts) - 2) and arrow_end
            arr = FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>,head_length=5.5,head_width=3.2" if is_last else "-",
                color=color,
                linewidth=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
            )
            ax.add_patch(arr)

    top_y, top_h = 9.85, 0.92
    left_x, col_w = 0.65, 4.55
    right_x = 6.30

    draw_node(
        left_x, top_y, col_w, top_h,
        "Official training files",
        "NSL-KDD (KDDTrain+)  •  UNSW-NB15 (3 families withheld)",
        DATA_BG, DATA_EC, DATA_TXT, "#4338ca",
    )
    draw_node(
        right_x, top_y, col_w, top_h,
        "Official test files",
        "KDDTest+ & UNSW-NB15 test  •  Untouched until the end",
        DATA_BG, DATA_EC, DATA_TXT, "#4338ca",
    )

    r2_y, r2_h = 8.35, 0.85
    draw_node(
        left_x, r2_y, col_w, r2_h,
        "Stratified 80/20 split",
        "Per dataset (seed 42; 5 seeds in robustness)",
        MOD_BG, MOD_EC, MOD_TXT, "#047857",
    )
    draw_polyline([(left_x + col_w / 2, top_y), (left_x + col_w / 2, r2_y + r2_h)])

    r3_y, r3_h = 6.80, 0.85
    draw_node(
        left_x, r3_y, col_w, r3_h,
        "Fit partition",
        "80% of training data (fit-only preprocessing)",
        DATA_BG, DATA_EC, DATA_TXT, "#4338ca",
    )
    draw_node(
        right_x, r3_y, col_w, r3_h,
        "Validation partition",
        "20% of training data, never fitted",
        DATA_BG, DATA_EC, DATA_TXT, "#4338ca",
    )
    draw_polyline([(left_x + col_w / 2, r2_y), (left_x + col_w / 2, r3_y + r3_h)])
    mid_x = 5.75
    val_cx = right_x + col_w / 2
    draw_polyline([
        (left_x + col_w, r2_y + r2_h / 2),
        (mid_x, r2_y + r2_h / 2),
        (mid_x, r3_y + r3_h + 0.25),
        (val_cx, r3_y + r3_h + 0.25),
        (val_cx, r3_y + r3_h),
    ])

    r4_y, r4_h = 5.25, 0.85
    draw_node(
        left_x, r4_y, col_w, r4_h,
        "RF, LR, XGBoost",
        "Sigmoid calibration, 3-fold stratified CV",
        MOD_BG, MOD_EC, MOD_TXT, "#047857",
    )
    draw_node(
        right_x, r4_y, col_w, r4_h,
        "Weight + threshold search",
        "On validation probabilities (NSL-KDD & UNSW-NB15)",
        MOD_BG, MOD_EC, MOD_TXT, "#047857",
    )
    draw_polyline([(left_x + col_w / 2, r3_y), (left_x + col_w / 2, r4_y + r4_h)])
    draw_polyline([(val_cx, r3_y), (val_cx, r4_y + r4_h)])
    draw_polyline([(left_x + col_w, r4_y + r4_h / 2), (right_x, r4_y + r4_h / 2)])

    r5_y, r5_h = 3.70, 0.85
    draw_node(
        left_x, r5_y, col_w, r5_h,
        "Robustness runs",
        "5 seeds (both datasets); UNSW-NB15 without TTL",
        "#ffffff", "#cbd5e1", "#1e293b", SUB_TXT, dashed=True, lw=1.2,
    )
    draw_node(
        right_x, r5_y, col_w, r5_h,
        "Selected ensemble",
        "Weights and threshold frozen per dataset",
        MOD_BG, MOD_EC, MOD_TXT, "#047857",
    )
    draw_polyline([(val_cx, r4_y), (val_cx, r5_y + r5_h)])

    r6_y, r6_h = 2.25, 0.85
    draw_node(
        right_x, r6_y, col_w, r6_h,
        "Single test evaluation",
        "Official test sets (KDDTest+ & UNSW), used once",
        EVA_BG, EVA_EC, EVA_TXT, SUB_TXT,
    )
    draw_polyline([(val_cx, r5_y), (val_cx, r6_y + r6_h)])

    test_rail_x = 11.02
    draw_polyline([
        (right_x + col_w, top_y + top_h / 2),
        (test_rail_x, top_y + top_h / 2),
        (test_rail_x, r6_y + r6_h / 2),
        (right_x + col_w, r6_y + r6_h / 2),
    ])

    r7_y, r7_h = 0.72, 0.85
    box_w = 2.38
    gap = 0.24
    start_x = 0.65
    eval_cards = [
        ("Performance", "MCC, F1, ROC-AUC"),
        ("Significance", "Bootstrap & Holm-McNemar"),
        ("Calibration", "ECE, Brier, LogLoss"),
        ("Unseen + SHAP", "Known/unseen & stability"),
    ]
    bus_y = 1.88
    centers = [start_x + i * (box_w + gap) + box_w / 2 for i in range(4)]

    draw_polyline([(val_cx, r6_y), (val_cx, bus_y)], arrow_end=False)
    draw_polyline([(centers[0], bus_y), (centers[-1], bus_y)], arrow_end=False)
    for i, (t, sub) in enumerate(eval_cards):
        bx = start_x + i * (box_w + gap)
        draw_node(bx, r7_y, box_w, r7_h, t, sub, EVA_BG, EVA_EC, EVA_TXT, SUB_TXT)
        draw_polyline([(centers[i], bus_y), (centers[i], r7_y + r7_h)], arrow_end=True)

    leg_y = 0.16
    leg_box_s = 0.22
    legend_items = [
        (0.65, DATA_BG, DATA_EC, "Data"),
        (1.65, MOD_BG, MOD_EC, "Model fitting and selection"),
        (4.45, EVA_BG, EVA_EC, "Evaluation"),
    ]
    for lx, bg, ec, lbl in legend_items:
        patch = FancyBboxPatch(
            (lx, leg_y), leg_box_s, leg_box_s,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            facecolor=bg, edgecolor=ec, linewidth=1.2,
        )
        ax.add_patch(patch)
        ax.text(
            lx + leg_box_s + 0.12, leg_y + leg_box_s / 2, lbl,
            ha="left", va="center", fontsize=8.8, color=SUB_TXT,
        )

    plt.tight_layout()
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_png} and {out_pdf}")


if __name__ == "__main__":
    make_dual_dataset_workflow()