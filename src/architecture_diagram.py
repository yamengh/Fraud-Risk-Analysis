"""Draw the system architecture diagram: model-development pipeline and Streamlit dashboard (both implemented).

Run:  python -m src.architecture_diagram   (writes reports/figures/architecture.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY, BLUE, GREY = "#17365D", "#2F75B5", "#666666"
PIPELINE_FILL, DASHBOARD_FILL = "#EAF2F8", "#EAF6EE"
DASHBOARD_EDGE = "#2E7D4F"

PIPELINE = [
    ("Sparkov dataset", "1.85 M card transactions with fraud labels"),
    ("Preprocessing & feature engineering", "personal data removed · card-history features (past only)\nchronological train / validation / test split"),
    ("Model training & comparison", "Dummy · Logistic Regression · Random Forest\nLightGBM · weighted LightGBM"),
    ("Evaluation & model selection", "Precision · Recall · F1 · ROC-AUC · PR-AUC · confusion matrix\nprimary: Model B · benchmark: Model A"),
    ("Risk scoring & explainability", "isotonic calibration · Low / Medium / High tiers\nSHAP global and local explanations"),
    ("Saved pipeline (src/train.py)", "preprocessor · model · calibrator · thresholds\n+ scored test transactions and card histories"),
]
DASHBOARD = [
    ("Transaction input", "scored test transactions (review)\nor a new transaction for an existing card"),
    ("Feature construction", "same feature module as in training\n(card history before the transaction)"),
    ("Scoring with saved pipeline", "raw score → calibrated probability\n→ risk tier"),
    ("SHAP explanation", "factors increasing and decreasing\nthe risk, in plain language"),
    ("Analyst dashboard (Streamlit)", "overview · review transactions\nassess a new transaction · about the model"),
]


def draw(out: Path):
    fig, ax = plt.subplots(figsize=(11, 7.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fill, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fill, ec=edge, lw=1.3))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h - 0.46, sub, ha="center", va="top", fontsize=8.2, color=GREY, linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=BLUE):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=color, lw=1.3))

    # lane backgrounds and titles
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 6.2, 7.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#F7F9FC", ec="#D0D7E2", lw=1))
    ax.add_patch(FancyBboxPatch((6.6, 0.1), 4.3, 7.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#F7FBF8", ec="#CFE3D6", lw=1))
    ax.text(3.2, 7.38, "Model development pipeline (offline)", ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.text(8.75, 7.38, "Dashboard prototype (interactive)", ha="center", fontsize=10.5, fontweight="bold", color=DASHBOARD_EDGE)

    # pipeline column
    w, h, x, gap = 5.6, 0.86, 0.4, 0.27
    ys = [6.0 - i * (h + gap) for i in range(len(PIPELINE))]
    for (t, s), y in zip(PIPELINE, ys):
        box(x, y, w, h, t, s, PIPELINE_FILL, NAVY)
    for y1, y2 in zip(ys, ys[1:]):
        arrow(x + w / 2, y1, x + w / 2, y2 + h)

    # dashboard column
    pw, ph, px, pgap = 3.7, 0.86, 6.9, 0.38
    pys = [6.0 - i * (ph + pgap) for i in range(len(DASHBOARD))]
    for (t, s), y in zip(DASHBOARD, pys):
        box(px, y, pw, ph, t, s, DASHBOARD_FILL, DASHBOARD_EDGE)
    for y1, y2 in zip(pys, pys[1:]):
        arrow(px + pw / 2, y1, px + pw / 2, y2 + ph, DASHBOARD_EDGE)

    # the saved pipeline is loaded by the dashboard's scoring step
    arrow(x + w, ys[-1] + h / 2, px, pys[2] + ph / 2, DASHBOARD_EDGE)

    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "reports" / "figures" / "architecture.png"
    draw(out)
    print("written", out)
