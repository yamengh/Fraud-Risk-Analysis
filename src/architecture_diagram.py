"""Draw the system architecture diagram: implemented ML pipeline vs planned prototype.

Run:  python -m src.architecture_diagram   (writes reports/figures/architecture.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAVY, BLUE, GREY = "#17365D", "#2F75B5", "#666666"
DONE_FILL, PLAN_FILL = "#EAF2F8", "#FFFFFF"

IMPLEMENTED = [
    ("Sparkov dataset", "1.85 M card transactions with fraud labels"),
    ("Preprocessing & feature engineering", "personal data removed · card-history features (past only)\nchronological train / validation / test split"),
    ("Model training & comparison", "Dummy · Logistic Regression · Random Forest\nLightGBM · weighted LightGBM"),
    ("Evaluation & model selection", "Precision · Recall · F1 · ROC-AUC · PR-AUC · confusion matrix\nselected: weighted LightGBM"),
    ("Risk scoring & explainability", "isotonic calibration · Low / Medium / High tiers\nSHAP global and local explanations"),
    ("Saved pipeline", "preprocessor · model · calibrator · tier thresholds"),
]
PLANNED = [
    ("Transaction input", "new transaction\n+ the card's previous transactions"),
    ("Feature construction", "same feature module as in training"),
    ("Scoring with saved pipeline", "calibrated risk score · risk tier\nSHAP explanation of the score"),
    ("Analyst dashboard", "review score, tier and explanation"),
]


def draw(out: Path):
    fig, ax = plt.subplots(figsize=(11, 7.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7.6)
    ax.axis("off")

    def box(x, y, w, h, title, sub, planned=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=PLAN_FILL if planned else DONE_FILL, ec=BLUE if planned else NAVY,
                                    lw=1.3, ls=(0, (4, 3)) if planned else "-"))
        ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h - 0.46, sub, ha="center", va="top", fontsize=8.2, color=GREY, linespacing=1.35)

    def arrow(x1, y1, x2, y2, dashed=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, color=BLUE,
                                     lw=1.3, ls=(0, (4, 3)) if dashed else "-"))

    # lane backgrounds and titles
    ax.add_patch(FancyBboxPatch((0.1, 0.1), 6.2, 7.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#F7F9FC", ec="#D0D7E2", lw=1))
    ax.add_patch(FancyBboxPatch((6.6, 0.1), 4.3, 7.0, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#FFFFFF", ec="#D0D7E2", lw=1, ls=(0, (4, 3))))
    ax.text(3.2, 7.38, "IMPLEMENTED — model development pipeline", ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.text(8.75, 7.38, "PLANNED — prototype", ha="center", fontsize=10.5, fontweight="bold", color=BLUE)

    # implemented column
    w, h, x, gap = 5.6, 0.86, 0.4, 0.27
    ys = [6.0 - i * (h + gap) for i in range(len(IMPLEMENTED))]
    for (t, s), y in zip(IMPLEMENTED, ys):
        box(x, y, w, h, t, s)
    for y1, y2 in zip(ys, ys[1:]):
        arrow(x + w / 2, y1, x + w / 2, y2 + h)

    # planned column
    pw, ph, px, pgap = 3.7, 0.86, 6.9, 0.62
    pys = [5.6 - i * (ph + pgap) for i in range(len(PLANNED))]
    for (t, s), y in zip(PLANNED, pys):
        box(px, y, pw, ph, t, s, planned=True)
    for y1, y2 in zip(pys, pys[1:]):
        arrow(px + pw / 2, y1, px + pw / 2, y2 + ph, dashed=True)

    # saved pipeline feeds the scoring step
    arrow(x + w, ys[-1] + h / 2, px, pys[2] + ph / 2, dashed=True)

    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "reports" / "figures" / "architecture.png"
    draw(out)
    print("written", out)
