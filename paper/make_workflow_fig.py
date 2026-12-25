"""Generate crisp workflow diagram for the 2x2 AQI leakage audit manuscript."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
(HERE / "figures").mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.4)
ax.axis("off")

def box(x, y, w, h, text, fc="#eef4f9", ec="#2b5470", fs=7.6):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor=fc, edgecolor=ec, linewidth=1.15,
    ))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.28, color="#122636")

def arrow(x1, y1, x2, y2, col="#2b5470"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
        color=col, linewidth=1.1,
    ))

box(0.55, 6.15, 8.9, 0.92, "India City-Day Table (29,531 rows -> 24,850 labeled)\nDrop missing AQI_Bucket; extract Year, Month, City & 12 pollutants")
arrow(5.0, 6.08, 5.0, 5.56)

box(0.75, 4.60, 8.5, 0.88, "Matched Stratified 70/30 Holdout per Seed (s in {42, 43, 44})\nIdentical train/test row indices shared across all 4 arms")
arrow(3.4, 4.53, 2.45, 3.92, "#1b7a5a")
arrow(6.6, 4.53, 7.55, 3.92, "#9b2f2f")

box(0.30, 2.82, 4.35, 1.00, "Factor 1: AQI Retained\nArm A: Global KNN before split\nArm B: Train-only KNN fit", fc="#edf7f2", ec="#1b7a5a", fs=7.5)
box(5.35, 2.82, 4.35, 1.00, "Factor 1: AQI Withheld\nArm C: Global KNN before split\nArm D: Train-only KNN fit", fc="#fdf2f2", ec="#9b2f2f", fs=7.5)

arrow(2.47, 2.75, 3.80, 2.16)
arrow(7.52, 2.75, 6.20, 2.16)

box(0.75, 1.24, 8.5, 0.85, "Train CapsuleNet & XGBoost on Each Matched Cell (24 fits)\nStandardScaler fit on training split; fixed hyperparameters")
arrow(5.0, 1.18, 5.0, 0.73)

box(0.55, 0.05, 8.9, 0.60, "Paired Seed Contrasts: AQI Main Effect, Imputation Effect & Interaction", fc="#f4f4f6", ec="#555555", fs=7.5)

fig.savefig(HERE / "figures" / "workflow.png", dpi=320, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Generated workflow.png cleanly.")
