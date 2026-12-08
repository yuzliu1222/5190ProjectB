"""
Make the tuning figure for the report.

(a) validation accuracy for different C   (from train_log.txt of the 2025-data model)
(b) leaderboard accuracy for different url_train weights (same 2025 data, 24,996 links)

"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- numbers (edit here if results change)
C_VALUES = [1, 2, 4, 8, 16]
VAL_ACC = [84.96, 85.56, 86.28, 86.56, 86.40]       # validation accuracy (%)
WEIGHTS = ["1×", "3×", "6×"]
LEADERBOARD = [77.90, 78.475, 78.55]                 # leaderboard accuracy (%)

# ---------------- style
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
BLUE, GRID, INK = "#257de0", "#e5e5e5", "#191919"


def clean(ax):
    # light horizontal grid, no top/right border
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color("#999999")


def line(ax, y):
    # same line + marker style for both panels
    ax.plot(range(len(y)), y, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5)


fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.4))

# (a) choosing C
line(a1, VAL_ACC)
best = VAL_ACC.index(max(VAL_ACC))
a1.annotate(f"best: C={C_VALUES[best]}\n{VAL_ACC[best]:.2f}%", (best, VAL_ACC[best]),
            textcoords="offset points", xytext=(0, -26), ha="center", fontsize=7.5, color=INK)
a1.set_xticks(range(len(C_VALUES)))
a1.set_xticklabels([str(c) for c in C_VALUES])
a1.set_xlabel("Regularization C")
a1.set_ylabel("Validation accuracy (%)")
a1.set_ylim(84.5, 87.0)
a1.set_title("(a) Choosing C", fontsize=9)
clean(a1)

# (b) weighting url_train
line(a2, LEADERBOARD)
for i, v in enumerate(LEADERBOARD):
    a2.annotate(f"{v:.2f}%", (i, v), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=7.5, color=INK)
a2.set_xticks(range(len(WEIGHTS)))
a2.set_xticklabels(WEIGHTS)
a2.set_xlim(-0.4, len(WEIGHTS) - 0.6)
a2.set_xlabel("url_train weight")
a2.set_ylabel("Leaderboard accuracy (%)")
a2.set_ylim(77.5, 79.0)
a2.set_title("(b) Weighting url_train", fontsize=9)
clean(a2)

fig.tight_layout(w_pad=2.5)
# result_fig/ next to this script, whatever folder we run from
out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result_fig")
os.makedirs(out_dir, exist_ok=True)
fig.savefig(os.path.join(out_dir, "tuning.pdf"))
fig.savefig(os.path.join(out_dir, "tuning.png"), dpi=200)
print("saved", os.path.join(out_dir, "tuning.pdf"))
