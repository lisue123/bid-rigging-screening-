# -*- coding: utf-8 -*-
"""Fig. 1 方法总览图 (英文, Paul Tol 色系, 无图框, 300 dpi PNG + SVG)"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 10})
BLUE, ORANGE, GREEN, RED, GRAY = "#4477AA", "#EE7733", "#117733", "#CC6677", "#BBBBBB"
TXT = "#332288"

fig, ax = plt.subplots(figsize=(13.2, 6.2))
ax.set_xlim(0, 132)
ax.set_ylim(0, 62)
ax.axis("off")


def box(x, y, w, h, text, fc, ec, fs=9, bold=False, alpha=0.15):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                       fc=fc, ec=ec, alpha=alpha, lw=1.2, zorder=1)
    p2 = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                        fc="none", ec=ec, lw=1.2, zorder=3)
    ax.add_patch(p); ax.add_patch(p2)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color="black", zorder=4, weight="bold" if bold else "normal")


def arrow(x1, y1, x2, y2, color, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, color=color, lw=lw, zorder=2))


def region_title(x, y, text, color):
    ax.text(x, y, text, ha="center", fontsize=11, weight="bold", color=color)


# ============ 左区: Multi-signal construction ============
region_title(17, 57, "Multi-signal feature construction", BLUE)
box(2, 44, 30, 9, "Behavioural features (7)\nhistorical participation / win rate /\nco-occurrence / agency volume\n(time-shifted)", BLUE, BLUE, 8)
box(2, 32, 30, 9, "Co-occurrence graph (train only)\n28,881 nodes / 550,582 pairs\nSVD-32 spectral embedding\n→ 3 project-level features", BLUE, BLUE, 8)
box(2, 20, 30, 9, "Tender-side semantics\ntitle + item descriptions (TF-IDF)\npositive-class centroid similarity\n→ 1 feature", BLUE, BLUE, 8)

# ============ 中区: Leakage-safe evaluation ============
region_title(63, 57, "Leakage-safe evaluation protocol", GREEN)
box(46, 40, 34, 12,
    "Temporal 70/30 split (by first publication)\n"
    "train-only vocabulary & centroid & graph\n"
    "history strictly time-shifted\n"
    "5 fixed seeds, fixed SVD init",
    GREEN, GREEN, 8)
box(46, 24, 34, 10, "Scoring models\nGBT (tabular)  /  LR (sparse)\n→ risk score  s_k", ORANGE, ORANGE, 8.5)
box(50, 11, 26, 8, "Screening workflow\np@50/100/500  (21–22× lift)", ORANGE, ORANGE, 8.5)

# ============ 右区: Federated deployment ============
region_title(112, 57, "Cross-agency federation", RED)
box(97, 40, 32, 12,
    "Agency shards  D_1 ... D_N\n(data not leaving, non-IID;\n8 large buyers + rest, K = 9)\nDirichlet skew α = 0.1 robust",
    RED, RED, 8)
box(100, 26, 26, 9, "Local exact LR fit\n(convex, no randomness)\n→ single-round average θ*", RED, RED, 8)
box(101, 14, 24, 7, "ΔAUC ≤ 0.0005 vs centralized\nmulti-round FedAvg converges", RED, RED, 8)

# ============ 底部横条: Label pipeline ============
box(2, 1, 128, 9.5,
    "Label pipeline (official Observatorio ChileCompra reports)\n"
    "Observatorio ChileCompra technical reports (2023)  →  name normalization (legal|commercial split, no RUT cross-check)  →  weak labels: 2,328 tenders (5 report-named firms)\n"
    "41 report-named tender codes (2021–23)  →  0 in 2025 snapshot; 11 recovered in 2022–23 panels (fixed 2025 label vintage)",
    GRAY, "#888888", 8)

# ============ 箭头 ============
arrow(32, 48.5, 46, 46, BLUE)          # features -> protocol
arrow(32, 36.5, 46, 45, BLUE)
arrow(32, 24.5, 46, 44, BLUE)
arrow(63, 40, 63, 34, GREEN)           # protocol -> models
arrow(63, 24, 63, 19, ORANGE)          # models -> screening
arrow(80, 29, 97, 45, RED)             # -> federation
arrow(113, 26, 113, 21, RED)
arrow(20, 10.5, 50, 24, GRAY, 1.2)     # labels -> training

fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(rf"D:\豆包工作\电子招投标\预实验\figures\fig1_overview.{ext}", dpi=300, bbox_inches="tight")
print("saved fig1_overview")
