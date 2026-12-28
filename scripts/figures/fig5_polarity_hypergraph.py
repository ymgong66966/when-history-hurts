"""Signed-feedback polarity forensics + HyperSlate long-slate rescue vs MMR.

Values from main.tex Section 5.2 (5-arm polarity ablation, Dev-Diag) and
Section 8.3 (HyperSlate vs post-hoc MMR metric deltas).

Both comparison brackets in panel (a) are drawn strictly above every bar
number, so no connector ever crosses a bar or a digit.
"""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from style import (OI, clean_spines, savefig, overlap_report, axes_widths,
                   PRINT_WIDTH_087)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "fig5_polarity_hypergraph.pdf")

FIG_W, FIG_H = 14.5, 3.745
SCALE = FIG_W / PRINT_WIDTH_087          # 2.381


def pt(printed_pt):
    return printed_pt * SCALE


TITLE_FS = pt(8.2)
SUB_FS = pt(6.6)
LABEL_FS = pt(7.2)
TICK_FS = pt(6.5)
DATA_FS = pt(6.6)
NOTE_FS = pt(6.0)
LEG_FS = pt(6.0)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))

GREEN = OI["green"]
VERM = OI["vermillion"]

# ----------------------------------------------------------------- Panel (a)
arms = ["Positive-Only\nAttention", "Mixed Signed\nSoftmax",
        "Dual-Polarity\nDecoupled"]
trap = [0.1756, 0.1716, 0.2064]
colors_trap = [OI["blue"], OI["gray"], GREEN]

A_LO, A_HI = 0.140, 0.274
xA = np.arange(3)
axA.bar(xA, trap, width=0.46, color=colors_trap, edgecolor="#222222",
        linewidth=0.9, zorder=3)
for x, v in zip(xA, trap):
    axA.text(x, v + 0.0016, f"{v:.4f}", ha="center", va="bottom",
             fontsize=DATA_FS, fontweight="bold", color="#111111", zorder=5)


def bracket(ax, x0, x1, y_top, leg, text, color, fs):
    """Inverted-U comparison bracket drawn entirely above the bar numbers."""
    ax.plot([x0, x0, x1, x1], [y_top - leg, y_top, y_top, y_top - leg],
            color=color, lw=1.5, solid_capstyle="round", zorder=4,
            clip_on=False)
    ax.text((x0 + x1) / 2.0, y_top + 0.0022, text, ha="center", va="bottom",
            fontsize=fs, color=color, fontweight="bold", zorder=5)


bracket(axA, 0, 1, 0.1950, 0.0040, "\u221251 bps ALL", VERM, NOTE_FS)
bracket(axA, 0, 2, 0.2265, 0.0040, "+308 bps TRAP vs. positive-only",
        GREEN, NOTE_FS)

axA.text(1.0, A_HI - 0.002,
         "TRAP distractors: 91.7% clicked-but-unbought vs.\n"
         "only 45.1% for true repurchase targets",
         ha="center", va="top", fontsize=NOTE_FS, color="#333333",
         linespacing=1.3,
         bbox=dict(boxstyle="round,pad=0.34", fc="#FFF7E6", ec=OI["orange"],
                   lw=0.9))

axA.set_xticks(xA)
axA.set_xticklabels(arms, fontsize=TICK_FS, linespacing=1.25)
axA.set_ylabel("TRAP conflict-slice MRR", fontsize=LABEL_FS, labelpad=4)
axA.tick_params(axis="y", labelsize=TICK_FS, pad=1.5, length=3)
axA.tick_params(axis="x", pad=3, length=0)
axA.set_xlim(-0.6, 2.6)
axA.set_ylim(A_LO, A_HI)
axA.yaxis.set_major_locator(MultipleLocator(0.02))
axA.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axA.set_title("(a) Polarity Cancellation Forensics", fontsize=TITLE_FS,
              fontweight="bold", pad=10)
clean_spines(axA)
axA.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)

# ----------------------------------------------------------------- Panel (b)
rows = [
    ("ALL R@20",        102, GREEN, True),
    ("M>64 R@20",       188, GREEN, False),
    ("Tail MRR (>64)",  163, GREEN, True),
    ("Tail R@20 (>64)", 583, GREEN, True),
    ("ALL R@10",        -30, VERM, True),
    ("M>30 R@10",      -102, VERM, True),
]
ypos = np.arange(len(rows))[::-1]
vals = [r[1] for r in rows]
cols = [r[2] for r in rows]
labs = [r[0] for r in rows]
starred = [r[3] for r in rows]

axB.barh(ypos, vals, color=cols, height=0.54, edgecolor="#222222",
         linewidth=0.9, zorder=3)
axB.axvline(0, color="#333333", linewidth=1.1, zorder=2)
for y, v, st in zip(ypos, vals, starred):
    pad = 22 if v >= 0 else -22
    ha = "left" if v >= 0 else "right"
    txt = f"{v:+d}".replace("-", "\u2212") + f" bps{'*' if st else ''}"
    axB.text(v + pad, y, txt, ha=ha, va="center",
             fontsize=DATA_FS, fontweight="bold", color="#111111", zorder=5)

axB.set_yticks(ypos)
axB.set_yticklabels(labs, fontsize=TICK_FS)
axB.set_xlabel("Metric change vs. static Top-64 truncation (bps)",
               fontsize=LABEL_FS, labelpad=3)
axB.tick_params(axis="x", labelsize=TICK_FS, pad=1.5, length=3)
axB.tick_params(axis="y", length=0, pad=2.5)
axB.set_xlim(-390, 770)
axB.set_ylim(-0.62, 5.58)
axB.xaxis.set_major_locator(MultipleLocator(250))
axB.set_title("(b) HyperSlate vs. Post-Hoc MMR", fontsize=TITLE_FS,
              fontweight="bold", pad=36)
axB.text(0.5, 1.012,
         "$M{>}64$ coverage: 61.9% $\\to$ 89.7%    ($^{*}p{<}0.05$)",
         transform=axB.transAxes, ha="center", va="bottom", fontsize=SUB_FS,
         color="#333333", fontweight="bold")
clean_spines(axB, keep=("bottom",))
axB.grid(axis="x", color="#E8E8E8", linewidth=0.6, zorder=0)

handles = [plt.Rectangle((0, 0), 1, 1, fc=GREEN, ec="#222222", lw=0.8,
                         label="HyperSlate (uncapped $O(M\\!\\cdot\\!K)$)"),
           plt.Rectangle((0, 0), 1, 1, fc=VERM, ec="#222222", lw=0.8,
                         label="Post-Hoc MMR")]
axB.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.96,
           edgecolor="#D6D6D6", fontsize=LEG_FS, handlelength=1.1, ncol=1,
           labelspacing=0.4, borderpad=0.5, handletextpad=0.4)

plt.subplots_adjust(wspace=0.30, bottom=0.165, top=0.845, left=0.072,
                    right=0.995)

axes_widths(fig, "fig5")
overlap_report(fig, "fig5")
savefig(fig, OUT)
