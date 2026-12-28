"""Cross-benchmark reality check + TRAP recovery (3 panels).

Every value is taken verbatim from main.tex:
  (a) KuaiSearch Blind-Test   -> Table tab:kuai_test
  (b) JDsearch Unseen-User    -> Table tab:cross_bench Panel A
  (c) TRAP MRR                -> tab:kuai_holdout (Blind-Val), tab:cross_bench A/B

Layout rule: the figure is authored at FIG_W inches but printed at
0.87*\\textwidth = 6.09 in, so every font size is declared in *printed* points
via pt() and the geometry is checked against printed point budgets.
"""
import os
from decimal import Decimal, ROUND_HALF_UP

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from style import (OI, clean_spines, savefig, overlap_report, legend_fits,
                   axes_widths, PRINT_WIDTH_087)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "fig3_reality_check_trap.pdf")

FIG_W, FIG_H = 15.5, 3.84
SCALE = FIG_W / PRINT_WIDTH_087          # 2.545


def pt(printed_pt):
    """Declare a font size in points *as printed on paper*."""
    return printed_pt * SCALE


def num(v, nd=4):
    """Round-half-up to nd places and drop the leading zero (".309")."""
    q = Decimal(str(v)).quantize(Decimal("1." + "0" * nd), rounding=ROUND_HALF_UP)
    return str(q).lstrip("0")


TITLE_FS = pt(8.0)
LABEL_FS = pt(7.2)
TICK_FS = pt(5.6)
GROUP_FS = pt(6.0)
DATA_FS = pt(5.8)
DATA_C_FS = pt(5.4)
REF_FS = pt(5.6)
PCT_FS = pt(4.8)
LEG_FS = pt(4.9)

fig, (axA, axB, axC) = plt.subplots(
    1, 3, figsize=(FIG_W, FIG_H),
    gridspec_kw=dict(width_ratios=[1.2, 1.2, 1.1]))

gray_pub = "#9CA3AF"
gray_light = "#C9CDD3"
gray_ind = "#495464"
blue_ind = OI["blue"]
teal_ours = OI["green"]
red_ours = "#B2182B"
orange = OI["orange"]


def ranked_panel(ax, labels, vals, colors, bolds, ref_val, ref_text, ylim,
                 title):
    x = np.arange(len(labels))
    ax.bar(x, vals, color=colors, width=0.62, edgecolor="#222222",
           linewidth=0.6, zorder=3)
    span = ylim[1] - ylim[0]
    for xi, v, b in zip(x, vals, bolds):
        ax.text(xi, v + 0.013 * span, num(v), ha="left",
                va="center_baseline", rotation=90, rotation_mode="anchor",
                fontsize=DATA_FS, fontweight="bold" if b else "normal",
                color="#111111", zorder=4)
    ax.axhline(ref_val, color=orange, linestyle="--", linewidth=1.5, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=38, ha="right",
                       rotation_mode="anchor", fontsize=TICK_FS)
    ax.set_ylabel("ALL MRR (3-seed)", fontsize=LABEL_FS, labelpad=4)
    ax.tick_params(axis="y", labelsize=TICK_FS, pad=1.5, length=3)
    ax.tick_params(axis="x", pad=2.0, length=0)
    ax.set_xlim(-0.80, len(labels) - 0.20)
    ax.set_ylim(*ylim)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.set_title(title, fontsize=TITLE_FS, fontweight="bold", pad=8)
    clean_spines(ax)
    ax.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
    ax.text(-0.70, ylim[1] - 0.030 * span, ref_text, fontsize=REF_FS,
            color="#B07800", fontweight="bold", ha="left", va="top",
            linespacing=1.25)


# ----------------------------------------------------------------- Panel (a)
labelsA = ["ZAM '19", "TIFU-KNN", "TEM '20", "RepeatNet", "Mem+Pop",
           "SIM '20", "CatBoost 37d", "DCN-v2 660d", "CatBoost 660d",
           "USRP-Click", "USRP-Signed"]
valsA = [0.3027, 0.3046, 0.3066, 0.3410, 0.3577, 0.3654, 0.3732, 0.3823,
         0.3837, 0.3852, 0.3892]
colorsA = [gray_pub, gray_pub, gray_pub, gray_light, orange, gray_ind,
           gray_ind, blue_ind, blue_ind, teal_ours, red_ours]
boldsA = [False] * 9 + [True, True]
ranked_panel(axA, labelsA, valsA, colorsA, boldsA, 0.3577,
             "Mem+Pop\nfloor .358", (0.29, 0.452),
             "(a) KuaiSearch Blind-Test")

# ----------------------------------------------------------------- Panel (b)
labelsB = ["RepeatNet", "UnifiedSSR+", "OOU Pop", "Mem+Pop 24h", "SIM 39d",
           "DCN-v2 39d", "USRP-List 39d", "CatBoost 133d", "DCN-v2 133d",
           "USRP-List 133d", "USRP-Pairformer"]
valsB = [0.2609, 0.3085, 0.3324, 0.3516, 0.3874, 0.3979, 0.4050, 0.4070,
         0.4140, 0.4207, 0.4219]
colorsB = [gray_pub, gray_pub, gray_light, orange, gray_ind, gray_ind,
           teal_ours, blue_ind, blue_ind, red_ours, red_ours]
boldsB = [False] * 9 + [True, True]
ranked_panel(axB, labelsB, valsB, colorsB, boldsB, 0.3516,
             "Mem+Pop\nfloor .352", (0.24, 0.512),
             "(b) JDsearch Unseen-User")

# ----------------------------------------------------------------- Panel (c)
groups = ["KuaiSearch", "JDsearch", "Instacart-v2"]
no_hist = [0.2045, 0.3018, 0.2292]     # same-architecture No-History controls
mem_pop = [0.1353, 0.1552, 0.0912]     # Mem+Pop / FreqMem+Pop heuristic floors
ours = [0.1873, 0.2437, 0.2478]        # USRP-Signed / USRP-Listwise
pct = ["\u221234%", "\u221249%", "\u221260%"]

xC = np.arange(3, dtype=float)
off = 0.25
bw = 0.23
C_TOP = 0.43
mem_red = "#E35252"

axC.bar(xC - off, no_hist, width=bw, color=gray_ind, edgecolor="#222222",
        linewidth=0.6, zorder=3)
axC.bar(xC, mem_pop, width=bw, color=mem_red, edgecolor="#222222",
        linewidth=0.6, zorder=3)
axC.bar(xC + off, ours, width=bw, color=red_ours, edgecolor="#222222",
        linewidth=0.6, zorder=3)

def bar_num(x, v, color, bold):
    axC.text(x, v + 0.009, num(v), ha="left", va="center_baseline", rotation=90,
             rotation_mode="anchor", fontsize=DATA_C_FS, color=color,
             fontweight="bold" if bold else "normal", zorder=4)


for x, v in zip(xC - off, no_hist):
    bar_num(x, v, "#111111", False)
for x, v, p in zip(xC, mem_pop, pct):
    axC.text(x, v + 0.009, f"{num(v)} ({p})", ha="left", va="center_baseline",
             rotation=90, rotation_mode="anchor", fontsize=DATA_C_FS,
             color="#8A1414", fontweight="bold", zorder=4)
for x, v in zip(xC + off, ours):
    bar_num(x, v, "#111111", True)

axC.set_xticks(xC)
axC.set_xticklabels(groups, fontsize=GROUP_FS)
axC.set_ylabel("TRAP MRR", fontsize=LABEL_FS, labelpad=4)
axC.tick_params(axis="y", labelsize=TICK_FS, pad=1.5, length=3)
axC.tick_params(axis="x", pad=3, length=0)
axC.set_xlim(-0.6, 2.6)
axC.set_ylim(0, C_TOP)
axC.yaxis.set_major_locator(MultipleLocator(0.10))
axC.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axC.set_title("(c) TRAP Recovery", fontsize=TITLE_FS, fontweight="bold",
              pad=30)
clean_spines(axC)
axC.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)

leg_items = [("No-History", gray_ind), ("Mem+Pop", mem_red),
             ("USRP (ours)", red_ours)]
handles = [plt.Rectangle((0, 0), 1, 1, fc=c, ec="#222222", lw=0.6)
           for _, c in leg_items]
legC = axC.legend(handles, [t for t, _ in leg_items], loc="lower center",
                  bbox_to_anchor=(0.5, 1.005), frameon=False,
                  fontsize=LEG_FS, ncol=3, handlelength=0.8,
                  handletextpad=0.25, columnspacing=0.5, borderaxespad=0.0)

plt.subplots_adjust(wspace=0.30, bottom=0.277, top=0.875, left=0.085,
                    right=0.995)

axes_widths(fig, "fig3")
legend_fits(axC, legC, "fig3-c")
overlap_report(fig, "fig3")
savefig(fig, OUT)
