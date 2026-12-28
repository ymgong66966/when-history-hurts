"""LLM scaling paradox / residual null map + ALL-vs-TRAP Pareto frontier.

All numbers are KuaiSearch Dev-Diag, taken verbatim from main.tex Sections 8.1
and 8.2 (CausalLM LoRA sweep, frozen decoupled encoders, IC-Arbiter-7B).

Panel (b) carries only Pareto-relevant / reference points. The five upper-right
USRP variants live inside a span of 0.012 ALL MRR -- about 22 printed points --
so no in-place text can be attached to them without collisions; they are keyed
by a compact marker legend above the panel instead of leader lines.
"""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator
from style import (OI, clean_spines, savefig, overlap_report, legend_fits,
                   axes_widths, PRINT_WIDTH_087)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "fig4_llm_scaling_pareto.pdf")

FIG_W, FIG_H = 14.5, 4.47
SCALE = FIG_W / PRINT_WIDTH_087          # 2.381


def pt(printed_pt):
    return printed_pt * SCALE


TITLE_FS = pt(8.2)
LABEL_FS = pt(7.2)
TICK_FS = pt(6.2)
DATA_FS = pt(6.0)
LEG_FS = pt(5.0)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))

GREEN = OI["green"]
ORANGE = OI["vermillion"]
BLUE = OI["blue"]
PURPLE = OI["purple"]
STAR = "#7A0F28"
SLATE = "#3C4654"

# ----------------------------------------------------------------- Panel (a)
xcat = ["24M", "118M", "568M", "3B\u20134B", "7B\u20138B", "14B"]
xpos = np.arange(len(xcat))

# Joint CausalLM LoRA + fast tabular head: 0.0000 scaling slope.
causal_x, causal_y = [0, 3, 4, 5], [0.3541, 0.3564, 0.3549, 0.3546]
# Frozen decoupled encoders: E5-small -> Qwen3-4B -> Qwen3-8B.
dec_x, dec_y = [1, 3.80, 4.20], [0.3677, 0.3698, 0.3707]
# Residual rerankers atop USRP-Signed: gamma -> 0 (null result).
res_x, res_y = [2.0, 3.40, 4.70, 5.25], [0.3810, 0.3807, 0.3808, 0.3818]

axA.axhline(0.3820, color=STAR, linestyle=":", linewidth=1.5, zorder=1)
axA.axhline(0.3564, color="#8A8A8A", linestyle="-.", linewidth=1.3, zorder=1)

axA.plot(causal_x, causal_y, "o--", color=ORANGE, lw=2.0, ms=8, zorder=5,
         label="CausalLM LoRA (flat)")
axA.plot(dec_x, dec_y, "s-", color=GREEN, lw=2.2, ms=8, zorder=5,
         label="Decoupled Encoder")
axA.plot(res_x, res_y, "x", color=PURPLE, ms=10, mew=2.3, zorder=6,
         linestyle="none", label=r"Residual FT ($\gamma\!\to\!0$)")
axA.plot([4.30], [0.3749], "^", color=BLUE, ms=10, mec="#333333", mew=0.7,
         zorder=6, linestyle="none", label="USRP-Click")
axA.plot([4.05], [0.3814], "*", color=STAR, ms=17, mec="#333333", mew=0.8,
         zorder=7, linestyle="none", label="USRP-Signed")

axA.annotate("118M  .3677", (1, 0.3677), xytext=(1, 0.3700), ha="center",
             va="bottom", fontsize=DATA_FS, color=GREEN, fontweight="bold")
axA.annotate("4B  .3698", (3.80, 0.3698), xytext=(3.68, 0.3672), ha="center",
             va="top", fontsize=DATA_FS, color=GREEN, fontweight="bold")
axA.annotate("8B  .3707", (4.20, 0.3707), xytext=(4.72, 0.3707), ha="left",
             va="center", fontsize=DATA_FS, color=GREEN, fontweight="bold")
axA.text(-0.46, 0.3862, "USRP-Signed Ens-3 ceiling 0.3820", fontsize=DATA_FS,
         color=STAR, fontweight="bold", ha="left", va="center")
axA.text(-0.46, 0.3502, "CatBoost (Core-37d) / BGE-M3 floor 0.3564",
         fontsize=DATA_FS, color="#6E6E6E", fontweight="bold", ha="left",
         va="center")

axA.set_xticks(xpos)
axA.set_xticklabels(xcat, fontsize=TICK_FS)
axA.set_xlabel("Backbone scale (log)", fontsize=LABEL_FS, labelpad=3)
axA.set_ylabel("ALL MRR (Dev-Diag)", fontsize=LABEL_FS, labelpad=4)
axA.tick_params(axis="y", labelsize=TICK_FS, pad=1.5, length=3)
axA.tick_params(axis="x", pad=2.0, length=3)
axA.set_xlim(-0.55, 5.72)
axA.set_ylim(0.3475, 0.3885)
axA.yaxis.set_major_locator(MultipleLocator(0.01))
axA.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
clean_spines(axA)
axA.grid(axis="y", color="#E8E8E8", linewidth=0.6, zorder=0)
axA.set_title("(a) LLM Scaling Paradox and Residual Shrinkage",
              fontsize=TITLE_FS, fontweight="bold", pad=52)
legA = axA.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015),
                  frameon=False, fontsize=LEG_FS, ncol=3, columnspacing=0.8,
                  borderaxespad=0.0, handlelength=1.2, labelspacing=0.35,
                  handletextpad=0.3)

# ----------------------------------------------------------------- Panel (b)
# name -> (ALL MRR, TRAP MRR, marker, markersize, colour)
PTS = [
    ("Qwen3-Reranker-8B (Zero-Shot)", 0.3120, 0.2293, "D", 9, GREEN),
    ("No-History (Core-37d)",         0.3230, 0.2185, "^", 9, SLATE),
    ("Mem+Pop",                       0.3424, 0.1370, "o", 8, OI["orange"]),
    ("CatBoost (Core-37d)",           0.3564, 0.1554, "s", 8, SLATE),
    ("DCN-v2 (Full-660d)",            0.3718, 0.1743, "s", 8, BLUE),
    ("USRP-Click",                    0.3749, 0.1784, "o", 8, ORANGE),
    ("USRP-TRAP",                     0.3694, 0.1907, "P", 10, "#B2182B"),
    ("USRP-Click + IC-Arbiter-7B",    0.3754, 0.1981, "D", 9, PURPLE),
    ("USRP-Signed",                   0.3814, 0.1874, "*", 15, STAR),
]
PT = {p[0]: p for p in PTS}

# True Pareto frontier: the points no other point dominates on both axes.
frontier = ["Qwen3-Reranker-8B (Zero-Shot)", "No-History (Core-37d)",
            "USRP-Click + IC-Arbiter-7B", "USRP-Signed"]
axB.plot([PT[n][1] for n in frontier], [PT[n][2] for n in frontier], "-",
         color="#F0A7B4", lw=2.4, zorder=1, solid_capstyle="round")

for name, x, y, m, ms, c in PTS:
    axB.plot([x], [y], marker=m, color=c, ms=ms, mec="#333333", mew=0.7,
             zorder=5, linestyle="none")

# Direct, adjacent text for the four well-separated points: no leader lines.
axB.text(0.3146, 0.2320, "Qwen3-Reranker-8B\n(Zero-Shot)", fontsize=DATA_FS,
         color=GREEN, fontweight="bold", ha="left", va="center",
         linespacing=1.2)
axB.text(0.3230, 0.2125, "No-History\n(Core-37d)", fontsize=DATA_FS,
         color=SLATE, fontweight="bold", ha="center", va="top",
         linespacing=1.2)
axB.text(0.3440, 0.1370, "Mem+Pop", fontsize=DATA_FS, color="#B07800",
         fontweight="bold", ha="left", va="center")
axB.text(0.3546, 0.1554, "CatBoost (Core-37d)", fontsize=DATA_FS, color=SLATE,
         fontweight="bold", ha="right", va="center")

cluster = ["USRP-Click + IC-Arbiter-7B", "USRP-Signed", "USRP-TRAP",
           "USRP-Click", "DCN-v2 (Full-660d)"]
handles = [plt.Line2D([], [], marker=PT[n][3], color=PT[n][5], ms=PT[n][4],
                      mec="#333333", mew=0.7, linestyle="none", label=n)
           for n in cluster]
handles.append(plt.Line2D([], [], color="#F0A7B4", lw=2.4,
                          label="Pareto frontier"))

axB.set_xlabel("Overall ALL MRR (Dev-Diag)", fontsize=LABEL_FS, labelpad=3)
axB.set_ylabel("TRAP conflict-slice MRR", fontsize=LABEL_FS, labelpad=4)
axB.tick_params(axis="both", labelsize=TICK_FS, pad=1.5, length=3)
axB.set_xlim(0.302, 0.394)
axB.set_ylim(0.125, 0.246)
axB.xaxis.set_major_locator(MultipleLocator(0.02))
axB.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axB.yaxis.set_major_locator(MultipleLocator(0.02))
axB.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
axB.set_title("(b) ALL vs. TRAP Pareto Frontier", fontsize=TITLE_FS,
              fontweight="bold", pad=52)
legB = axB.legend(handles=handles, loc="lower center",
                  bbox_to_anchor=(0.5, 1.015), frameon=False, fontsize=LEG_FS,
                  ncol=3, columnspacing=0.8, borderaxespad=0.0,
                  handlelength=1.2, labelspacing=0.35, handletextpad=0.3)
clean_spines(axB)
axB.grid(color="#E8E8E8", linewidth=0.6, zorder=0)

plt.subplots_adjust(wspace=0.32, bottom=0.155, top=0.748, left=0.062,
                    right=0.995)

axes_widths(fig, "fig4")
legend_fits(axA, legA, "fig4-a")
legend_fits(axB, legB, "fig4-b")
overlap_report(fig, "fig4")
savefig(fig, OUT)
