"""Denominator-asymmetry dose-response + KuaiSearch Blind-Val progression
toward the USRP-Signed flagship. Clean SIGIR nomenclature, generous spacing."""
import os
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from style import OI, scale_for, clean_spines, savefig

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "fig2_asymmetry_progression.pdf")

FIG_W, FIG_H = 13.5, 6.8
scale = scale_for(FIG_W)


def pt(print_pt):
    return print_pt * scale


TITLE_FS = pt(12.2)
LABEL_FS = pt(11.2)
TICK_FS = pt(9.8)
DATA_FS = pt(9.4)
LEG_FS = pt(9.6)

fig, (axA, axB) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H), gridspec_kw={"width_ratios": [1.0, 1.55]})


def r3(x):
    return f"{x + 1e-9:.3f}".lstrip("0")


# ----------------------------------------------------------------- Panel (a)
xticks_lab = ["5x\n(1.6)", "10x\n(2.3)", "20x\n(3.0)", "40x\n(3.7)", "80x\n(4.4)", "150x\n(5.0)"]
xpos = np.arange(6)

jd_x, jd_y = [1, 3, 4, 5], [0.002, 0.016, 0.0325, 0.025]
kuai_x, kuai_y = [0, 1, 3, 4], [0.000, 0.0072, 0.0062, 0.0038]
relax_x, relax_y = [1, 3, 4, 5], [-0.009, 0.0038, 0.0052, -0.002]

axA.plot(jd_x, jd_y, "-o", color=OI["vermillion"], lw=2.6, ms=10, zorder=5,
         label=r"JDsearch ($w_g{=}0.50$): $+0.0138^{*}$")
axA.plot(kuai_x, kuai_y, "-s", color=OI["green"], lw=2.6, ms=9, zorder=5,
         label=r"KuaiSearch ($w_g{=}0.50$): $+0.0041^{*}$")
axA.plot(relax_x, relax_y, "--^", color="#6B7280", lw=2.2, ms=9, zorder=4,
         label=r"JDsearch relaxed ($w_g{=}0.05$): n.s.")
axA.plot([1, 5], [0.002 - 0.0138 * 1, 0.002 + 0.0138 * 4], "--", color=OI["vermillion"],
          alpha=0.35, lw=2.0, zorder=1)
axA.plot([0, 5], [0.0, 0.0041 * 5], "--", color=OI["green"], alpha=0.35, lw=2.0, zorder=1)
axA.axhline(0, color="#999999", linestyle=":", linewidth=1.3, zorder=0)

axA.set_xticks(xpos)
axA.set_xticklabels(xticks_lab, fontsize=TICK_FS)
axA.set_xlabel(r"Partition Ratio $|\mathcal{N}_s|/|\mathcal{O}_s|$", fontsize=LABEL_FS, labelpad=10)
axA.set_ylabel("TRAP Gain", fontsize=LABEL_FS * 0.96, labelpad=10)
axA.tick_params(axis="y", labelsize=TICK_FS)
axA.set_ylim(-0.017, 0.052)
axA.set_title("(a) Asymmetry\nDose-Response", fontsize=TITLE_FS, fontweight="bold", pad=10)
axA.legend(loc="upper left", frameon=True, framealpha=0.96, fontsize=LEG_FS * 0.72,
           handlelength=1.5, labelspacing=0.7, borderaxespad=0.5)
clean_spines(axA)
axA.grid(axis="y", color="#E5E5E5", linewidth=0.7, zorder=0)

# ----------------------------------------------------------------- Panel (b)
labels = ["Pop+BM25", "Mem+Pop", "USRP-Tab", "CatBoost (Core-37)", "USRP-Sem +Jina",
          "USRP-Click", "CatBoost (Full-660d)", "DCN-v2 (Full-660d)", "USRP-Signed",
          "+ESMM", "+Pairformer", "+Aux-35"]
v3s = [0.3222, 0.3477, 0.3601, 0.3613, 0.3722, 0.3756, 0.3709, 0.3716, 0.3770, 0.3769, 0.3786, 0.3784]
ens3 = [None, None, None, 0.3615, 0.3736, 0.3770, 0.3707, 0.3736, 0.3784, 0.3782, 0.3794, 0.3800]
std = [0.0, 0.0, 0.0, 0.0001, 0.0006, 0.0007, 0.0004, 0.0020, 0.0009, 0.0009, 0.0005, 0.0006]
trap = [None, 0.1353, None, 0.1554, 0.1735, 0.1784, 0.1691, 0.1743, 0.1873, 0.1887, 0.1860, 0.1861]
colors = ["#C9CDD3", OI["orange"], "#6B7280", "#6B7280", "#2E8B7A", "#1C5F52",
          OI["blue"], "#1C5A94", OI["vermillion"], "#D44060", "#A8102C", "#7A0F28"]

xB = np.arange(len(labels))
axB.bar(xB, v3s, yerr=std, color=colors, width=0.68, edgecolor="#222222", linewidth=0.7,
        zorder=3, capsize=3, error_kw={"linewidth": 1.2, "zorder": 5})

# value labels placed above the (bar + errorbar + diamond) stack, rotated
# vertical so 12 closely-packed bars never touch each other
for i, (x, v) in enumerate(zip(xB, v3s)):
    top = max(v + std[i], ens3[i] if ens3[i] is not None else 0)
    axB.text(x, top + 0.0075, r3(v), ha="center", va="bottom", rotation=90,
              fontsize=DATA_FS * 0.86, fontweight="bold" if i >= 8 else "normal", zorder=6)

for i, (x, e) in enumerate(zip(xB, ens3)):
    if e is None:
        continue
    axB.plot(x, e, marker="D", markersize=10, markerfacecolor=OI["yellow"],
              markeredgecolor="#333333", markeredgewidth=1.0, zorder=7)

for i, (x, t) in enumerate(zip(xB, trap)):
    if t is None:
        continue
    axB.text(x, 0.3075, f"T:{r3(t)}", ha="center", va="bottom", rotation=90,
              fontsize=DATA_FS * 0.64, color="white", fontweight="bold", zorder=6)

# shaded group backgrounds
axB.axvspan(5.5, 7.5, color=OI["blue"], alpha=0.08, zorder=0)
axB.axvspan(7.5, 11.5, color=OI["vermillion"], alpha=0.08, zorder=0)

diamond_handle = plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=OI["yellow"],
                             markeredgecolor="#333333", markersize=9, label="Ens-3")
bar_handle = plt.Rectangle((0, 0), 1, 1, fc="#6B7280", ec="#222222", label="3-Seed Mean")
blue_handle = plt.Rectangle((0, 0), 1, 1, fc=OI["blue"], alpha=0.25, label="Full-660d Baselines")
red_handle = plt.Rectangle((0, 0), 1, 1, fc=OI["vermillion"], alpha=0.25,
                            label="USRP-Signed Family")
axB.legend(handles=[diamond_handle, bar_handle, blue_handle, red_handle], loc="lower center",
           frameon=False, fontsize=LEG_FS * 0.88, bbox_to_anchor=(0.56, 1.0), ncol=4,
           columnspacing=1.1, handletextpad=0.4)

axB.set_xticks(xB)
axB.set_xticklabels(labels, fontsize=TICK_FS * 0.78, rotation=38, ha="right",
                     rotation_mode="anchor")
axB.set_ylabel("ALL MRR (Blind-Val)", fontsize=LABEL_FS, labelpad=10)
axB.tick_params(axis="y", labelsize=TICK_FS)
axB.tick_params(axis="x", pad=3)
axB.set_ylim(0.305, 0.412)
axB.set_title("(b) KuaiSearch Blind-Val Progression ($n{=}15{,}738$)",
              fontsize=TITLE_FS * 0.92, fontweight="bold", pad=42)
clean_spines(axB)
axB.grid(axis="y", color="#E5E5E5", linewidth=0.7, zorder=0)

plt.subplots_adjust(wspace=0.46, bottom=0.32, top=0.64, left=0.085, right=0.985)
savefig(fig, OUT)
