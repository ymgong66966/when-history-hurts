"""Figure 1: schematic overview (replaces raster PNG with a vector diagram).

Nomenclature: all internal codenames replaced per nomenclature_map.md.
Fonts: every multiplier raised so the smallest rendered text clears the
>=8pt (secondary) / >=8.5pt (body) print-size floor once LaTeX shrinks
this figure to \\textwidth. Vertical layout computed top-down with an
explicit clearance budget per text line so no header ever overlaps the
box beneath it.
"""
import os
import textwrap
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import OI, scale_for, apply_fonts, savefig

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figures", "fig1_overview.pdf")

FIG_W, FIG_H = 12.6, 6.3
scale = scale_for(FIG_W)
base = apply_fonts(scale, base_pt=12.3)
# `base` maps 1:1 to a final printed pt size of 12.3 once LaTeX shrinks this
# figure to \textwidth=7in (see style.py). fontsize=base*X renders at a
# final X*12.3 pt. Floor used throughout: 0.66 -> 8.12pt (secondary,
# always >=8), 0.70 -> 8.61pt (body, always >=8.5).

fig, (axL, axR) = plt.subplots(1, 2, figsize=(FIG_W, FIG_H))
for ax in (axL, axR):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")


def wrap(text, chars):
    return "\n".join(textwrap.wrap(text, width=chars, break_long_words=False))


def box(ax, x, y, w, h, text, fc, ec="#333333", fontsize=None, fontweight="bold",
        textcolor="black", zorder=3, lw=1.3, chars=None):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(p)
    fs = fontsize or base * 0.70
    t = wrap(text, chars) if chars else text
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center",
            fontsize=fs, fontweight=fontweight, color=textcolor,
            zorder=zorder + 1, linespacing=1.3)
    return p


def arrow(ax, p0, p1, color="#333333", lw=1.8, connectionstyle="arc3,rad=0.0"):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", color=color, lw=lw, mutation_scale=15,
                         connectionstyle=connectionstyle, zorder=2, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


# ================================================================= Panel (a)
axL.text(5.0, 9.95, "(a) Why Standard Personalization Fails on TRAP", ha="center", va="top",
          fontsize=base * 0.76, fontweight="bold", zorder=10)

box(axL, 0.2, 8.30, 9.6, 0.95, "TRAP slate: 1 seen distractor mixed with 49 new candidates",
    fc="#FDECEA", ec=OI["vermillion"], fontsize=base * 0.70, chars=46)

axL.text(0.15, 7.95, "(i) Disjoint-Simplex MoE splits the slate", ha="left", va="top",
          fontsize=base * 0.72, fontweight="bold")
box(axL, 0.2, 6.10, 2.55, 1.20, r"$\mathcal{O}_s$ (seen)" + "\n" + r"$|\mathcal{O}_s|=1$",
    fc=OI["orange"], fontsize=base * 0.68)
box(axL, 2.95, 6.10, 6.85, 1.20, r"$\mathcal{N}_s$ (new), $|\mathcal{N}_s|=49$",
    fc=OI["sky"], fontsize=base * 0.70)
axL.text(5.0, 5.95,
          wrap("80% explore gate: 1 old item keeps 20% mass while 49 new "
               "items split the remaining 80% (~1.6% each).", 50),
          ha="center", va="top", fontsize=base * 0.66, color="#333333", style="italic",
          linespacing=1.35)
box(axL, 0.9, 3.85, 8.2, 0.85, r"$\log(|\mathcal{N}_s|/|\mathcal{O}_s|)=3.89$ nats rank reversal",
    fc="none", ec=OI["vermillion"], fontsize=base * 0.70, textcolor=OI["vermillion"])

axL.text(0.15, 3.50, "(ii) Positive-Only History conflates signals", ha="left", va="top",
          fontsize=base * 0.72, fontweight="bold", zorder=10)
box(axL, 0.2, 1.90, 9.6, 0.95, "All past clicks treated as equal loyalty signal",
    fc="#FFF7E6", ec=OI["orange"], fontsize=base * 0.70, chars=40)
box(axL, 0.2, 0.15, 9.6, 1.60,
    wrap("91.7% of TRAP distractors were clicked-but-not-bought "
         "(rejected curiosity), vs. 45.1% of true repurchase targets with "
         "an unbought click \u2014 loyalty and curiosity are confounded.", 46),
    fc="none", ec=OI["orange"], fontsize=base * 0.66, fontweight="normal")

# ================================================================= Panel (b)
axR.text(5.0, 9.95, "(b) USRP Architecture (Ours)", ha="center", va="top",
          fontsize=base * 0.76, fontweight="bold", zorder=10)

stream_h = 1.55
stream_y0 = 7.70
streams = [
    "Signed\nDynamics",
    "Decoupled Frozen\nSemantics",
    "650k-Click\nPretraining",
]
colors3 = [OI["sky"], OI["green"], OI["purple"]]
sx, sw, gap = 0.2, 3.03, 0.19
for i, txt in enumerate(streams):
    x = sx + i * (sw + gap)
    box(axR, x, stream_y0, sw, stream_h, txt, fc=colors3[i], fontsize=base * 0.68, textcolor="white")
    arrow(axR, (x + sw / 2, stream_y0), (5.0, 7.35))

box(axR, 0.2, 5.95, 9.6, 1.4, "2-Layer Bidirectional Listwise\nSet Attention (ID-Free, Full Uncapped Slate)",
    fc="#E8E8E8", ec="#333333", fontsize=base * 0.70)
arrow(axR, (5.0, 5.95), (5.0, 5.65))

box(axR, 0.9, 4.35, 8.2, 1.3, "ONE Unified Global Softmax\n(zero denominator asymmetry)",
    fc=OI["blue"], fontsize=base * 0.72, textcolor="white")
arrow(axR, (5.0, 4.35), (5.0, 4.05))

box(axR, 0.2, 0.15, 9.6, 3.90,
    "Recovers 75%\u201377% of KuaiSearch TRAP\ncollapse inside one ranker, without hurting ALL MRR",
    fc="#E6F4EA", ec=OI["green"], fontsize=base * 0.70, fontweight="bold")

plt.subplots_adjust(wspace=0.22, top=0.97, bottom=0.02, left=0.01, right=0.99)
savefig(fig, OUT)
