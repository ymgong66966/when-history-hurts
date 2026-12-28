#!/usr/bin/env python3
"""Publication-grade 4-panel full-width vector Figure 1 prototype for SIGIR 2027 (USRP-Signed).
Layout: 2 rows x 2 columns (exact 1.8:1 canvas-to-print scale: 12.6 x 6.95 in -> 7.0 x 3.86 in).
Enforces programmatic zero text-to-text collisions AND zero sub-box/panel overflows.

Note: Production `paper/figures/fig1_overview.pdf` (commit eeac35d) embeds the conceptual
illustration `fig1_gpt_v4.png` archived alongside this script.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "figures"

# Cohesive SIGIR / Nature colorblind-safe palette
INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
NAVY = "#1E293B"
BLUE = "#005AB5"
BLUE_BG = "#EFF6FF"
BLUE_BD = "#93C5FD"
TEAL = "#0F766E"
TEAL_DARK = "#115E59"
TEAL_BG = "#F0FDFA"
TEAL_BD = "#5EEAD4"
RED = "#C83E2B"
RED_BG = "#FEF2F2"
RED_BD = "#FCA5A5"
AMBER = "#B45309"
AMBER_BG = "#FFFBEB"
AMBER_BD = "#FCD34D"
GREEN = "#15803D"
GREEN_BG = "#F0FDF4"
GREEN_BD = "#86EFAC"
PURPLE = "#5B21B6"
PURPLE_BG = "#F5F3FF"
PURPLE_BD = "#C4B5FD"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=BORDER, lw=1.1, r=1.0, z=2, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.45, rad=0.0, z=4, ms=11):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={ms*0.52},head_width={ms*0.30}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=z,
    )
    ax.add_patch(a)
    return a


def audit_figure(fig, box_checks: list[tuple]) -> tuple[list, list, list]:
    """Checks:
    1) Zero text-to-text collisions across the entire figure;
    2) Zero text spilling outside its axis;
    3) Zero text spilling outside its registered parent box (with inner margin).
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    ax_overflows = []
    box_overflows = []

    for idx, ax in enumerate(fig.axes):
        ax_bb = ax.get_window_extent(renderer=renderer)
        for t in ax.texts:
            s = t.get_text().strip()
            if not s:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if (bb.x0 < ax_bb.x0 + 3) or (bb.x1 > ax_bb.x1 - 3) or (bb.y0 < ax_bb.y0 + 3) or (bb.y1 > ax_bb.y1 - 3):
                ax_overflows.append(f"ax[{idx}] overflow: {s.replace(chr(10), ' ')!r}")
            boxes.append((s.replace("\n", " "), bb.x0 + 1, bb.y0 + 1, bb.x1 - 1, bb.y1 - 1))

    for ax, text_artist, bx, by, bw, bh in box_checks:
        bb = text_artist.get_window_extent(renderer=renderer)
        p0 = ax.transData.transform((bx, by))
        p1 = ax.transData.transform((bx + bw, by + bh))
        if bb.x0 < p0[0] + 1 or bb.x1 > p1[0] - 1 or bb.y0 < p0[1] + 0.5 or bb.y1 > p1[1] - 0.5:
            box_overflows.append(f"box overflow: {text_artist.get_text()!r}")

    hits = []
    for i in range(len(boxes)):
        s1, x0, y0, x1, y1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            s2, a0, b0, a1, b1 = boxes[j]
            if x0 < a1 and a0 < x1 and y0 < b1 and b0 < y1:
                hits.append((s1, s2))
    return hits, ax_overflows, box_overflows


def build(out_dir: Path = DEFAULT_OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    # Exact 1.8:1 canvas-to-print ratio: 12.6 x 6.95 in -> 7.0 x 3.86 in in ACM sigconf figure*
    fig = plt.figure(figsize=(12.6, 6.95), facecolor="white")
    gs_top = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.036,
                              left=0.008, right=0.992, top=0.988, bottom=0.514)
    gs_bot = fig.add_gridspec(1, 2, width_ratios=[1.36, 0.64], wspace=0.036,
                              left=0.008, right=0.992, top=0.490, bottom=0.012)
    box_checks = []

    def btext(ax, box_xywh, x, y, s, **kw):
        t = ax.text(x, y, s, **kw)
        box_checks.append((ax, t, *box_xywh))
        return t

    # =========================================================================
    # PANEL (a): Real-World Dual-Intent Search Scenario (Repeat vs TRAP)
    # =========================================================================
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 100); ax_a.axis("off")

    rbox(ax_a, 0.5, 0.8, 99.0, 98.4, fc="#FAFCFF", ec=BORDER, lw=1.2, r=1.8, z=0)
    rbox(ax_a, 2.0, 89.2, 96.0, 8.2, fc=NAVY, ec=NAVY, lw=0, r=1.3, z=2)
    btext(ax_a, (2.0, 89.2, 96.0, 8.2), 50.0, 93.3,
          "(a) Concrete Search Scenario: Same Shopper, Two Opposite Intents",
          color="white", fontsize=10.1, fontweight="bold", ha="center", va="center", zorder=3)

    # Top box: Strictly <t User History
    h_box = (2.5, 62.0, 95.0, 24.8)
    rbox(ax_a, *h_box, fc="white", ec=BLUE_BD, lw=1.2, r=1.4, z=1)
    btext(ax_a, h_box, 4.5, 83.2,
          "Strictly Causal History ($<t$)  ·  Prior query $q_{t-1}$: \"daily road running shoes\"",
          color=BLUE, fontsize=8.8, fontweight="bold", ha="left", va="center", zorder=3)

    # Signed history badges
    b_pos = (4.2, 64.4, 44.8, 15.0)
    rbox(ax_a, *b_pos, fc=GREEN_BG, ec=GREEN_BD, lw=1.1, r=1.1, z=2)
    btext(ax_a, b_pos, 6.0, 75.3, "+ BOUGHT  (Fulfilled Loyalty)",
          color=GREEN, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, b_pos, 6.0, 68.7, "AeroStride Road Shoe  (bought 2 wk ago)",
          color=INK, fontsize=8.0, ha="left", va="center", zorder=3)

    b_neg = (51.0, 64.4, 44.8, 15.0)
    rbox(ax_a, *b_neg, fc=RED_BG, ec=RED_BD, lw=1.1, r=1.1, z=2)
    btext(ax_a, b_neg, 52.8, 75.3, "− CLICKED 3×, SKIPPED 2×  (Rejected)",
          color=RED, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, b_neg, 52.8, 68.7, "CloudFlex Sneaker  (no buy; popular)",
          color=INK, fontsize=8.0, ha="left", va="center", zorder=3)

    # Two branching arrows down into Session A (Repeat) & Session B (TRAP)
    arrow(ax_a, 24.0, 61.8, 24.0, 54.0, color=GREEN, lw=1.5)
    ax_a.text(25.8, 58.0, "Same intent", color=GREEN, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=4)

    arrow(ax_a, 71.0, 61.8, 71.0, 54.0, color=RED, lw=1.5)
    ax_a.text(72.8, 58.0, "Pivot $\\Delta q = e(q_t) - e(q_{t-1})$", color=RED, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=4)

    # Session A (Left): True Repeat Query
    sa_box = (2.5, 13.5, 42.5, 40.0)
    rbox(ax_a, *sa_box, fc="white", ec=GREEN_BD, lw=1.2, r=1.4, z=1)
    rbox(ax_a, 4.0, 45.2, 39.5, 6.5, fc=GREEN_BG, ec="none", lw=0, r=0.9, z=2)
    btext(ax_a, sa_box, 23.75, 48.45, "Session A: True Repurchase",
          color=GREEN, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)
    btext(ax_a, sa_box, 4.5, 40.2, "$q_t$: \"road running shoes\"",
          color=INK, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, sa_box, 4.5, 33.8, "Slate $\\mathcal{C}_s$ ($M=50$): AeroStride + 49",
          color=SLATE, fontsize=8.0, ha="left", va="center", zorder=3)
    sa_des = (4.2, 16.0, 39.1, 13.5)
    rbox(ax_a, *sa_des, fc=GREEN_BG, ec=GREEN, lw=1.0, r=1.0, z=2)
    btext(ax_a, sa_des, 6.0, 25.4, "Goal: Rank #1 AeroStride",
          color=GREEN, fontsize=8.2, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, sa_des, 6.0, 19.6, "Ignoring history loses repeat gains.",
          color=SLATE, fontsize=7.8, ha="left", va="center", zorder=3)

    # Session B (Right): TRAP Conflict Query
    sb_box = (47.0, 13.5, 50.5, 40.0)
    rbox(ax_a, *sb_box, fc="white", ec=RED_BD, lw=1.3, r=1.4, z=1)
    rbox(ax_a, 48.5, 45.2, 47.5, 6.5, fc=RED_BG, ec="none", lw=0, r=0.9, z=2)
    btext(ax_a, sb_box, 72.25, 48.45, "Session B: TRAP Conflict (8–18% traffic)",
          color=RED, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)
    btext(ax_a, sb_box, 49.0, 40.2, "$q_t$: \"waterproof trail shoes\"  (new need)",
          color=INK, fontsize=8.4, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, sb_box, 49.0, 33.8, "Seen $\\mathcal{O}_s$ (1): CloudFlex Sneaker (distractor)",
          color=RED, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_a, sb_box, 49.0, 28.0, "Unseen $\\mathcal{N}_s$ (49): Gore-Tex Trail Pro + 48",
          color=GREEN, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=3)
    sb_des = (48.7, 15.8, 47.1, 9.2)
    rbox(ax_a, *sb_des, fc=AMBER_BG, ec=AMBER_BD, lw=1.0, r=1.0, z=2)
    btext(ax_a, sb_des, 72.25, 20.4, "Goal: Rank #1 Gore-Tex Trail Pro",
          color=AMBER, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=3)

    # Bottom forensics note (fits strictly inside box!)
    f_box = (2.5, 2.8, 95.0, 8.6)
    rbox(ax_a, *f_box, fc="#F1F5F9", ec="#94A3B8", lw=0.9, r=1.0, z=2)
    btext(ax_a, f_box, 50.0, 7.1,
          "Forensics: 91.7% of TRAP distractors were clicked w/o buy (vs 45.1% repeats); 77.9% pivot query.",
          color=INK, fontsize=7.25, fontweight="bold", ha="center", va="center", zorder=3)

    # =========================================================================
    # PANEL (b): Why Existing Paradigms Break on Session B (Two Root Causes)
    # =========================================================================
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.set_xlim(0, 100); ax_b.set_ylim(0, 100); ax_b.axis("off")

    rbox(ax_b, 0.5, 0.8, 99.0, 98.4, fc="#FFFBFB", ec="#FECACA", lw=1.2, r=1.8, z=0)
    rbox(ax_b, 2.0, 89.2, 96.0, 8.2, fc=RED, ec=RED, lw=0, r=1.3, z=2)
    btext(ax_b, (2.0, 89.2, 96.0, 8.2), 50.0, 93.3,
          "(b) Why Existing Personalization Fails on Session B (Two Root Causes)",
          color="white", fontsize=10.1, fontweight="bold", ha="center", va="center", zorder=3)

    # Failure 1: Unsigned Memory & Polarity Cancellation
    f1_box = (2.5, 63.5, 95.0, 23.3)
    rbox(ax_b, *f1_box, fc="white", ec=RED_BD, lw=1.2, r=1.4, z=1)
    btext(ax_b, f1_box, 4.5, 83.2,
          "1. Unsigned Memory & Polarity Cancellation  (Mem+Pop, DIN, TEM)",
          color=RED, fontsize=9.0, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_b, f1_box, 4.5, 76.1,
          "• Positive-only rankers treat 3× unbought clicks as affinity → TRAP −28% to −37%.",
          color=INK, fontsize=8.0, ha="left", va="center", zorder=3)
    btext(ax_b, f1_box, 4.5, 69.1,
          "• Mixing + / − events in one softmax cancels values ($\\alpha_j \\geq 0$) → −51 bps ALL.",
          color=SLATE, fontsize=8.0, ha="left", va="center", zorder=3)

    # Failure 2: Disjoint-Simplex MoE Denominator Asymmetry (Visual Probability Bar Proof!)
    f2_box = (2.5, 25.0, 95.0, 36.2)
    rbox(ax_b, *f2_box, fc="white", ec=RED_BD, lw=1.2, r=1.4, z=1)
    btext(ax_b, f2_box, 4.5, 57.6,
          "2. Disjoint-Simplex MoE Denominator Asymmetry  (RepeatNet / Copy-Explore)",
          color=RED, fontsize=9.0, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_b, f2_box, 4.5, 51.4,
          "Even with an accurate 80% explore gate ($1 - g_s = 0.80$, $g_s = 0.20$):",
          color=SLATE, fontsize=8.1, ha="left", va="center", zorder=3)

    # Visual Probability Comparison Bars (exact 20.0% vs 1.6% ratio!)
    btext(ax_b, f2_box, 4.8, 44.2, "Old Softmax $\\mathcal{O}_s$ (1 item):",
          color=RED, fontsize=8.2, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_b, 35.5, 41.3, 42.5, 5.6, fc=RED, ec="none", lw=0, r=0.8, z=3)
    btext(ax_b, (35.5, 41.3, 42.5, 5.6), 56.75, 44.1, "$0.20 / 1 = 20.0\\%$ mass",
          color="white", fontsize=8.1, fontweight="bold", ha="center", va="center", zorder=4)
    btext(ax_b, f2_box, 79.8, 44.1, "Pinned #1!",
          color=RED, fontsize=8.3, fontweight="bold", ha="left", va="center", zorder=3)

    btext(ax_b, f2_box, 4.8, 35.6, "New Softmax $\\mathcal{N}_s$ (49 items):",
          color=BLUE, fontsize=8.2, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_b, 35.5, 32.7, 3.6, 5.6, fc=BLUE, ec="none", lw=0, r=0.8, z=3)
    btext(ax_b, f2_box, 41.0, 35.5, "$0.80 / 49 = 1.6\\%$ per shoe  (12.5× lower!)",
          color=BLUE, fontsize=8.1, fontweight="bold", ha="left", va="center", zorder=3)

    # Exact Proposition 1 math strip
    prop_box = (4.5, 26.1, 91.0, 5.5)
    rbox(ax_b, *prop_box, fc=RED_BG, ec="none", lw=0, r=0.8, z=2)
    btext(ax_b, prop_box, 50.0, 28.85,
          "Prop. 1 bias: $\\log(|\\mathcal{N}_s|/|\\mathcal{O}_s|) = \\log(49/1) = +3.89$ nats favoring the old distractor",
          color=RED, fontsize=7.85, fontweight="bold", ha="center", va="center", zorder=3)

    arrow(ax_b, 50.0, 24.8, 50.0, 20.2, color=RED, lw=1.5)

    # Broken Ranking Output Box
    brk_box = (2.5, 2.8, 95.0, 17.2)
    rbox(ax_b, *brk_box, fc=RED_BG, ec=RED, lw=1.3, r=1.4, z=2)
    btext(ax_b, brk_box, 4.5, 16.4,
          "Broken Ranking Output on Session B (\"waterproof trail shoes\"):",
          color=RED, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_b, brk_box, 5.5, 10.6,
          "#1   CloudFlex Sneaker",
          color=RED, fontsize=8.5, fontweight="bold", ha="left", va="center", zorder=3)
    # Crisp pill badge for Distractor Pinned
    bad_pill = (38.5, 8.5, 34.0, 4.2)
    rbox(ax_b, *bad_pill, fc=RED, ec="none", lw=0, r=0.8, z=3)
    btext(ax_b, bad_pill, 55.5, 10.6, "✗ OLD DISTRACTOR PINNED",
          color="white", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=4)
    btext(ax_b, brk_box, 5.5, 5.4,
          "#14  Gore-Tex Trail Pro (buried)   ·   Residual 14B LLM shrinks $\\gamma \\to 0$.",
          color=SLATE, fontsize=8.0, ha="left", va="center", zorder=3)

    # =========================================================================
    # PANEL (c): Our Solution — Unified Global-Softmax Residual Personalization
    # =========================================================================
    ax_c = fig.add_subplot(gs_bot[0, 0])
    ax_c.set_xlim(0, 100); ax_c.set_ylim(0, 100); ax_c.axis("off")

    rbox(ax_c, 0.4, 0.8, 99.2, 98.4, fc="#F7FDFC", ec="#99F6E4", lw=1.2, r=1.8, z=0)
    rbox(ax_c, 1.5, 89.2, 97.0, 8.2, fc=TEAL, ec=TEAL, lw=0, r=1.3, z=2)
    btext(ax_c, (1.5, 89.2, 97.0, 8.2), 50.0, 93.3,
          "(c) Our Method: Unified Global-Softmax Residual Personalization (USRP-Signed)",
          color="white", fontsize=10.1, fontweight="bold", ha="center", va="center", zorder=3)

    # Column 1 (x=2.0..34.5): 3 Orthogonal Input Streams
    in1 = (2.0, 62.5, 32.5, 23.8)
    rbox(ax_c, *in1, fc="white", ec=BLUE_BD, lw=1.2, r=1.3, z=2)
    btext(ax_c, in1, 3.6, 82.2, "1. Causal Priors & Clicks",
          color=BLUE, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_c, in1, 3.6, 75.2, "Strict $<t_{\\mathrm{cut}}$ funnels $b_s(c)$",
          color=INK, fontsize=8.0, ha="left", va="center", zorder=3)
    btext(ax_c, in1, 3.6, 68.4, "+ 650k click pretraining trunk",
          color=SLATE, fontsize=7.9, ha="left", va="center", zorder=3)

    in2 = (2.0, 35.5, 32.5, 23.8)
    rbox(ax_c, *in2, fc="white", ec=BLUE_BD, lw=1.2, r=1.3, z=2)
    btext(ax_c, in2, 3.6, 55.2, "2. ID-Free Frozen Semantics",
          color=BLUE, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_c, in2, 3.6, 48.2, "Qwen3-8B + Jina-v3.5 (offline)",
          color=INK, fontsize=8.0, ha="left", va="center", zorder=3)
    btext(ax_c, in2, 3.6, 41.4, "Zero OOV; zero grad starvation",
          color=SLATE, fontsize=7.9, ha="left", va="center", zorder=3)

    in3 = (2.0, 8.5, 32.5, 23.8)
    rbox(ax_c, *in3, fc=TEAL_BG, ec=TEAL, lw=1.3, r=1.3, z=2)
    btext(ax_c, in3, 3.6, 28.2, "3. Signed Behavioral Dynamics",
          color=TEAL_DARK, fontsize=8.6, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_c, in3, 3.6, 21.2, "Decoupled +Buy vs −Skip/Click",
          color=INK, fontsize=8.0, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_c, in3, 3.6, 14.4, "+ Velocity & Query Shift $\\Delta q$",
          color=SLATE, fontsize=7.9, ha="left", va="center", zorder=3)

    # Arrows into Center Engine
    arrow(ax_c, 34.8, 74.4, 38.8, 63.0, color=BLUE, lw=1.45)
    arrow(ax_c, 34.8, 47.4, 38.8, 47.4, color=BLUE, lw=1.45)
    arrow(ax_c, 34.8, 20.4, 38.8, 32.0, color=TEAL, lw=1.45)

    # Column 2 (x=39.2..68.5): Core Uncapped Listwise + ONE Global Softmax Engine
    eng = (39.2, 8.5, 29.3, 77.8)
    rbox(ax_c, *eng, fc=TEAL, ec=TEAL_DARK, lw=1.5, r=1.6, z=2)
    btext(ax_c, eng, 53.85, 80.5, "Uncapped 2-Layer",
          color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=3)
    btext(ax_c, eng, 53.85, 74.0, "Bidirectional Set TF",
          color="white", fontsize=9.5, fontweight="bold", ha="center", va="center", zorder=3)
    btext(ax_c, eng, 53.85, 66.8, "All $M$ items compete jointly",
          color="#CCFBF1", fontsize=7.9, ha="center", va="center", zorder=3)

    eq_box = (41.0, 33.5, 25.7, 28.5)
    rbox(ax_c, *eq_box, fc="#0D5C56", ec="#5EEAD4", lw=1.1, r=1.2, z=3)
    btext(ax_c, eq_box, 53.85, 57.5, "ONE Unified Global Softmax",
          color="#FDE68A", fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=4)
    btext(ax_c, eq_box, 53.85, 49.5, "$\\ell_s(c)=\\alpha b_s(c)+\\Delta_\\theta(c|s)$",
          color="white", fontsize=8.6, ha="center", va="center", zorder=4)
    btext(ax_c, eq_box, 53.85, 41.2, "Logit gate: $\\pm\\lambda_g(\\sigma(\\gamma_s)-\\frac{1}{2})$",
          color="#CCFBF1", fontsize=7.8, ha="center", va="center", zorder=4)

    zb_box = (41.0, 12.0, 25.7, 17.8)
    rbox(ax_c, *zb_box, fc="white", ec="none", lw=0, r=1.1, z=3)
    btext(ax_c, zb_box, 53.85, 24.8, "Denominator Bias Eliminated:",
          color=SLATE, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=4)
    btext(ax_c, zb_box, 53.85, 17.5, "$\\log(|\\mathcal{N}_s|/|\\mathcal{O}_s|) \\equiv 0$",
          color=TEAL_DARK, fontsize=9.1, fontweight="bold", ha="center", va="center", zorder=4)

    # Arrows to Resolved Slates (both Session A & Session B!)
    arrow(ax_c, 68.8, 66.0, 72.3, 69.5, color=GREEN, lw=1.5)
    arrow(ax_c, 68.8, 34.0, 72.3, 34.0, color=TEAL_DARK, lw=1.6)

    # Column 3 (x=72.6..98.2): Resolved Dual-Intent Outputs!
    out_a = (72.6, 56.5, 25.6, 29.8)
    rbox(ax_c, *out_a, fc="white", ec=GREEN, lw=1.2, r=1.3, z=2)
    rbox(ax_c, 73.8, 79.0, 23.2, 5.6, fc=GREEN_BG, ec="none", lw=0, r=0.8, z=3)
    btext(ax_c, out_a, 85.4, 81.8, "Session A: Repeat Kept",
          color=GREEN, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=4)
    btext(ax_c, out_a, 74.2, 72.2, "#1  AeroStride Shoe  ✓",
          color=GREEN, fontsize=8.3, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_c, out_a, 74.2, 65.5, "+Buy loyalty preserved",
          color=SLATE, fontsize=7.8, ha="left", va="center", zorder=3)
    btext(ax_c, out_a, 74.2, 59.8, "(Repeat Teacher Anchor)",
          color=MUTED, fontsize=7.4, style="italic", ha="left", va="center", zorder=3)

    out_b = (72.6, 8.5, 25.6, 44.5)
    rbox(ax_c, *out_b, fc="white", ec=TEAL, lw=1.4, r=1.3, z=2)
    rbox(ax_c, 73.8, 45.8, 23.2, 5.6, fc=TEAL_BG, ec="none", lw=0, r=0.8, z=3)
    btext(ax_c, out_b, 85.4, 48.6, "Session B: TRAP Fixed",
          color=TEAL_DARK, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=4)

    win_b = (73.8, 29.0, 23.2, 14.5)
    rbox(ax_c, *win_b, fc=GREEN_BG, ec=GREEN, lw=1.1, r=0.9, z=3)
    btext(ax_c, win_b, 74.9, 39.2, "#1  Gore-Tex Trail  ✓",
          color=GREEN, fontsize=8.3, fontweight="bold", ha="left", va="center", zorder=4)
    btext(ax_c, win_b, 74.9, 33.2, "True New Target",
          color=INK, fontsize=7.8, fontweight="bold", ha="left", va="center", zorder=4)

    dem_b = (73.8, 10.8, 23.2, 15.2)
    rbox(ax_c, *dem_b, fc=RED_BG, ec=RED_BD, lw=1.0, r=0.9, z=3, ls="--")
    btext(ax_c, dem_b, 74.9, 21.6, "#41 CloudFlex",
          color=RED, fontsize=8.1, fontweight="bold", ha="left", va="center", zorder=4)
    btext(ax_c, dem_b, 74.9, 15.2, "Fatigued → Demoted",
          color=RED, fontsize=7.5, style="italic", ha="left", va="center", zorder=4)

    # Footer note of Panel (c)
    ax_c.text(50.0, 3.8,
              "Single 2.7M-param ranker (<3 ms online) recovers 75–77% of TRAP collapse without hurting repeat sessions.",
              color=TEAL_DARK, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=3)

    # =========================================================================
    # PANEL (d): Paper-Wide Validation Across 3 Regimes (Visual Gain Bars!)
    # =========================================================================
    ax_d = fig.add_subplot(gs_bot[0, 1])
    ax_d.set_xlim(0, 100); ax_d.set_ylim(0, 100); ax_d.axis("off")

    rbox(ax_d, 0.8, 0.8, 98.4, 98.4, fc="#FAF9FF", ec=PURPLE_BD, lw=1.2, r=1.8, z=0)
    rbox(ax_d, 2.5, 89.2, 95.0, 8.2, fc=PURPLE, ec=PURPLE, lw=0, r=1.3, z=2)
    btext(ax_d, (2.5, 89.2, 95.0, 8.2), 50.0, 93.3,
          "(d) Paper-Wide Evidence (3 Regimes)",
          color="white", fontsize=9.9, fontweight="bold", ha="center", va="center", zorder=3)

    # Visual mini-bar lift box: Same-Feature Lift vs CatBoost & DCN-v2
    v_box = (3.5, 28.5, 93.0, 58.0)
    rbox(ax_d, *v_box, fc="white", ec=BLUE_BD, lw=1.1, r=1.3, z=2)
    btext(ax_d, v_box, 50.0, 82.6,
          "Same-Feature Lift over CatBoost / DCN-v2",
          color=BLUE, fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=3)

    # Row 1: JDsearch (4.3% repeat)
    btext(ax_d, v_box, 6.2, 74.2, "JDsearch (4.3% repeat, unseen users)",
          color=INK, fontsize=7.9, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_d, 6.2, 66.2, 23.0, 4.6, fc=BLUE, ec="none", lw=0, r=0.7, z=3)
    btext(ax_d, v_box, 31.5, 68.5, "+67 to +149 bps ALL",
          color=BLUE, fontsize=7.8, fontweight="bold", ha="left", va="center", zorder=3)

    # Row 2: KuaiSearch (12.6% repeat)
    btext(ax_d, v_box, 6.2, 58.6, "KuaiSearch (12.6% repeat, out-of-time)",
          color=INK, fontsize=7.9, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_d, 6.2, 50.6, 13.0, 4.4, fc=TEAL, ec="none", lw=0, r=0.7, z=3)
    btext(ax_d, v_box, 21.5, 52.8, "+55 to +69 bps ALL",
          color=TEAL_DARK, fontsize=7.7, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_d, 6.2, 44.4, 30.0, 4.4, fc=GREEN, ec="none", lw=0, r=0.7, z=3)
    btext(ax_d, v_box, 38.5, 46.6, "+130 to +196 bps TRAP",
          color=GREEN, fontsize=7.7, fontweight="bold", ha="left", va="center", zorder=3)

    # Row 3: Instacart-v2 (61.6% repeat)
    btext(ax_d, v_box, 6.2, 37.6, "Instacart-v2 (61.6% repeat, grocery)",
          color=INK, fontsize=7.9, fontweight="bold", ha="left", va="center", zorder=3)
    rbox(ax_d, 6.2, 30.4, 52.0, 4.6, fc=PURPLE, ec="none", lw=0, r=0.7, z=3)
    btext(ax_d, v_box, 60.2, 32.7, "+564 to +593 bps",
          color=PURPLE, fontsize=7.8, fontweight="bold", ha="left", va="center", zorder=3)

    # Card 4: Honest Boundaries & Long-Slate Rescue
    b4 = (3.5, 3.0, 93.0, 22.8)
    rbox(ax_d, *b4, fc=AMBER_BG, ec=AMBER_BD, lw=1.1, r=1.3, z=2)
    btext(ax_d, b4, 6.0, 21.5, "Structural Limits & Long-Slate Rescue:",
          color=AMBER, fontsize=8.1, fontweight="bold", ha="left", va="center", zorder=3)
    btext(ax_d, b4, 6.0, 15.6, "• ESMM / Pairformer / Aux-35 saturate",
          color=INK, fontsize=7.6, ha="left", va="center", zorder=3)
    btext(ax_d, b4, 6.0, 10.6, "• 14B residual LLM → 0; joint FT starves",
          color=INK, fontsize=7.6, ha="left", va="center", zorder=3)
    btext(ax_d, b4, 6.0, 5.6, "• HyperSlate rescues +102 to +583 bps R@20",
          color=TEAL_DARK, fontsize=7.6, fontweight="bold", ha="left", va="center", zorder=3)

    # Programmatic Audit!
    hits, ax_ov, box_ov = audit_figure(fig, box_checks)
    print(f"[AUDIT] collisions={len(hits)}, ax_overflows={len(ax_ov)}, box_overflows={len(box_ov)}")
    for a, b in hits[:10]:
        print(f"  COLLISION: {a!r} <--> {b!r}")
    for ov in ax_ov[:10]:
        print(f"  AX_OVERFLOW:  {ov}")
    for ov in box_ov[:10]:
        print(f"  BOX_OVERFLOW: {ov}")

    out_pdf = out_dir / "fig1_overview_vector.pdf"
    out_jpg = out_dir / "fig1_overview_vector_preview.jpg"
    fig.savefig(out_pdf, format="pdf")
    fig.savefig(out_jpg, format="jpeg", dpi=180, pil_kwargs={"quality": 92})
    plt.close(fig)
    print("WROTE:", out_pdf, out_jpg)
    if hits or ax_ov or box_ov:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description="Build SIGIR 2027 Figure 1 vector prototype PDF.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF/preview.")
    args = parser.parse_args()
    build(out_dir=args.out_dir)


if __name__ == "__main__":
    main()
