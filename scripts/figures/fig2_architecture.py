#!/usr/bin/env python3
"""Refined publication-grade vector architecture diagram (Figure 3) for SIGIR 2027.
- Native Avenir Next + DejaVu/STIXSans typography (pdf.fonttype=42)
- Whisper-subtle elevation shadows, crisp rounded cards, clean stacked 2x Set Transformer block
- Smooth Bezier/rounded-elbow vector connectors with refined stealth arrowheads
- Restrained 2-tone academic palette (steel blue #1B4965 + muted crimson #A63A2B + neutral slate)
- Programmatic 0-collision, 0-overflow verification gate
"""
from __future__ import annotations
import argparse
import tempfile
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch, Circle
from matplotlib.path import Path as MplPath

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "figures"

# Restrained, refined 2-tone academic palette
INK = "#0F172A"         # deep slate-black
SLATE = "#334155"       # primary body slate
MUTED = "#64748B"       # secondary metadata
ARROW_C = "#475569"     # sleek dark slate for connectors
BORDER = "#CBD5E1"      # crisp subtle card border
BG_SOFT = "#F8FAFC"     # cool alabaster fill
BG_PANEL = "#FBFCFE"    # ultra-subtle container tint

# Accent 1: Deep Steel Blue (USRP-Signed)
BLUE = "#1B4965"
BLUE_MID = "#2B6CB0"
BLUE_SOFT = "#EDF4FA"
BLUE_TINT = "#F4F8FC"
BLUE_BD = "#8FB3D2"

# Accent 2: Muted Terracotta Crimson (Failure modes & negative polarity)
RED = "#A63A2B"
RED_SOFT = "#FDF3F1"
RED_BD = "#E2B2AB"


def rbox(ax, x, y, w, h, fc="#FFFFFF", ec=BORDER, lw=0.95, r=1.2, z=2, ls="-", shadow=False):
    if shadow:
        # Whisper-subtle two-step cool elevation shadow (Figma/Keynote academic style)
        for dx, dy, al in [(0.16, -0.55, 0.045), (0.30, -1.05, 0.028)]:
            sh = FancyBboxPatch(
                (x + dx, y + dy), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={r}",
                facecolor="#0F172A", edgecolor="none", linewidth=0,
                alpha=al, zorder=max(0, z - 0.5),
            )
            ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def sleek_arrow(ax, x1, y1, x2, y2, color=ARROW_C, lw=1.15, ls="-", rad=0.0, z=5, head=4.2):
    a = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=f"-|>,head_length={head},head_width={head*0.56}",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0, shrinkB=0,
        capstyle="round", joinstyle="round",
    )
    ax.add_patch(a)
    return a


def smooth_ortho_path(ax, pts: list[tuple[float, float]], rad_x: float = 1.6, rad_y: float = 3.0,
                      color=ARROW_C, lw=1.15, ls="-", z=4, with_arrow=True, head=4.2):
    """Draw a smooth orthogonal path with quadratic Bezier rounded corners + optional stealth arrowhead."""
    assert len(pts) >= 2
    if len(pts) == 2:
        if with_arrow:
            return sleek_arrow(ax, pts[0][0], pts[0][1], pts[1][0], pts[1][1],
                               color=color, lw=lw, ls=ls, z=z, head=head)
        ax.plot([pts[0][0], pts[1][0]], [pts[0][1], pts[1][1]],
                color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")
        return None

    verts = [pts[0]]
    codes = [MplPath.MOVETO]

    for i in range(1, len(pts) - 1):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[i + 1]

        dx1, dy1 = p_curr[0] - p_prev[0], p_curr[1] - p_prev[1]
        dx2, dy2 = p_next[0] - p_curr[0], p_next[1] - p_curr[1]

        # Compute trimmed entry/exit points around corner p_curr respecting aspect-scaled radii
        if abs(dx1) > 1e-6:
            r1 = min(rad_x, abs(dx1) * 0.45)
            p_in = (p_curr[0] - (r1 if dx1 > 0 else -r1), p_curr[1])
        else:
            r1 = min(rad_y, abs(dy1) * 0.45)
            p_in = (p_curr[0], p_curr[1] - (r1 if dy1 > 0 else -r1))

        if abs(dx2) > 1e-6:
            r2 = min(rad_x, abs(dx2) * 0.45)
            p_out = (p_curr[0] + (r2 if dx2 > 0 else -r2), p_curr[1])
        else:
            r2 = min(rad_y, abs(dy2) * 0.45)
            p_out = (p_curr[0], p_curr[1] + (r2 if dy2 > 0 else -r2))

        verts.append(p_in)
        codes.append(MplPath.LINETO)
        verts.append(p_curr)
        codes.append(MplPath.CURVE3)
        verts.append(p_out)
        codes.append(MplPath.CURVE3)

    # End segment: stop slightly short if arrowhead is drawn separately
    p_pen = verts[-1]
    p_end = pts[-1]
    if with_arrow:
        # Draw smooth body up to a tiny distance before tip, then draw clean arrowhead
        dx, dy = p_end[0] - p_pen[0], p_end[1] - p_pen[1]
        frac = 0.85 if (abs(dx) + abs(dy)) < 3.0 else 0.94
        p_mid = (p_pen[0] + dx * frac, p_pen[1] + dy * frac)
        verts.append(p_mid)
        codes.append(MplPath.LINETO)
        patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=color,
                          linewidth=lw, linestyle=ls, zorder=z,
                          capstyle="round", joinstyle="round")
        ax.add_patch(patch)
        sleek_arrow(ax, p_mid[0], p_mid[1], p_end[0], p_end[1],
                    color=color, lw=lw, ls="-", z=z + 0.2, head=head)
    else:
        verts.append(p_end)
        codes.append(MplPath.LINETO)
        patch = PathPatch(MplPath(verts, codes), facecolor="none", edgecolor=color,
                          linewidth=lw, linestyle=ls, zorder=z,
                          capstyle="round", joinstyle="round")
        ax.add_patch(patch)


def bezier_arrow(ax, p0, c1, c2, p3, color=ARROW_C, lw=1.15, ls="-", z=5, head=4.2):
    """Smooth cubic Bezier curve with refined stealth arrowhead at p3."""
    verts = [p0, c1, c2, p3]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
    a = FancyArrowPatch(
        path=MplPath(verts, codes),
        arrowstyle=f"-|>,head_length={head},head_width={head*0.56}",
        color=color, linewidth=lw, linestyle=ls, zorder=z,
        shrinkA=0, shrinkB=0,
        capstyle="round", joinstyle="round",
    )
    ax.add_patch(a)
    return a


def audit_figure(fig, box_checks: list[tuple]) -> tuple[list, list, list]:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    ax_ov = []
    box_ov = []

    for idx, ax in enumerate(fig.axes):
        ax_bb = ax.get_window_extent(renderer=renderer)
        for t in ax.texts:
            s = t.get_text().strip()
            if not s:
                continue
            bb = t.get_window_extent(renderer=renderer)
            if (bb.x0 < ax_bb.x0 + 2) or (bb.x1 > ax_bb.x1 - 2) or (bb.y0 < ax_bb.y0 + 2) or (bb.y1 > ax_bb.y1 - 2):
                ax_ov.append(f"ax[{idx}] overflow: {s!r}")
            boxes.append((s.replace("\n", " "), bb.x0 + 1, bb.y0 + 1, bb.x1 - 1, bb.y1 - 1))

    for ax, text_artist, bx, by, bw, bh in box_checks:
        bb = text_artist.get_window_extent(renderer=renderer)
        p0 = ax.transData.transform((bx, by))
        p1 = ax.transData.transform((bx + bw, by + bh))
        if bb.x0 < p0[0] + 1 or bb.x1 > p1[0] - 1 or bb.y0 < p0[1] + 0.5 or bb.y1 > p1[1] - 0.5:
            box_ov.append(f"box overflow: {text_artist.get_text()!r}")

    hits = []
    for i in range(len(boxes)):
        s1, x0, y0, x1, y1 = boxes[i]
        for j in range(i + 1, len(boxes)):
            s2, a0, b0, a1, b1 = boxes[j]
            if x0 < a1 and a0 < x1 and y0 < b1 and b0 < y1:
                hits.append((s1, s2))
    return hits, ax_ov, box_ov


def _register_avenir_next(font_dir: Path | None, tmp_dir: Path) -> None:
    """Register standalone AvenirNext TTFs (unpacking macOS Avenir Next.ttc if needed).

    Avoids matplotlib's .ttc PDF subsetting bug so PDFs embed 100% ACM Type-42 TrueType fonts.
    """
    fm.fontManager.ttflist = [
        f for f in fm.fontManager.ttflist
        if not (f.name == "Avenir Next" and f.fname.endswith(".ttc"))
    ]
    ttfs = sorted(font_dir.glob("AvenirNext-*.ttf")) if (font_dir and font_dir.is_dir()) else []
    if not ttfs:
        sys_ttc = Path("/System/Library/Fonts/Avenir Next.ttc")
        if sys_ttc.exists():
            try:
                from fontTools.ttLib import TTCollection
                ttc = TTCollection(str(sys_ttc))
                targets = {"AvenirNext-Regular", "AvenirNext-Medium", "AvenirNext-DemiBold", "AvenirNext-Bold"}
                for font in ttc.fonts:
                    ps_name = font["name"].getDebugName(6)
                    if ps_name in targets:
                        out_ttf = tmp_dir / f"{ps_name}.ttf"
                        font.save(str(out_ttf))
                        ttfs.append(out_ttf)
            except Exception:
                ttfs = []
    for ttf in sorted(ttfs):
        fm.fontManager.addfont(str(ttf))


def build(out_dir: Path = DEFAULT_OUT_DIR, font_dir: Path | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_ctx = tempfile.TemporaryDirectory()
    try:
        _register_avenir_next(font_dir or (out_dir / "fonts"), Path(tmp_ctx.name))

        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Avenir Next", "Arial", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        })

        # Exact 1.75:1 canvas-to-print scale: 12.25 x 6.45 in -> 7.0 x 3.69 in at SIGIR \textwidth
        fig = plt.figure(figsize=(12.25, 6.45), facecolor="white")
        gs = fig.add_gridspec(2, 1, height_ratios=[0.335, 0.665], hspace=0.055,
                              left=0.008, right=0.992, top=0.985, bottom=0.012)
        box_checks = []

        def btext(ax, box_xywh, x, y, s, **kw):
            t = ax.text(x, y, s, **kw)
            box_checks.append((ax, t, *box_xywh))
            return t

        # =========================================================================
        # TOP PANEL (a): Structural Failure Modes of Standard Architectures
        # =========================================================================
        ax_a = fig.add_subplot(gs[0, 0])
        ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 100); ax_a.axis("off")

        ax_a.text(50.0, 94.5, "(a) Structural Failure Modes of Standard Ranking Architectures",
                  color=INK, fontsize=10.6, fontweight="bold", ha="center", va="center")

        cards = [(0.7, 4.5, 31.8, 82.0), (34.1, 4.5, 31.8, 82.0), (67.5, 4.5, 31.8, 82.0)]
        for bx, by, bw, bh in cards:
            rbox(ax_a, bx, by, bw, bh, fc="#FFFFFF", ec=BORDER, lw=0.95, r=1.8, z=1, shadow=True)

        # --- Card 1: Joint LLM + Tabular Fine-Tuning ---
        c1 = cards[0]
        btext(ax_a, c1, 16.6, 79.0, "1. Joint LLM + Tabular Fine-Tuning",
              color=INK, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)

        llm_b = (3.4, 36.0, 10.6, 31.5)
        rbox(ax_a, *llm_b, fc=BG_SOFT, ec="#94A3B8", lw=0.95, r=1.2, z=2)
        btext(ax_a, llm_b, 8.7, 56.5, "LLM Tower", color=INK, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_a, llm_b, 8.7, 45.2, "unfrozen", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=3)

        tab_b = (19.2, 36.0, 10.6, 31.5)
        rbox(ax_a, *tab_b, fc=RED_SOFT, ec=RED_BD, lw=0.95, r=1.2, z=2)
        btext(ax_a, tab_b, 24.5, 56.5, "Tabular Head", color=RED, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_a, tab_b, 24.5, 45.2, "fast path", color=RED, fontsize=7.1, ha="center", va="center", zorder=3)

        loss_b = (13.1, 20.5, 7.0, 10.5)
        rbox(ax_a, *loss_b, fc="#FFFFFF", ec=SLATE, lw=0.9, r=1.0, z=2)
        btext(ax_a, loss_b, 16.6, 25.75, "Loss", color=INK, fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=3)

        # Smooth curved gradient paths
        bezier_arrow(ax_a, (20.2, 25.75), (23.8, 25.75), (24.5, 29.0), (24.5, 35.5),
                     color=RED, lw=2.1, z=4, head=4.8)
        ax_a.text(27.0, 27.6, "grad", color=RED, fontsize=7.0, fontweight="bold", ha="center", va="center")

        bezier_arrow(ax_a, (13.0, 25.75), (9.4, 25.75), (8.7, 29.0), (8.7, 35.5),
                     color="#94A3B8", lw=1.05, ls="--", z=4, head=3.8)
        ax_a.text(7.7, 26.2, "× starved", color=RED, fontsize=7.0, fontweight="bold", ha="center", va="center")

        tag1 = (3.8, 8.2, 25.6, 8.4)
        rbox(ax_a, *tag1, fc=RED_SOFT, ec=RED_BD, lw=0.85, r=1.2, z=2)
        btext(ax_a, tag1, 16.6, 12.4, "Modality Gradient Starvation (0.00 slope)",
              color=RED, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=3)

        # --- Card 2: Pointwise Rankers ---
        c2 = cards[1]
        btext(ax_a, c2, 50.0, 79.0, "2. Pointwise Rankers (DCN-v2 / GBDT)",
              color=INK, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)

        xs_pw = [38.3, 46.1, 53.9, 61.7]
        scores_pw = ["0.14", "0.37", "0.21", "0.08"]
        for idx_c, (xc, sc) in enumerate(zip(xs_pw, scores_pw), start=1):
            cb = (xc - 2.5, 57.5, 5.0, 11.2)
            rbox(ax_a, *cb, fc=RED_SOFT if idx_c == 1 else BG_SOFT,
                 ec=RED if idx_c == 1 else "#64748B", lw=0.95, r=0.9, z=2)
            btext(ax_a, cb, xc, 63.1, f"$c_{idx_c}$", color=RED if idx_c == 1 else INK,
                  fontsize=8.2, fontweight="bold", ha="center", va="center", zorder=3)
            sleek_arrow(ax_a, xc, 57.1, xc, 48.0, color=ARROW_C, lw=1.0, head=3.5)
            sb = (xc - 2.7, 36.8, 5.4, 10.7)
            rbox(ax_a, *sb, fc="#FFFFFF", ec=BORDER, lw=0.95, r=0.9, z=2)
            btext(ax_a, sb, xc, 42.15, "$f(c)$", color=SLATE, fontsize=7.6, ha="center", va="center", zorder=3)
            sleek_arrow(ax_a, xc, 36.4, xc, 28.2, color=ARROW_C, lw=1.0, head=3.5)
            ax_a.text(xc, 23.6, sc, color=MUTED, fontsize=7.5, ha="center", va="center")
            if idx_c < 4:
                ax_a.plot([xc + 3.9, xc + 3.9], [21.5, 69.2], color="#E2E8F0", lw=0.9, ls=(0, (3, 3)), zorder=1)

        tag2 = (37.2, 8.2, 25.6, 8.4)
        rbox(ax_a, *tag2, fc=RED_SOFT, ec=RED_BD, lw=0.85, r=1.2, z=2)
        btext(ax_a, tag2, 50.0, 12.4, "Isolated Scoring (No Slate Competition)",
              color=RED, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=3)

        # --- Card 3: Disjoint-Simplex MoE ---
        c3 = cards[2]
        btext(ax_a, c3, 83.4, 79.0, "3. Disjoint-Simplex MoE",
              color=INK, fontsize=8.8, fontweight="bold", ha="center", va="center", zorder=3)

        gb = (78.4, 58.5, 10.0, 10.2)
        rbox(ax_a, *gb, fc=BG_SOFT, ec="#64748B", lw=0.95, r=1.0, z=2)
        btext(ax_a, gb, 83.4, 63.6, "Gate $g_s$", color=INK, fontsize=7.8, fontweight="bold", ha="center", va="center", zorder=3)

        bezier_arrow(ax_a, (80.6, 58.3), (77.0, 56.5), (75.5, 51.5), (75.5, 46.3),
                     color=RED, lw=1.2, z=4, head=4.0)
        bezier_arrow(ax_a, (86.2, 58.3), (89.5, 56.5), (90.4, 51.5), (90.4, 46.3),
                     color=BLUE, lw=1.2, z=4, head=4.0)

        ob = (69.8, 22.0, 11.4, 23.8)
        rbox(ax_a, *ob, fc=RED_SOFT, ec=RED_BD, lw=0.95, r=1.1, z=2)
        btext(ax_a, ob, 75.5, 41.0, "Old Softmax", color=RED, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=3)
        ax_a.scatter([75.5], [33.8], s=44, color=RED, zorder=3)
        btext(ax_a, ob, 75.5, 27.0, "$|\\mathcal{O}_s| = 1$", color=RED, fontsize=7.6, ha="center", va="center", zorder=3)

        nb = (83.2, 22.0, 14.2, 23.8)
        rbox(ax_a, *nb, fc=BLUE_SOFT, ec=BLUE_BD, lw=0.95, r=1.1, z=2)
        btext(ax_a, nb, 90.3, 41.0, "New Softmax", color=BLUE, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=3)
        ax_a.scatter([85.7, 88.0, 90.3, 92.6, 94.9], [33.8] * 5, s=28, color=BLUE, zorder=3)
        btext(ax_a, nb, 90.3, 27.0, "$|\\mathcal{N}_s| = 49$", color=BLUE, fontsize=7.6, ha="center", va="center", zorder=3)

        tag3 = (70.4, 8.2, 26.0, 8.4)
        rbox(ax_a, *tag3, fc=RED_SOFT, ec=RED_BD, lw=0.85, r=1.2, z=2)
        btext(ax_a, tag3, 83.4, 12.4, "Denominator Bias $\\log(|\\mathcal{N}_s|/|\\mathcal{O}_s|)$",
              color=RED, fontsize=7.3, fontweight="bold", ha="center", va="center", zorder=3)

        # =========================================================================
        # BOTTOM PANEL (b): USRP-Signed Architecture & Two-Stage Training
        # =========================================================================
        ax_b = fig.add_subplot(gs[1, 0])
        ax_b.set_xlim(0, 100); ax_b.set_ylim(0, 100); ax_b.axis("off")

        rbox(ax_b, 0.7, 1.5, 98.6, 97.0, fc="#FFFFFF", ec=BLUE_BD, lw=1.1, r=2.0, z=0, shadow=True)
        ax_b.text(50.0, 94.0, "(b) USRP-Signed: Unified Global-Softmax Architecture and Two-Stage Training (2.7M Params, <3 ms Online)",
                  color=BLUE, fontsize=10.5, fontweight="bold", ha="center", va="center", zorder=3)

        # --- COLUMN 1: Three Orthogonal ID-Free Causal Input Streams (x=2.3..23.3) ---
        ax_b.text(12.8, 86.2, "ID-Free Causal Inputs", color=MUTED, fontsize=8.1, fontweight="bold", ha="center", va="center")

        # Stream 1: Frozen Semantics
        s1 = (2.3, 62.5, 21.0, 20.5)
        rbox(ax_b, *s1, fc=BLUE_TINT, ec=BLUE_BD, lw=0.95, r=1.5, z=2, shadow=True)
        btext(ax_b, s1, 12.8, 78.6, "Frozen Semantics (Offline)", color=BLUE, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=3)
        c_q = (3.8, 70.6, 18.0, 4.9)
        rbox(ax_b, *c_q, fc="#FFFFFF", ec="#B8CFE4", lw=0.8, r=0.8, z=3)
        btext(ax_b, c_q, 12.8, 73.05, "Qwen3-8B query/history", color=INK, fontsize=7.3, ha="center", va="center", zorder=4)
        c_j = (3.8, 64.3, 18.0, 4.9)
        rbox(ax_b, *c_j, fc="#FFFFFF", ec="#B8CFE4", lw=0.8, r=0.8, z=3)
        btext(ax_b, c_j, 12.8, 66.75, "Jina-v3.5 cross-encoder", color=INK, fontsize=7.3, ha="center", va="center", zorder=4)

        # Stream 2: Causal Funnel Priors
        s2 = (2.3, 41.2, 21.0, 17.5)
        rbox(ax_b, *s2, fc=BG_SOFT, ec="#94A3B8", lw=0.95, r=1.5, z=2, shadow=True)
        btext(ax_b, s2, 12.8, 54.0, "Causal Funnel Priors $b_s(c)$", color=INK, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, s2, 12.8, 46.5, "Strict $<t_{\\mathrm{cut}}$ item/query/seller rates", color=SLATE, fontsize=7.1, ha="center", va="center", zorder=3)

        # Stream 3: Signed Behavioral Dynamics
        s3 = (2.3, 7.5, 21.0, 30.0)
        rbox(ax_b, *s3, fc="#FFFFFF", ec=BLUE_BD, lw=0.95, r=1.5, z=2, shadow=True)
        btext(ax_b, s3, 12.8, 33.4, "Signed Behavioral Dynamics", color=BLUE, fontsize=8.0, fontweight="bold", ha="center", va="center", zorder=3)

        d_pos = (3.8, 24.0, 18.0, 5.9)
        rbox(ax_b, *d_pos, fc=BLUE_SOFT, ec=BLUE_BD, lw=0.8, r=0.8, z=3)
        btext(ax_b, d_pos, 12.8, 26.95, "+  Bought Loyalty", color=BLUE, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

        d_neg = (3.8, 16.6, 18.0, 5.9)
        rbox(ax_b, *d_neg, fc=RED_SOFT, ec=RED_BD, lw=0.8, r=0.8, z=3)
        btext(ax_b, d_neg, 12.8, 19.55, "−  Unbought Clicks & Skips", color=RED, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

        d_q = (3.8, 9.2, 18.0, 5.9)
        rbox(ax_b, *d_q, fc=BG_SOFT, ec=BORDER, lw=0.8, r=0.8, z=3)
        btext(ax_b, d_q, 12.8, 12.15, "Velocity & Query Shift $\\Delta q$", color=SLATE, fontsize=7.3, ha="center", va="center", zorder=4)

        # Smooth rounded merge bus from the 3 input streams into the Shared Trunk (clean bus routing!)
        bus_x = 26.2
        smooth_ortho_path(ax_b, [(23.4, 72.7), (bus_x, 72.7), (bus_x, 50.0)],
                          rad_x=1.4, rad_y=3.2, color=BLUE_MID, lw=1.15, z=4, with_arrow=False)
        smooth_ortho_path(ax_b, [(23.4, 50.0), (28.5, 50.0)],
                          color=BLUE_MID, lw=1.25, z=4, with_arrow=True, head=4.2)
        smooth_ortho_path(ax_b, [(23.4, 22.5), (bus_x, 22.5), (bus_x, 50.0)],
                          rad_x=1.4, rad_y=3.2, color=BLUE_MID, lw=1.15, z=4, with_arrow=False)
        # Clean junction dot on merge bus
        ax_b.scatter([bus_x], [50.0], s=24, color=BLUE_MID, zorder=5)

        # --- COLUMN 2: Shared Trunk Container (Two-Stage Curriculum + Stacked 2x Set Transformer) ---
        tr_outer = (28.7, 7.5, 39.2, 74.5)
        rbox(ax_b, *tr_outer, fc=BG_PANEL, ec=BLUE_BD, lw=1.0, r=1.8, z=1, ls=(0, (5, 3)))
        btext(ax_b, tr_outer, 48.3, 78.6, "Shared Trunk Training & Uncapped Listwise Encoding",
              color=BLUE, fontsize=8.1, fontweight="bold", ha="center", va="center", zorder=3)

        # Left side of Trunk: Two-Stage Curriculum
        st1 = (30.5, 51.5, 13.8, 21.5)
        rbox(ax_b, *st1, fc="#FFFFFF", ec=BLUE, lw=1.0, r=1.3, z=2, shadow=True)
        btext(ax_b, st1, 37.4, 68.2, "Stage 1", color=BLUE, fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, st1, 37.4, 62.0, "Click Pretraining", color=INK, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, st1, 37.4, 55.8, "650k click sessions", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=3)

        sleek_arrow(ax_b, 37.4, 51.2, 37.4, 44.3, color=BLUE, lw=1.3, head=4.2)

        st2 = (30.5, 22.2, 13.8, 21.5)
        rbox(ax_b, *st2, fc=BLUE_SOFT, ec=BLUE, lw=1.15, r=1.3, z=2, shadow=True)
        btext(ax_b, st2, 37.4, 39.0, "Stage 2", color=BLUE, fontsize=7.9, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, st2, 37.4, 32.8, "Purchase Fine-Tune", color=INK, fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, st2, 37.4, 26.6, "138k buy sessions", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=3)

        reg_b = (30.5, 9.8, 13.8, 8.8)
        rbox(ax_b, *reg_b, fc="#FFFFFF", ec=BORDER, lw=0.9, r=1.0, z=2)
        btext(ax_b, reg_b, 37.4, 15.8, "Residual Purchase Bypass", color=SLATE, fontsize=6.7, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, reg_b, 37.4, 11.9, "+ Repeat Teacher Anchor", color=MUTED, fontsize=6.6, ha="center", va="center", zorder=3)
        sleek_arrow(ax_b, 37.4, 18.9, 37.4, 21.9, color=ARROW_C, lw=1.05, head=3.5)

        # Smooth connector from Curriculum -> Stacked 2x Transformer
        sleek_arrow(ax_b, 44.6, 47.0, 47.1, 47.0, color=BLUE, lw=1.45, head=4.5)

        # Right side of Trunk: CANONICAL STACKED 2x BIDIRECTIONAL SET TRANSFORMER BLOCK!
        # Back-layer depth card (signals 2 stacked identical Transformer encoder blocks!)
        rbox(ax_b, 48.3, 12.2, 18.2, 62.6, fc="#EBF2F8", ec=BLUE_BD, lw=0.9, r=1.5, z=1.7)
        # Front-layer main card
        tf_box = (47.3, 10.2, 18.2, 62.6)
        rbox(ax_b, *tf_box, fc="#FFFFFF", ec=BLUE, lw=1.25, r=1.5, z=2, shadow=True)

        # Clean "×2" stacked pill badge in upper-right corner of the card
        badge = (61.2, 67.2, 3.6, 4.3)
        rbox(ax_b, *badge, fc=BLUE, ec="none", lw=0, r=0.8, z=3)
        btext(ax_b, badge, 63.0, 69.35, "×2", color="#FFFFFF", fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

        btext(ax_b, tf_box, 54.4, 69.2, "Set Transformer", color=BLUE, fontsize=8.3, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, tf_box, 54.4, 64.5, "Bidirectional · No Pos. Enc.", color=MUTED, fontsize=6.6, ha="center", va="center", zorder=3)

        # Canonical stacked sub-layers inside Transformer Block (top -> bottom, sleek & balanced)
        # 1. Multi-Head Self-Attention (all M candidates)
        mha_b = (49.8, 49.4, 14.3, 11.4)
        rbox(ax_b, *mha_b, fc=BLUE_SOFT, ec=BLUE_BD, lw=0.95, r=1.0, z=3)
        btext(ax_b, mha_b, 56.95, 57.1, "Multi-Head Self-Attention", color=BLUE, fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=4)
        btext(ax_b, mha_b, 56.95, 52.3, "Uncapped all-$M$ slate", color=SLATE, fontsize=6.5, ha="center", va="center", zorder=4)

        sleek_arrow(ax_b, 56.95, 49.1, 56.95, 45.9, color=BLUE, lw=1.0, head=3.2)

        # 2. Add & LayerNorm 1
        ln1_b = (49.8, 40.3, 14.3, 5.2)
        rbox(ax_b, *ln1_b, fc=BG_SOFT, ec=BORDER, lw=0.85, r=0.8, z=3)
        btext(ax_b, ln1_b, 56.95, 42.9, "Add & LayerNorm", color=SLATE, fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=4)

        sleek_arrow(ax_b, 56.95, 40.0, 56.95, 36.8, color=BLUE, lw=1.0, head=3.2)

        # 3. Feed-Forward Network (FFN)
        ffn_b = (49.8, 28.5, 14.3, 7.9)
        rbox(ax_b, *ffn_b, fc=BLUE_TINT, ec=BLUE_BD, lw=0.9, r=1.0, z=3)
        btext(ax_b, ffn_b, 56.95, 32.45, "Feed-Forward (FFN)", color=INK, fontsize=7.0, fontweight="bold", ha="center", va="center", zorder=4)

        sleek_arrow(ax_b, 56.95, 28.2, 56.95, 25.0, color=BLUE, lw=1.0, head=3.2)

        # 4. Add & LayerNorm 2
        ln2_b = (49.8, 19.4, 14.3, 5.2)
        rbox(ax_b, *ln2_b, fc=BG_SOFT, ec=BORDER, lw=0.85, r=0.8, z=3)
        btext(ax_b, ln2_b, 56.95, 22.0, "Add & LayerNorm", color=SLATE, fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=4)

        # Two graceful internal residual skip arcs along the left gutter of the Transformer block!
        bezier_arrow(ax_b, (49.7, 59.5), (48.0, 58.2), (48.0, 44.2), (49.6, 42.9),
                     color=BLUE_BD, lw=1.0, z=4, head=2.8)
        bezier_arrow(ax_b, (49.7, 38.5), (48.0, 37.2), (48.0, 23.3), (49.6, 22.0),
                     color=BLUE_BD, lw=1.0, z=4, head=2.8)

        # Residual gate equation strip at bottom of block
        btext(ax_b, tf_box, 56.4, 14.2, "$h_{\\mathrm{ctx}} = h_{\\mathrm{pt}} + \\lambda\\,\\mathrm{TF}(h_{\\mathrm{pt}})$",
              color=MUTED, fontsize=7.1, ha="center", va="center", zorder=3)

        # --- Smooth Rounded-Corner Residual Anchor Skip from Funnel Priors -> (+) ---
        # Branch cleanly upward from the Causal Funnel Priors top-right tap point -> glide above trunk -> curve cleanly into (+)
        ax_b.scatter([24.7], [50.0], s=22, facecolor="#FFFFFF", edgecolor=SLATE, linewidth=1.1, zorder=5.2)
        smooth_ortho_path(
            ax_b,
            [(24.7, 50.0), (24.7, 86.2), (72.6, 86.2), (72.6, 51.6)],
            rad_x=2.0, rad_y=4.2,
            color=SLATE, lw=1.1, ls=(0, (4, 3)), z=3.5, with_arrow=True, head=4.0,
        )
        # Crisp inline pill backing so dashed line never crosses text
        ax_b.text(
            48.8, 86.2, "  Zero-initialized residual anchor  $\\alpha b_s(c)$  ",
            color=SLATE, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=5,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor="none"),
        )

        # --- COLUMN 3: Residual Addition (+) + Logit-Space Gate + ONE Unified Global Softmax ---
        sleek_arrow(ax_b, 68.0, 47.0, 70.6, 47.0, color=BLUE, lw=1.45, head=4.5)

        # Sleek circular (+) summation node with subtle shadow
        ax_b.scatter([72.75], [46.3], s=440, facecolor="#0F172A", edgecolor="none", alpha=0.06, zorder=3.5)
        ax_b.scatter([72.6], [47.0], s=410, facecolor="#FFFFFF", edgecolor=BLUE, linewidth=1.35, zorder=4)
        ax_b.text(72.6, 47.15, "+", color=BLUE, fontsize=12.5, fontweight="bold", ha="center", va="center", zorder=5)

        # Logit-Space Gate card below (+)
        lg_box = (68.5, 16.5, 8.2, 17.5)
        rbox(ax_b, *lg_box, fc=BG_SOFT, ec="#94A3B8", lw=0.95, r=1.2, z=2, shadow=True)
        btext(ax_b, lg_box, 72.6, 29.2, "Logit Gate", color=INK, fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, lg_box, 72.6, 22.0, "$\\pm\\lambda_g(\\sigma(\\gamma_s)-\\frac{1}{2})$", color=SLATE, fontsize=6.7, ha="center", va="center", zorder=3)
        sleek_arrow(ax_b, 72.6, 34.4, 72.6, 42.2, color=ARROW_C, lw=1.15, head=4.0)

        sleek_arrow(ax_b, 74.6, 47.0, 78.3, 47.0, color=BLUE, lw=1.5, head=4.6)

        # Final Box: ONE Unified Global Softmax
        out_b = (78.6, 15.5, 19.1, 63.0)
        rbox(ax_b, *out_b, fc=BLUE_TINT, ec=BLUE, lw=1.25, r=1.6, z=2, shadow=True)
        btext(ax_b, out_b, 88.15, 73.8, "ONE Unified", color=BLUE, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, out_b, 88.15, 68.1, "Global Softmax", color=BLUE, fontsize=8.5, fontweight="bold", ha="center", va="center", zorder=3)
        btext(ax_b, out_b, 88.15, 61.8, "Zero pool-size bias", color=MUTED, fontsize=7.1, ha="center", va="center", zorder=3)

        # Minimalist rounded probability bars
        base_y = 32.0
        ax_b.plot([80.5, 95.8], [base_y, base_y], color="#64748B", lw=0.9, zorder=3)
        bars_x = [81.5, 84.0, 86.5, 89.0, 93.6]
        bars_h = [21.0, 14.5, 10.0, 6.8, 3.0]
        bars_c = [BLUE, BLUE, BLUE_MID, BLUE_BD, RED]
        bars_t = ["#1", "#2", "#3", "#4", "#M"]
        for bx, bh, bc, bt in zip(bars_x, bars_h, bars_c, bars_t):
            rbox(ax_b, bx, base_y, 1.75, bh, fc=bc, ec="none", lw=0, r=0.35, z=3)
            ax_b.text(bx + 0.875, base_y - 3.6, bt, color=RED if bt == "#M" else SLATE,
                      fontsize=6.9, fontweight="bold" if bt in ("#1", "#M") else "normal",
                      ha="center", va="center", zorder=4)
        ax_b.text(91.9, base_y + 2.6, "...", color=MUTED, fontsize=8.5, ha="center", va="center")

        # Crisp inline legend
        rbox(ax_b, 86.8, 53.2, 1.4, 2.4, fc=BLUE, ec="none", lw=0, r=0.25, z=4)
        ax_b.text(88.8, 54.4, "New items", color=INK, fontsize=6.8, ha="left", va="center", zorder=4)
        rbox(ax_b, 86.8, 48.6, 1.4, 2.4, fc=RED, ec="none", lw=0, r=0.25, z=4)
        ax_b.text(88.8, 49.8, "Seen distractor", color=RED, fontsize=6.8, ha="left", va="center", zorder=4)

        # Bottom sleek serving latency pill
        srv_b = (80.4, 18.0, 15.5, 6.2)
        rbox(ax_b, *srv_b, fc="#FFFFFF", ec=BLUE_BD, lw=0.9, r=1.0, z=3)
        btext(ax_b, srv_b, 88.15, 21.1, "Single pass · <3 ms", color=BLUE, fontsize=7.4, fontweight="bold", ha="center", va="center", zorder=4)

        # Programmatic Audit Gate
        hits, ax_ov, box_ov = audit_figure(fig, box_checks)
        print(f"[AUDIT] collisions={len(hits)}, ax_overflows={len(ax_ov)}, box_overflows={len(box_ov)}")
        for a, b in hits[:10]:
            print(f"  COLLISION: {a!r} <--> {b!r}")
        for ov in ax_ov[:10]:
            print(f"  AX_OVERFLOW:  {ov}")
        for ov in box_ov[:10]:
            print(f"  BOX_OVERFLOW: {ov}")

        out_pdf = out_dir / "fig2_architecture.pdf"
        out_jpg = out_dir / "fig2_architecture_preview.jpg"
        fig.savefig(out_pdf, format="pdf")
        fig.savefig(out_jpg, format="jpeg", dpi=180, pil_kwargs={"quality": 92})
        plt.close(fig)
        print("WROTE:", out_pdf, out_jpg)
        if hits or ax_ov or box_ov:
            raise SystemExit(2)
    finally:
        tmp_ctx.cleanup()


def main():
    parser = argparse.ArgumentParser(description="Build SIGIR 2027 Figure 3 architecture vector PDF.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF/preview.")
    parser.add_argument("--font-dir", type=Path, default=None, help="Optional directory containing unpacked AvenirNext-*.ttf.")
    args = parser.parse_args()
    build(out_dir=args.out_dir, font_dir=args.font_dir)


if __name__ == "__main__":
    main()
