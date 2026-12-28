"""Shared style for all publication figures.

Target print width in the ACM sigconf 2-column layout:
  figure*  -> 7.00 in  (full double-column width)
  figure   -> 3.33 in  (single column width)

Matplotlib figsize is chosen wider than the print target so that, after
LaTeX scales the PDF down to \\textwidth, body text lands at >=12pt and
titles at >=14-15pt. SCALE below is (figsize_width / print_width_in) and
is used to size every font so the *printed* result is large and legible.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# Vector text (not outlined bitmaps) so PDFs stay crisp and searchable.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = True

# Okabe-Ito colorblind-safe palette.
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#8C8C8C",
}

PRINT_WIDTH_FULL = 7.00   # in, figure* (\textwidth)
PRINT_WIDTH_COL = 3.33    # in, figure (\columnwidth)
# main.tex includes fig2-fig5 at width=0.87\textwidth, so the *actual* printed
# width is 0.87 * 7.00 in. Font sizing must use this, otherwise every label
# lands ~13% smaller on paper than intended.
PRINT_WIDTH_087 = 0.87 * PRINT_WIDTH_FULL  # 6.09 in


def scale_for(fig_width_in, print_width_in=PRINT_WIDTH_FULL):
    """Font-size multiplier so printed text hits the target pt size."""
    return fig_width_in / print_width_in


def apply_fonts(scale, base_pt=12.3):
    """Set rcParams so that, once the figure is shrunk to print width,
    body text renders at ~base_pt and titles/labels proportionally larger."""
    body = base_pt * scale
    matplotlib.rcParams.update({
        "font.size": body,
        "axes.titlesize": body * 1.18,
        "axes.labelsize": body * 1.08,
        "xtick.labelsize": body * 0.92,
        "ytick.labelsize": body * 0.92,
        "legend.fontsize": body * 0.86,
        "figure.titlesize": body * 1.3,
    })
    return body


def clean_spines(ax, keep=("left", "bottom")):
    for side, spine in ax.spines.items():
        if side not in keep:
            spine.set_visible(False)
    for side in keep:
        ax.spines[side].set_linewidth(1.1)
        ax.spines[side].set_color("#333333")
    ax.tick_params(colors="#333333", width=1.0)


def _oriented_quad(t, renderer, pad=0.0):
    """Corner points of a Text artist's *rotated* box in device space.

    get_window_extent() only returns an axis-aligned bound, which massively
    over-reports collisions for labels rotated 40-90 deg. We rebuild the true
    oriented rectangle: measure the unrotated box, then rotate it about the
    anchor point (valid because every rotated label here uses
    rotation_mode="anchor").
    """
    import numpy as _np
    ang = float(t.get_rotation())
    if abs(ang) < 1e-6:
        bb = t.get_window_extent(renderer=renderer)
        return _np.array([[bb.x0 - pad, bb.y0 - pad], [bb.x1 + pad, bb.y0 - pad],
                          [bb.x1 + pad, bb.y1 + pad], [bb.x0 - pad, bb.y1 + pad]])
    old_rot, old_mode = t.get_rotation(), t.get_rotation_mode()
    t.set_rotation(0)
    t.set_rotation_mode(None)
    bb0 = t.get_window_extent(renderer=renderer)
    w, h = bb0.width, bb0.height
    t.set_rotation(old_rot)
    t.set_rotation_mode(old_mode)

    px, py = t.get_transform().transform(t.get_position())
    ha, va = t.get_horizontalalignment(), t.get_verticalalignment()
    x0 = {"left": 0.0, "center": -w / 2.0, "right": -w}[ha]
    y0 = {"bottom": 0.0, "baseline": 0.0, "center_baseline": -h / 2.0,
          "center": -h / 2.0, "top": -h}[va]
    local = _np.array([[x0 - pad, y0 - pad], [x0 + w + pad, y0 - pad],
                       [x0 + w + pad, y0 + h + pad], [x0 - pad, y0 + h + pad]])
    th = _np.deg2rad(ang)
    R = _np.array([[_np.cos(th), -_np.sin(th)], [_np.sin(th), _np.cos(th)]])
    return local @ R.T + _np.array([px, py])


def _quads_overlap(a, b):
    """Separating-axis test for two convex quads."""
    import numpy as _np
    for poly in (a, b):
        for i in range(len(poly)):
            edge = poly[(i + 1) % len(poly)] - poly[i]
            axis = _np.array([-edge[1], edge[0]])
            n = _np.hypot(*axis)
            if n == 0:
                continue
            axis = axis / n
            pa, pb = a @ axis, b @ axis
            if pa.max() <= pb.min() or pb.max() <= pa.min():
                return False
    return True


def _text_boxes(fig, pad=0.0):
    """Every *visible, on-axes* text artist with its oriented device quad."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    out = []
    for ai, ax in enumerate(fig.axes):
        axbb = ax.get_window_extent(renderer=r)
        items = [("text", t, True) for t in ax.texts]
        items += [("xtick", t, False) for t in ax.get_xticklabels()]
        items += [("ytick", t, False) for t in ax.get_yticklabels()]
        items += [("title", ax.title, False), ("xlabel", ax.xaxis.label, False),
                  ("ylabel", ax.yaxis.label, False)]
        leg = ax.get_legend()
        if leg is not None:
            items += [("legend", t, False) for t in leg.get_texts()]
        for kind, t, clip in items:
            if not t.get_text().strip() or not t.get_visible():
                continue
            try:
                q = _oriented_quad(t, r, pad=pad)
            except Exception:
                continue
            # Tick labels for ticks outside the current view are still live
            # artists; drop them so they do not create phantom collisions.
            if kind == "ytick" and not (axbb.y0 - 2 <= q[:, 1].mean() <= axbb.y1 + 2):
                continue
            if kind == "xtick" and not (axbb.x0 - 2 <= q[:, 0].mean() <= axbb.x1 + 2):
                continue
            if clip and not (axbb.x0 - 60 <= q[:, 0].mean() <= axbb.x1 + 60):
                continue
            out.append((ai, kind, t.get_text().replace("\n", "\\n"), q))
    return out


def overlap_report(fig, name="", pad=1.0):
    """Print every pair of text artists whose oriented boxes intersect.

    `pad` inflates each box (device px) so near-misses are flagged too.
    Returns the number of colliding pairs (0 == spotless).
    """
    boxes = _text_boxes(fig, pad=pad)
    hits = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            ai, ki, ti, qi = boxes[i]
            aj, kj, tj, qj = boxes[j]
            if _quads_overlap(qi, qj):
                hits += 1
                print(f"  [OVERLAP {name}] ax{ai}:{ki} '{ti}'  <->  "
                      f"ax{aj}:{kj} '{tj}'")
    print(f"  [{name}] text artists={len(boxes)} colliding pairs={hits}")
    return hits


def axes_widths(fig, name=""):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fw = fig.get_size_inches()[0] * fig.dpi
    for ai, ax in enumerate(fig.axes):
        bb = ax.get_window_extent(renderer=r)
        print(f"  [{name}] ax{ai} width={bb.width:.0f}px "
              f"({bb.width / fw * 100:.1f}% of canvas) height={bb.height:.0f}px")


def legend_fits(ax, leg, name="", margin=1.0):
    """Warn if a legend sticks out past its parent axes horizontally."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lb = leg.get_window_extent(renderer=r)
    ab = ax.get_window_extent(renderer=r)
    slack_l = lb.x0 - ab.x0
    slack_r = ab.x1 - lb.x1
    ok = slack_l >= -margin and slack_r >= -margin
    print(f"  [{name}] legend width={lb.width:.0f}px axes width={ab.width:.0f}px "
          f"slack L={slack_l:.0f} R={slack_r:.0f} {'OK' if ok else 'OVERFLOW'}")
    return ok


def savefig(fig, path):
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, format="pdf", bbox_inches="tight", pad_inches=0.14)
    # Also export a 300 DPI preview PNG alongside the PDF, under figures/preview/.
    fig_dir = os.path.dirname(os.path.abspath(path))
    stem = os.path.splitext(os.path.basename(path))[0]
    preview_dir = os.path.join(fig_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)
    preview_path = os.path.join(preview_dir, stem + ".png")
    fig.savefig(preview_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.08,
                facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")
    print(f"wrote {preview_path}")
