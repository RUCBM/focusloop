"""
Double-column ACL ablation figure for FocusLoop Section 2
(Where to Extract the <act> Query):
  - ablation_query_source.{pdf,png,svg}:
      Left: Final VLM Transformer Layer (Layer L) schematic with taps (a)-(e).
      Right: Stage-2 Full ScreenSpot-Pro validation accuracy curve.
  - ablation_query_source_curves_left.{pdf,png}:
      Left: Stage-2 Full validation accuracy curve; Right: Layer L schematic.

Visual language unified with pareto_dsv2.pdf, teaser_realdata.pdf,
efficiency_bar.pdf, ablation_loop2.pdf, and main_figure_v4.pdf:
  - DejaVu Sans, crisp 4-sided frame (lw=0.8), #dfdfdf dashed grid (lw=0.55)
  - Soft-tinted academic palette aligned with ablation_loop2.pdf (#f06b6f / #6db0de)
  - Bold raw checkpoint curves (no smoothing), circle markers (o) for (a)-(d),
    and FocusLoop star markers (*) on every checkpoint of (e) Hidden State (ours).
"""

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.85,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def tint(hex_color: str, weight: float = 0.13):
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


C = {
    "ink": "#222222",
    "sub": "#5f6670",
    "muted": "#828994",
    "wire": "#585e68",
    "vlm": "#9ca3ad",
    "vlm_bg": "#f4f5f7",
    "norm_bg": "#fafbfc",
    "grid": "#e0e3e7",
    "frame": "#2b2b2b",
    "leg_edge": "#d0d4da",
    "red": "#eb6367",
    "red_text": "#d44449",
    "red_bg": "#fdeaea",
}

TAP_SPECS = {
    "q": {
        "letter": "a",
        "math": r"$Q$",
        "legend": r"(a) $Q$",
        "color": "#f6bf5c",
        "line": tint("#f6bf5c", 0.84),
        "bg": tint("#f6bf5c", 0.16),
        "marker": "o",
    },
    "k": {
        "letter": "b",
        "math": r"$K$",
        "legend": r"(b) $K$",
        "color": "#a278c4",
        "line": tint("#a278c4", 0.82),
        "bg": tint("#a278c4", 0.14),
        "marker": "o",
    },
    "v_proj": {
        "letter": "c",
        "math": r"$V$",
        "legend": r"(c) $V$",
        "color": "#5bc995",
        "line": tint("#5bc995", 0.82),
        "bg": tint("#5bc995", 0.15),
        "marker": "o",
    },
    "v_attn": {
        "letter": "d",
        "math": r"$V_{\mathrm{attn}}$",
        "legend": r"(d) $V_{\mathrm{attn}}$",
        "color": "#6db0de",
        "line": tint("#6db0de", 0.84),
        "bg": tint("#6db0de", 0.16),
        "marker": "o",
    },
    "hidden": {
        "letter": "e",
        "math": "Hidden State",
        "legend": "(e) Hidden State (ours)",
        "color": "#f0686c",
        "line": tint("#f0686c", 0.84),
        "bg": "#fdeaea",
        "marker": "*",
    },
}

DASH_DATA_DIR = Path(__file__).resolve().parents[1] / "raw_data" / "fig7_query_source_curves"
WARMUP_INIT = {
    "q": 54.14,
    "k": 52.56,
    "v_proj": 51.49,
    "v_attn": 52.12,
    "hidden": 53.76,
}


def load_jsonl(path: Path):
    rows = []
    if path.exists():
        for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = ln.strip()
            if s.startswith("{"):
                try:
                    rows.append(json.loads(s))
                except json.JSONDecodeError:
                    pass
    return rows


def eval_curve(rows, key="screenspot_pro/click_accuracy", prepend_zero=None):
    by_step = {}
    for r in rows:
        if key in r and (r["step"] % 2000 == 0 or r["step"] == 15390):
            by_step[int(r["step"])] = 100.0 * float(r[key])
    if prepend_zero is not None and 0 not in by_step:
        by_step[0] = prepend_zero
    if not by_step:
        return np.array([]), np.array([])
    pts = sorted((st / 1000.0, val) for st, val in by_step.items())
    return np.array([p[0] for p in pts]), np.array([p[1] for p in pts])


def load_full_val_curves():
    raw = {
        "q": load_jsonl(DASH_DATA_DIR / "n4_Full.txt"),
        "k": load_jsonl(DASH_DATA_DIR / "n0k_Full.txt"),
        "v_proj": load_jsonl(DASH_DATA_DIR / "n6_Full.txt"),
        "v_attn": load_jsonl(DASH_DATA_DIR / "n7_Full.txt"),
        "hidden": load_jsonl(DASH_DATA_DIR / "baseline8b_full_metrics.jsonl"),
    }
    return {
        k: eval_curve(rows, prepend_zero=WARMUP_INIT.get(k))
        for k, rows in raw.items()
    }


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    label="",
    fc="#FFFFFF",
    ec="#454a52",
    tc="#1a1a1a",
    lw=1.2,
    ls="-",
    radius=1.0,
    fontsize=8.6,
    bold=True,
    zorder=4,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(patch)
    if label:
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=tc,
            zorder=zorder + 1,
        )
    return patch


def draw_ortho_arrow(
    ax,
    pts,
    color="#454a52",
    lw=1.25,
    ls="-",
    arrow_end=True,
    head_len=0.92,
    head_w=0.62,
    zorder=5,
):
    pts = [tuple(p) for p in pts]
    if len(pts) < 2:
        return

    line_pts = list(pts)
    if arrow_end:
        p_prev = np.array(pts[-2], dtype=float)
        p_end = np.array(pts[-1], dtype=float)
        vec = p_end - p_prev
        seg_len = np.linalg.norm(vec)
        if seg_len > 1e-6:
            u = vec / seg_len
            n = np.array([-u[1], u[0]])
            hl = min(head_len, seg_len * 0.72)
            base = p_end - u * hl
            line_pts[-1] = tuple(base + u * (hl * 0.22))
            tri = Polygon(
                [tuple(p_end), tuple(base + n * head_w), tuple(base - n * head_w)],
                closed=True,
                facecolor=color,
                edgecolor=color,
                linewidth=0.45,
                joinstyle="miter",
                zorder=zorder + 1,
            )
            ax.add_patch(tri)

    xs = [p[0] for p in line_pts]
    ys = [p[1] for p in line_pts]
    ax.plot(
        xs,
        ys,
        color=color,
        linewidth=lw,
        linestyle=ls,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=zorder,
    )


def draw_adder(ax, cx, cy, r=1.12, ec="#454a52", lw=1.2, zorder=6):
    circ = Circle((cx, cy), r, facecolor="#FFFFFF", edgecolor=ec, linewidth=lw, zorder=zorder)
    ax.add_patch(circ)
    s = r * 0.55
    ax.plot([cx - s, cx + s], [cy, cy], color=ec, lw=1.15, solid_capstyle="round", zorder=zorder + 1)
    ax.plot([cx, cx], [cy - s, cy + s], color=ec, lw=1.15, solid_capstyle="round", zorder=zorder + 1)


def draw_tap_callout(
    ax,
    tap_x,
    tap_y,
    letter,
    text,
    pill_w,
    stub_len=1.85,
    pill_h=2.95,
    accent="#1f77b4",
    bg="#e3eef8",
    highlight=False,
    fontsize=8.8,
    text_dy=-0.02,
    zorder=7,
):
    dot_r = 0.50 if highlight else 0.43
    ax.add_patch(
        Circle(
            (tap_x, tap_y),
            dot_r,
            facecolor=accent,
            edgecolor="#1a1a1a" if highlight else "#FFFFFF",
            linewidth=0.65 if highlight else 0.75,
            zorder=zorder + 2,
        )
    )
    px = tap_x + stub_len
    py = tap_y - pill_h / 2
    ax.plot(
        [tap_x, px],
        [tap_y, tap_y],
        color=accent,
        lw=1.45 if highlight else 1.15,
        ls="-" if highlight else (0, (2.0, 1.3)),
        solid_capstyle="round",
        zorder=zorder,
    )

    pill = FancyBboxPatch(
        (px, py),
        pill_w,
        pill_h,
        boxstyle=f"round,pad=0,rounding_size={pill_h / 2}",
        facecolor=bg,
        edgecolor=accent,
        linewidth=1.4 if highlight else 1.05,
        zorder=zorder + 1,
    )
    ax.add_patch(pill)

    badge_r = pill_h * 0.40
    bx = px + badge_r + 0.30
    by = tap_y
    ax.add_patch(
        Circle((bx, by), badge_r, facecolor=accent, edgecolor=accent, linewidth=0.6, zorder=zorder + 2)
    )
    ax.text(
        bx,
        by - 0.02,
        letter,
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color="#FFFFFF",
        zorder=zorder + 3,
    )

    tx_left = bx + badge_r + 0.30
    tx_right = px + pill_w - 0.50
    ax.text(
        (tx_left + tx_right) / 2,
        tap_y + text_dy,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if highlight else "normal",
        color=C["red_text"] if highlight else C["ink"],
        zorder=zorder + 3,
    )


def draw_schematic_on_canvas(ax, x_offset=0.0):
    """Compact Layer L schematic spanning y in [1.6, 68.4] on an [0..158] x [0..70] canvas."""
    layer_x0, layer_x1 = 2.4 + x_offset, 66.2 + x_offset
    layer_y0, layer_y1 = 8.4, 62.6
    x_res = 6.9 + x_offset
    x_q, x_k, x_v = 15.4 + x_offset, 33.0 + x_offset, 50.6 + x_offset
    x_mid = x_k

    # Outer Layer-L container (styled like main_figure_v4 LLM block)
    draw_box(
        ax,
        layer_x0,
        layer_y0,
        layer_x1 - layer_x0,
        layer_y1 - layer_y0,
        fc=C["vlm_bg"],
        ec=C["vlm"],
        lw=1.25,
        radius=1.5,
        zorder=1,
    )
    ax.text(
        layer_x0 + 2.0,
        layer_y1 - 2.0,
        "Last Transformer Layer",
        ha="left",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color=C["ink"],
        zorder=3,
    )
    ax.text(
        layer_x1 - 2.0,
        layer_y1 - 2.0,
        "Layer L",
        ha="right",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color=C["sub"],
        zorder=3,
    )

    # Top input <act>
    in_w, in_h = 26.8, 3.4
    in_x, in_y = x_mid - in_w / 2, 64.7
    draw_box(
        ax,
        in_x,
        in_y,
        in_w,
        in_h,
        label=r"Input <act>  ($h^{(L-1)}$)",
        fc="#FFFFFF",
        ec=C["wire"],
        tc=C["ink"],
        lw=1.2,
        radius=0.95,
        fontsize=8.6,
        bold=True,
        zorder=4,
    )

    y_split1 = 59.3
    norm1_w, norm1_h = 19.2, 2.85
    norm1_y = 55.1
    draw_ortho_arrow(ax, [(x_mid, in_y), (x_mid, norm1_y + norm1_h)], color=C["wire"], lw=1.25, head_len=0.82, head_w=0.56)
    ax.add_patch(Circle((x_mid, y_split1), 0.36, fc=C["wire"], ec="none", zorder=6))
    draw_box(
        ax,
        x_mid - norm1_w / 2,
        norm1_y,
        norm1_w,
        norm1_h,
        label="RMSNorm",
        fc=C["norm_bg"],
        ec=C["vlm"],
        tc=C["ink"],
        lw=1.05,
        radius=0.85,
        fontsize=8.2,
        bold=False,
        zorder=4,
    )

    y_fan = 53.6
    proj_w, proj_h = 9.5, 3.25
    proj_y = 48.8
    ax.plot([x_mid, x_mid], [norm1_y, y_fan], color=C["wire"], lw=1.25, zorder=5)
    ax.plot([x_q, x_v], [y_fan, y_fan], color=C["wire"], lw=1.25, solid_capstyle="round", zorder=5)
    ax.add_patch(Circle((x_mid, y_fan), 0.33, fc=C["wire"], ec="none", zorder=6))

    for cx, lbl in [(x_q, "Q Proj"), (x_k, "K Proj"), (x_v, "V Proj")]:
        draw_ortho_arrow(ax, [(cx, y_fan), (cx, proj_y + proj_h)], color=C["wire"], lw=1.2, head_len=0.80, head_w=0.55)
        draw_box(
            ax,
            cx - proj_w / 2,
            proj_y,
            proj_w,
            proj_h,
            label=lbl,
            fc="#FFFFFF",
            ec=C["wire"],
            tc=C["ink"],
            lw=1.15,
            radius=0.85,
            fontsize=8.4,
            bold=True,
            zorder=4,
        )

    y_tap_abc = 46.4
    rope_w, rope_h = 7.8, 2.4
    rope_y = 41.7
    attn_h = 3.65
    attn_y = 36.3
    attn_x0, attn_x1 = x_q - proj_w / 2, x_v + proj_w / 2

    for cx in (x_q, x_k):
        draw_ortho_arrow(ax, [(cx, proj_y), (cx, rope_y + rope_h)], color=C["wire"], lw=1.2, arrow_end=False)
        draw_box(
            ax,
            cx - rope_w / 2,
            rope_y,
            rope_w,
            rope_h,
            label="RoPE",
            fc=C["norm_bg"],
            ec=C["vlm"],
            tc=C["sub"],
            lw=1.0,
            radius=0.75,
            fontsize=7.7,
            bold=False,
            zorder=4,
        )
        draw_ortho_arrow(ax, [(cx, rope_y), (cx, attn_y + attn_h)], color=C["wire"], lw=1.2, head_len=0.80, head_w=0.55)

    draw_ortho_arrow(ax, [(x_v, proj_y), (x_v, attn_y + attn_h)], color=C["wire"], lw=1.2, head_len=0.80, head_w=0.55)

    for cx, key in [(x_q, "q"), (x_k, "k"), (x_v, "v_proj")]:
        sp = TAP_SPECS[key]
        draw_tap_callout(
            ax,
            cx,
            y_tap_abc,
            sp["letter"],
            sp["math"],
            pill_w=7.6,
            stub_len=1.75,
            pill_h=2.85,
            accent=sp["color"],
            bg=sp["bg"],
            fontsize=8.7,
            text_dy=-0.02,
        )

    draw_box(
        ax,
        attn_x0,
        attn_y,
        attn_x1 - attn_x0,
        attn_h,
        label="Causal Self-Attention",
        fc="#FFFFFF",
        ec=C["wire"],
        tc=C["ink"],
        lw=1.2,
        radius=0.95,
        fontsize=8.8,
        bold=True,
        zorder=4,
    )

    y_tap_d = 34.0
    oproj_w, oproj_h = 19.2, 3.0
    oproj_y = 28.9
    draw_ortho_arrow(ax, [(x_mid, attn_y), (x_mid, oproj_y + oproj_h)], color=C["wire"], lw=1.25, head_len=0.82, head_w=0.56)
    sp_d = TAP_SPECS["v_attn"]
    draw_tap_callout(
        ax,
        x_mid,
        y_tap_d,
        sp_d["letter"],
        sp_d["math"],
        pill_w=10.8,
        stub_len=1.95,
        pill_h=2.85,
        accent=sp_d["color"],
        bg=sp_d["bg"],
        fontsize=8.7,
        text_dy=-0.08,
    )

    draw_box(
        ax,
        x_mid - oproj_w / 2,
        oproj_y,
        oproj_w,
        oproj_h,
        label=r"O Proj  ($W_O$)",
        fc="#FFFFFF",
        ec=C["wire"],
        tc=C["ink"],
        lw=1.15,
        radius=0.85,
        fontsize=8.5,
        bold=True,
        zorder=4,
    )

    y_add1 = 26.6
    add_r = 1.08
    draw_adder(ax, x_mid, y_add1, r=add_r, ec=C["wire"], lw=1.15)
    draw_ortho_arrow(ax, [(x_mid, oproj_y), (x_mid, y_add1 + add_r)], color=C["wire"], lw=1.25, arrow_end=False)
    draw_ortho_arrow(
        ax,
        [(x_mid, y_split1), (x_res, y_split1), (x_res, y_add1), (x_mid - add_r, y_add1)],
        color=C["wire"],
        lw=1.2,
        head_len=0.82,
        head_w=0.55,
    )

    y_split2 = 24.5
    norm2_w, norm2_h = 19.2, 2.85
    norm2_y = 20.5
    ffn_w, ffn_h = 19.2, 3.1
    ffn_y = 15.9
    y_add2 = 13.6

    draw_ortho_arrow(ax, [(x_mid, y_add1 - add_r), (x_mid, norm2_y + norm2_h)], color=C["wire"], lw=1.25, head_len=0.80, head_w=0.55)
    ax.add_patch(Circle((x_mid, y_split2), 0.36, fc=C["wire"], ec="none", zorder=6))

    draw_box(
        ax,
        x_mid - norm2_w / 2,
        norm2_y,
        norm2_w,
        norm2_h,
        label="RMSNorm",
        fc=C["norm_bg"],
        ec=C["vlm"],
        tc=C["ink"],
        lw=1.05,
        radius=0.85,
        fontsize=8.2,
        bold=False,
        zorder=4,
    )
    draw_ortho_arrow(ax, [(x_mid, norm2_y), (x_mid, ffn_y + ffn_h)], color=C["wire"], lw=1.25, head_len=0.80, head_w=0.55)
    draw_box(
        ax,
        x_mid - ffn_w / 2,
        ffn_y,
        ffn_w,
        ffn_h,
        label="FFN (MLP)",
        fc="#FFFFFF",
        ec=C["wire"],
        tc=C["ink"],
        lw=1.15,
        radius=0.85,
        fontsize=8.5,
        bold=True,
        zorder=4,
    )

    draw_adder(ax, x_mid, y_add2, r=add_r, ec=C["wire"], lw=1.15)
    draw_ortho_arrow(ax, [(x_mid, ffn_y), (x_mid, y_add2 + add_r)], color=C["wire"], lw=1.25, arrow_end=False)
    draw_ortho_arrow(
        ax,
        [(x_mid, y_split2), (x_res, y_split2), (x_res, y_add2), (x_mid - add_r, y_add2)],
        color=C["wire"],
        lw=1.2,
        head_len=0.82,
        head_w=0.55,
    )

    y_tap_e = 10.7
    dec_w, dec_h = 28.8, 3.85
    dec_y = 1.7

    draw_ortho_arrow(ax, [(x_mid, y_add2 - add_r), (x_mid, y_tap_e)], color=C["wire"], lw=1.25, arrow_end=False)
    draw_ortho_arrow(ax, [(x_mid, y_tap_e), (x_mid, dec_y + dec_h)], color=C["red"], lw=1.65, head_len=0.92, head_w=0.64)

    sp_e = TAP_SPECS["hidden"]
    draw_tap_callout(
        ax,
        x_mid,
        y_tap_e,
        sp_e["letter"],
        sp_e["math"],
        pill_w=18.2,
        stub_len=1.95,
        pill_h=3.0,
        accent=sp_e["color"],
        bg=sp_e["bg"],
        highlight=True,
        fontsize=8.6,
        text_dy=-0.02,
    )

    # FocusLoop Decoder box matching main_figure_v4.png & ablation_loop2.png
    draw_box(
        ax,
        x_mid - dec_w / 2,
        dec_y,
        dec_w,
        dec_h,
        label="FocusLoop Decoder",
        fc=C["red_bg"],
        ec=C["red"],
        tc=C["red_text"],
        lw=1.45,
        radius=1.05,
        fontsize=9.0,
        bold=True,
        zorder=4,
    )
    ax.text(
        x_mid - 1.6,
        (layer_y0 + dec_y + dec_h) / 2,
        r"$q$",
        ha="right",
        va="center",
        fontsize=9.2,
        fontweight="bold",
        color=C["red_text"],
        zorder=6,
    )


def populate_single_full_acc(fig, ax_rect, curves):
    ax = fig.add_axes(ax_rect)
    ax.set_facecolor("#FFFFFF")

    # Crisp 4-sided frame + subtle dashed grid matching pareto_dsv2.pdf
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(C["frame"])
        ax.spines[side].set_linewidth(0.85)

    ax.grid(True, color=C["grid"], linestyle="--", linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)

    ax.set_xlim(-0.65, 16.15)
    ax.set_ylim(50.0, 70.8)
    ax.set_xticks([0, 3, 6, 9, 12, 15])
    ax.set_xticklabels(["0", "3k", "6k", "9k", "12k", "15k"])
    ax.set_yticks([50, 55, 60, 65, 70])
    ax.tick_params(
        axis="both",
        labelsize=8.8,
        colors=C["ink"],
        length=3.2,
        width=0.8,
        pad=2.8,
    )
    ax.set_ylabel("ScreenSpot-Pro Acc. (%)", fontsize=9.6, fontweight="bold", color=C["ink"], labelpad=4.5)
    ax.set_xlabel("Training Steps", fontsize=9.6, fontweight="bold", color=C["ink"], labelpad=4.5)

    # Subtle stage badge in top-left corner
    ax.text(
        0.026,
        0.952,
        "Stage-2 Full Fine-Tuning",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontstyle="italic",
        fontweight="bold",
        color="#68707a",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#f4f5f7", edgecolor="#dcdfe3", linewidth=0.55),
        zorder=7,
    )

    order = ["q", "k", "v_proj", "v_attn", "hidden"]

    for idx, k in enumerate(order):
        xs, ys = curves[k]
        if len(xs) == 0:
            continue
        sp = TAP_SPECS[k]
        is_h = k == "hidden"
        z_base = 5.5 if is_h else 3.2 + idx * 0.25

        # Exact raw checkpoint curve with thick soft-tinted line
        ax.plot(
            xs,
            ys,
            color=sp["line"],
            linewidth=3.25 if is_h else 2.55,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=z_base,
        )

        # Markers on EVERY checkpoint: stars (*) on highest curve (Hidden State), circles (o) on others
        if is_h:
            ax.plot(
                xs,
                ys,
                linestyle="None",
                marker="*",
                markersize=12.4,
                markerfacecolor=sp["color"],
                markeredgecolor="#262626",
                markeredgewidth=0.62,
                zorder=8.0,
            )
        else:
            ax.plot(
                xs,
                ys,
                linestyle="None",
                marker="o",
                markersize=5.8,
                markerfacecolor=sp["color"],
                markeredgecolor="#262626",
                markeredgewidth=0.52,
                zorder=z_base + 0.5,
            )

    # Legend styled identically to pareto_dsv2.py (white box, soft border, matching line & markers)
    handles = []
    for k in order:
        sp = TAP_SPECS[k]
        is_h = k == "hidden"
        handles.append(
            mlines.Line2D(
                [],
                [],
                color=sp["line"],
                linewidth=2.9 if is_h else 2.35,
                marker=sp["marker"],
                markersize=10.2 if is_h else 5.6,
                markerfacecolor=sp["color"],
                markeredgecolor="#262626",
                markeredgewidth=0.58 if is_h else 0.50,
                label=sp["legend"],
            )
        )
    leg = ax.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.982, 0.032),
        ncol=1,
        frameon=True,
        facecolor="white",
        edgecolor=C["leg_edge"],
        framealpha=0.94,
        fontsize=8.2,
        handlelength=1.85,
        handletextpad=0.52,
        borderpad=0.48,
        labelspacing=0.40,
    )
    leg.get_frame().set_linewidth(0.75)
    for idx, txt in enumerate(leg.get_texts()):
        txt.set_color(C["ink"])
        if idx == len(order) - 1:
            txt.set_fontweight("bold")
    return ax


def render_double_column(out_dir: Path, curves, schematic_side="left"):
    # Sleek landscape double-column proportions: curve panel aspect ~0.68 matches pareto_dsv2.pdf
    FIG_W, FIG_H = 10.2, 4.45
    XLIM, YLIM = 160.4, 70.0
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=350)
    fig.patch.set_facecolor("#FFFFFF")

    ax_canvas = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_canvas.set_facecolor("none")
    ax_canvas.set_xlim(0, XLIM)
    ax_canvas.set_ylim(0, YLIM)
    ax_canvas.set_aspect("equal")
    ax_canvas.axis("off")

    if schematic_side == "left":
        draw_schematic_on_canvas(ax_canvas, x_offset=0.0)
        ax_rect = [0.492, 0.132, 0.490, 0.816]
        stem = "fig7_ablation_query_source"
        exts = ("pdf", "png", "svg")
    else:
        draw_schematic_on_canvas(ax_canvas, x_offset=91.8)
        ax_rect = [0.062, 0.132, 0.496, 0.816]
        stem = "fig7_ablation_query_source_curves_left"
        exts = ("pdf", "png")

    populate_single_full_acc(fig, ax_rect, curves)

    for ext in exts:
        out_path = out_dir / f"{stem}.{ext}"
        fig.savefig(out_path, dpi=350 if ext == "png" else None, facecolor="#FFFFFF")
    plt.close(fig)
    print(f"Saved {stem}.{exts} to {out_dir}")


if __name__ == "__main__":
    out_d = Path(__file__).resolve().parents[1] / "outputs"
    out_d.mkdir(parents=True, exist_ok=True)
    full_curves = load_full_val_curves()
    render_double_column(out_d, full_curves, schematic_side="left")
    render_double_column(out_d, full_curves, schematic_side="right")
