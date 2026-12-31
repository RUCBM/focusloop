#!/usr/bin/env python3
"""Render YOLO-style concept-driven main figure for Coordinate-Free 2-Loop GUI Grounding."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

mpl.rcParams["font.family"] = "DejaVu Sans"
mpl.rcParams["mathtext.fontset"] = "stixsans"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"


C = {
    "ink": "#1f1f1f",
    "sub": "#6b7078",
    "muted": "#a9adb3",
    "amber": "#D97706",
    "amber_bg": "#FFFBEB",
    "teal": "#0D9488",
    "teal_bg": "#F0FDFA",
    "indigo": "#e8000b",      # FocusLoop decoder = teaser red
    "indigo_bg": "#fde3e3",
    "violet": "#e8000b",      # <act> / query = teaser red
    "violet_bg": "#fde3e3",
    "vlm": "#8d939a",         # VLM backbone = teaser gray
    "vlm_bg": "#eef0f3",
    "blue": "#1f77b4",        # visual tokens = teaser blue
    "blue_bg": "#e3eef8",
    "red": "#DC2626",
    "red_bg": "#FEF2F2",
    "border": "#8d939a",
}


def make_visual_panels(screenshot_path: Path):
    """Create the 4 YOLO-style visual panels directly on the real GIMP screenshot."""
    base = Image.open(screenshot_path).convert("RGBA")
    W, H = base.size  # 1920 x 1080
    # Paint over the localized "Verktygsalternativ" tab strip so the zoomed crops show no Swedish UI text.
    ImageDraw.Draw(base).rectangle([0, 566, 345, 600], fill=(69, 69, 69, 255))
    cell = 120  # 16 x 9 coarse grid; (c=1, r=3) contains Pencil, Paintbrush, Stamp, Bandage!
    cols, rows = W // cell, H // cell  # 16, 9

    # -------------------------------------------------------------------------
    # Panel 1: Clean Raw Input Screenshot (no grid clutter on input!)
    # -------------------------------------------------------------------------
    p1 = base.copy()

    # -------------------------------------------------------------------------
    # Panel 2: Loop 1 Coarse Probability Heatmap overlaid on full screenshot
    # -------------------------------------------------------------------------
    # Darken the screenshot first so the heat colors read clearly against the dark GIMP theme.
    p2 = Image.alpha_composite(base.copy(), Image.new("RGBA", (W, H), (255, 255, 255, 25)))
    overlay2 = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(overlay2, "RGBA")

    # Coarse Gaussian-like probability centered near toolbar cell (c=1, r=3)
    for r in range(rows):
        for c in range(cols):
            dist = np.hypot((c - 1.15) * 0.95, (r - 2.95) * 0.95)
            dist2 = np.hypot(c - 14.0, (r - 6.2) * 1.2)  # weaker secondary peak: brush grid (multi-modal)
            x0, y0, x1, y1 = c * cell, r * cell, (c + 1) * cell, (r + 1) * cell
            if (c, r) == (1, 3):
                rgba = (203, 24, 29, 215)       # top-1: dark red (teaser Reds ramp)
            elif (c, r) in [(1, 2), (2, 3)]:
                rgba = (239, 59, 44, 195)       # next two
            elif dist < 2.2:
                rgba = (252, 146, 114, 170)     # warm halo
            elif (c, r) == (14, 6):
                rgba = (251, 106, 74, 165)      # secondary peak, lower prob.
            elif dist2 < 1.1:
                rgba = (252, 160, 130, 145)     # secondary halo
            elif dist < 3.6 or dist2 < 1.9:
                rgba = (253, 208, 190, 140)     # low
            else:
                rgba = (255, 240, 233, 120)     # very low: near-white pink
            d2.rectangle([x0, y0, x1, y1], fill=rgba, outline=(255, 255, 255, 170), width=2)

    # Highlight the 3x3 zoom window (c=0..2, r=2..4 -> x:0..360, y:240..600)
    p2 = Image.alpha_composite(p2, overlay2)
    d2_top = ImageDraw.Draw(p2, "RGBA")
    d2_top.rectangle([3, 240, 360, 600], outline=(31, 31, 31, 235), width=7)

    # -------------------------------------------------------------------------
    # Crop 3x3 Coarse Neighborhood around GIMP Toolbar: x=[0, 360], y=[240, 600]
    # Coarse cells in crop: c in {0, 1, 2}, r in {2, 3, 4} (each 120x120)
    # Selected Top-K coarse cells: {(1, 3), (1, 2), (2, 3)}
    # -------------------------------------------------------------------------
    crop_box = (0, 240, 360, 600)
    toolbar_crop = base.crop(crop_box).resize((540, 540), Image.Resampling.LANCZOS)
    sc = 540 // 3  # 180 px per coarse cell; 90 px per fine sub-cell!
    sf = sc // 2   # 90 px

    selected_local = {(1, 1), (1, 0), (2, 1)}  # corresponds to (c=1,r=3), (c=1,r=2), (c=2,r=3)

    # -------------------------------------------------------------------------
    # Panel 3: Selected Top-K Coarse Cells -> Split into 2x2 Fine Sub-Patches
    # -------------------------------------------------------------------------
    p3 = toolbar_crop.copy()
    ov3 = Image.new("RGBA", (540, 540), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(ov3, "RGBA")

    for lr in range(3):
        for lc in range(3):
            x0, y0, x1, y1 = lc * sc, lr * sc, (lc + 1) * sc, (lr + 1) * sc
            if (lc, lr) not in selected_local:
                # Dim unselected background coarse cells
                d3.rectangle([x0, y0, x1, y1], fill=(255, 255, 255, 185), outline=(169, 173, 179, 200), width=2)
            else:
                # Slight bright tint + subdivide into 2x2 fine sub-patches!
                pass
                mx, my = x0 + sf, y0 + sf
                # Dashed 2x2 internal split lines
                for seg in range(0, sc, 16):
                    d3.line([(x0 + seg, my), (min(x0 + seg + 9, x1), my)], fill=(94, 234, 212, 245), width=4)
                    d3.line([(mx, y0 + seg), (mx, min(y0 + seg + 9, y1))], fill=(94, 234, 212, 245), width=4)
                d3.rectangle([x0, y0, x1, y1], outline=(245, 158, 11, 255), width=5)

    p3 = Image.alpha_composite(p3, ov3)
    # No rank badges: the selection is a high-probability connected region, not a fixed Top-k.

    # -------------------------------------------------------------------------
    # Panel 4: Loop 2 Fine Probability Map + Exact Paintbrush Click
    # Target Paintbrush is in coarse (lc=1, lr=1), fine sub-cell (sc_sub=1, sr_sub=0)!
    # Exact pixel in original: (204, 378) -> in crop: (204, 138) -> scaled x1.5: (306, 207)
    #Notice 306 is inside [180+90=270, 360] and 207 is inside [180, 270] — DEAD CENTER!
    # -------------------------------------------------------------------------
    p4 = toolbar_crop.copy()
    ov4 = Image.new("RGBA", (540, 540), (0, 0, 0, 0))
    d4 = ImageDraw.Draw(ov4, "RGBA")

    for lr in range(3):
        for lc in range(3):
            x0, y0, x1, y1 = lc * sc, lr * sc, (lc + 1) * sc, (lr + 1) * sc
            if (lc, lr) not in selected_local:
                d4.rectangle([x0, y0, x1, y1], fill=(255, 255, 255, 185), outline=(169, 173, 179, 200), width=2)
            else:
                for sr in range(2):
                    for scol in range(2):
                        fx0, fy0 = x0 + scol * sf, y0 + sr * sf
                        fx1, fy1 = fx0 + sf, fy0 + sf
                        if (lc, lr) == (1, 1) and (scol, sr) == (1, 0):
                            # Exact Paintbrush sub-patch!
                            fill = (232, 0, 11, 165)
                        elif (lc, lr) == (1, 1) and (scol, sr) in [(0, 0), (1, 1)]:
                            fill = (252, 146, 114, 130)
                        elif (lc, lr) == (2, 1) and (scol, sr) == (0, 0):
                            fill = (252, 146, 114, 115)
                        else:
                            fill = (255, 235, 228, 120)
                        d4.rectangle([fx0, fy0, fx1, fy1], fill=fill, outline=(255, 255, 255, 165), width=2)
                d4.rectangle([x0, y0, x1, y1], outline=(111, 117, 124, 230), width=3)

    p4 = Image.alpha_composite(p4, ov4)
    d4_top = ImageDraw.Draw(p4, "RGBA")
    # Highlight winning fine sub-patch border + clean bullseye click marker at (306, 207)
    d4_top.rectangle([270, 180, 360, 270], outline=(255, 255, 255, 255), width=5)
    cx_hit, cy_hit = 308, 212
    r_out = 22
    d4_top.ellipse([cx_hit - r_out, cy_hit - r_out, cx_hit + r_out, cy_hit + r_out], outline=(255, 255, 255, 255), width=5)
    d4_top.ellipse([cx_hit - 7, cy_hit - 7, cx_hit + 7, cy_hit + 7], fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=3)

    return p1.convert("RGB"), p2.convert("RGB"), p3.convert("RGB"), p4.convert("RGB")


def draw_box(
    ax,
    x,
    y,
    w,
    h,
    label="",
    sublabel="",
    fc="#FFFFFF",
    ec="#1E293B",
    tc="#0F172A",
    sc="#475569",
    lw=1.6,
    ls="-",
    radius=1.3,
    fontsize=10.5,
    subfontsize=8.6,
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
    cx, cy = x + w / 2.0, y + h / 2.0
    if label and sublabel:
        ax.text(
            cx,
            cy + h * 0.17,
            label,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            color=tc,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            cy - h * 0.22,
            sublabel,
            ha="center",
            va="center",
            fontsize=subfontsize,
            color=sc,
            zorder=zorder + 1,
        )
    elif label:
        ax.text(
            cx,
            cy,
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
    color="#1E293B",
    lw=2.0,
    ls="-",
    arrow_end=True,
    arrow_start=False,
    head_len=1.35,
    head_w=0.92,
    zorder=5,
):
    pts = [tuple(p) for p in pts]
    head_len, head_w = head_len * 0.8, head_w * 0.8   # lighter heads to match the thinner strokes
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_draw, y_draw = list(xs), list(ys)

    if arrow_end and len(pts) >= 2:
        dx, dy = xs[-1] - xs[-2], ys[-1] - ys[-2]
        seg_len = np.hypot(dx, dy)
        if seg_len > 1e-6:
            ux, uy = dx / seg_len, dy / seg_len
            x_draw[-1] = xs[-1] - ux * (head_len * 0.72)
            y_draw[-1] = ys[-1] - uy * (head_len * 0.72)
            tip = np.array([xs[-1], ys[-1]])
            base = tip - np.array([ux, uy]) * head_len
            perp = np.array([-uy, ux]) * head_w
            ax.add_patch(Polygon([tip, base + perp, base - perp], closed=True, fc=color, ec=color, lw=0.5, zorder=zorder + 1))

    if arrow_start and len(pts) >= 2:
        dx, dy = xs[0] - xs[1], ys[0] - ys[1]
        seg_len = np.hypot(dx, dy)
        if seg_len > 1e-6:
            ux, uy = dx / seg_len, dy / seg_len
            x_draw[0] = xs[0] - ux * (head_len * 0.72)
            y_draw[0] = ys[0] - uy * (head_len * 0.72)
            tip = np.array([xs[0], ys[0]])
            base = tip - np.array([ux, uy]) * head_len
            perp = np.array([-uy, ux]) * head_w
            ax.add_patch(Polygon([tip, base + perp, base - perp], closed=True, fc=color, ec=color, lw=0.5, zorder=zorder + 1))

    ax.plot(x_draw, y_draw, color=color, lw=lw, linestyle=ls, solid_capstyle="projecting", solid_joinstyle="miter", zorder=zorder)


def draw_pill(ax, x, y, text, fc="#FFFFFF", ec="#CBD5E1", tc="#0F172A", fontsize=9.2, pad_x=1.6, h=3.8, zorder=7):
    w = len(text) * 0.172 * fontsize + pad_x * 2.4
    p = FancyBboxPatch(
        (x - w / 2.0, y - h / 2.0),
        w,
        h,
        boxstyle="round,pad=0,rounding_size=1.5",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.3,
        zorder=zorder,
    )
    ax.add_patch(p)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=tc, zorder=zorder + 1)


def place_image(ax, img_rgb, x, y, w, h, ec="#0F172A", lw=1.8, zorder=3):
    ax.imshow(img_rgb, extent=(x, x + w, y, y + h), aspect="auto", interpolation="bilinear", zorder=zorder)
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=ec, lw=lw, zorder=zorder + 1))


def token(ax, x, y, w, h, label, fc, ec, tc, fs=7.8, lw=1.2, z=6):
    draw_box(ax, x - w / 2, y, w, h, label=label, fc=fc, ec=ec, tc=tc, lw=lw, radius=0.6, fontsize=fs, zorder=z)


def build_figure(out_dir: Path, src_dir: Path):
    """v3 layout: zero wire crossings.

    Clockwise loop: Decoder scores -> (right, up) Loop-1 heatmap -> (left) Top-3 zoom -> (down) decoder patch tokens.
    Left column feeds the decoder from the left/top: q0 from h_L, patch hidden states over the top.
    """
    p1_img, p2_img, p3_img, p4_img = make_visual_panels(src_dir / "component.png")

    FIG_W, FIG_H = 11.05, 5.49
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.set_xlim(0, 170)
    ax.set_ylim(12.0, 96.5)
    ax.axis("off")

    TITLE, MOD, PILL = 8.4, 8.6, 6.8
    S, B = 6.6, 7.2   # small labels / box text
    LOOP = "#4a4f57"          # one neutral color for both loops
    DASH = (0, (4, 2.2))      # loop 2 = dashed, loop 1 = solid

    # =========================================================================
    # LEFT COLUMN: Input GUI -> Vision Encoder -> tokens -> VLM -> last-layer hidden states
    # =========================================================================
    gx0, gy0, gw, gh = 7.8, 73.0, 32.4, 18.2
    place_image(ax, p1_img, gx0, gy0, gw, gh, ec=C["ink"], lw=2.6)
    ax.text(gx0 + gw / 2, 94.4, "Input", ha="center", va="center", fontsize=TITLE + 0.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=C["ink"], ec=C["ink"]))

    # ---- Vision Encoder, drawn in detail directly under the Input GUI (single row) ----
    #   patchify -> ViT x L (trapezoid) -> 4x4 sub-patches -> 2x2 merge -> 2x2 patch tokens
    ex0, ey0, ex1, ey1 = 3.0, 56.0, 46.6, 70.6
    ax.add_patch(FancyBboxPatch((ex0, ey0), ex1 - ex0, ey1 - ey0, boxstyle="round,pad=0,rounding_size=1.4",
                                fc="#F8FBFF", ec=C["blue"], lw=1.6, ls=(0, (4, 2)), zorder=2))
    ax.text(25.4, ey1 - 2.3, "Vision Encoder", ha="left", va="center", fontsize=B + 0.6, fontweight="bold", color=C["blue"], zorder=6)
    row = 63.2
    lab_y = 57.9

    def mini_grid(x0, y0, size, n, fc, ec, lw=0.8, z=5):
        c = size / n
        for i in range(n):
            for j in range(n):
                ax.add_patch(Rectangle((x0 + i * c, y0 + j * c), c, c, fc=fc, ec=ec, lw=lw, zorder=z))

    # Patchify (thumbnail of the screenshot with a 4x4 patch grid).
    pz_x0, pz_s = 6.0, 5.5
    ax.imshow(p1_img.crop((0, 0, 1080, 1080)), extent=(pz_x0, pz_x0 + pz_s, row - pz_s / 2, row + pz_s / 2), aspect="auto", zorder=4)
    mini_grid(pz_x0, row - pz_s / 2, pz_s, 4, "none", "#FFFFFF", lw=0.8)
    ax.add_patch(Rectangle((pz_x0, row - pz_s / 2), pz_s, pz_s, fc="none", ec=C["border"], lw=1.1, zorder=6))
    ax.text(pz_x0 + pz_s / 2, lab_y, "patchify", ha="center", va="center", fontsize=S, color=C["sub"])
    gui_in_x = pz_x0 + pz_s / 2
    draw_ortho_arrow(ax, [(gui_in_x, gy0), (gui_in_x, row + pz_s / 2)], color=C["ink"], lw=1.8)

    # ViT blocks: encoder trapezoid (wide in, narrow out).
    vt_x0, vt_x1 = 13.2, 19.4
    ax.add_patch(Polygon([(vt_x0, row - 3.9), (vt_x0, row + 3.9), (vt_x1, row + 2.4), (vt_x1, row - 2.4)], closed=True,
                         fc=C["blue_bg"], ec=C["blue"], lw=1.5, joinstyle="round", zorder=5))
    ax.text((vt_x0 + vt_x1) / 2, row + 0.8, "ViT", ha="center", va="center", fontsize=B, fontweight="bold", color=C["blue"], zorder=6)
    ax.text((vt_x0 + vt_x1) / 2, row - 1.4, "×L", ha="center", va="center", fontsize=S - 0.8, color=C["sub"], zorder=6)
    draw_ortho_arrow(ax, [(pz_x0 + pz_s, row), (vt_x0, row)], color=C["blue"], lw=1.3, head_len=0.7, head_w=0.5)

    # 4x4 sub-patch features (fine source).
    sp_x0, sp_s = 21.0, 5.5
    # Same visual language as the Top-3 panel: each 2x2 group = one token cell (orange border),
    # split into its 4 sub-patches by dashed cyan lines.
    TOKEN_EC, SUB_EC = "#F59E0B", "#14B8A6"

    def token_cells(x0, y0, size, n):
        c = size / n
        for i in range(n):
            for j in range(n):
                cx0, cy0 = x0 + i * c, y0 + j * c
                ax.add_patch(Rectangle((cx0, cy0), c, c, fc="#FFFFFF", ec=TOKEN_EC, lw=1.3, zorder=5))
                ax.plot([cx0 + c / 2, cx0 + c / 2], [cy0, cy0 + c], color=SUB_EC, lw=0.9, ls=(0, (1.6, 1.0)), zorder=6)
                ax.plot([cx0, cx0 + c], [cy0 + c / 2, cy0 + c / 2], color=SUB_EC, lw=0.9, ls=(0, (1.6, 1.0)), zorder=6)

    token_cells(sp_x0, row - sp_s / 2, sp_s, 2)
    ax.text(sp_x0 + sp_s / 2, lab_y, "sub-patches", ha="center", va="center", fontsize=S, color=C["blue"])
    draw_ortho_arrow(ax, [(vt_x1, row), (sp_x0, row)], color=C["blue"], lw=1.3, head_len=0.7, head_w=0.5)

    # 2x2 merge -> patch tokens (coarse source).
    mg_x0, mg_x1 = 28.0, 35.4
    draw_box(ax, mg_x0, row - 2.9, mg_x1 - mg_x0, 5.8, label="2×2\nmerge", fc="#FFFFFF", ec=C["blue"], tc=C["blue"],
             lw=1.3, radius=0.7, fontsize=S - 0.6, zorder=5)
    draw_ortho_arrow(ax, [(sp_x0 + sp_s, row), (mg_x0, row)], color=C["blue"], lw=1.3, head_len=0.7, head_w=0.5)
    pt_x0, pt_s = 37.0, 4.6
    mini_grid(pt_x0, row - pt_s / 2, pt_s, 2, C["blue_bg"], C["blue"], lw=1.3)
    draw_ortho_arrow(ax, [(mg_x1, row), (pt_x0, row)], color=C["blue"], lw=1.3, head_len=0.7, head_w=0.5)
    pt_right, pt_bot, pt_cx = pt_x0 + pt_s, row - pt_s / 2, pt_x0 + pt_s / 2
    fine_src = (sp_x0 + sp_s / 2, row + sp_s / 2)

    # ---- VLM, read top -> down: input tokens on top (fed straight from the encoder), hidden states at the bottom ----
    tok_xs = [8.4, 14.6, 20.8, 27.4, 33.6, 42.2]
    tok_w, aq_w = 5.4, 7.6
    tok_y0, tok_h = 46.0, 4.6
    vlm_y0, vlm_h = 25.5, 17.0
    hs_y0, hs_h = 17.5, 5.0
    vlm_top = vlm_y0 + vlm_h

    # Encoder patch tokens drop straight down onto the Img tokens.
    feed_y = 54.6
    ax.plot([pt_cx, pt_cx, tok_xs[0]], [pt_bot, feed_y, feed_y], color=C["blue"], lw=1.7, zorder=5)
    for tx in tok_xs[:3]:
        draw_ortho_arrow(ax, [(tx, feed_y), (tx, tok_y0 + tok_h)], color=C["blue"], lw=1.4, head_len=0.8, head_w=0.55, zorder=5)
    ax.text(31.0, 52.4, '"Select paintbrush"', ha="center", va="center", fontsize=S, style="italic", color=C["sub"])

    for idx, tx in enumerate(tok_xs):
        if idx < 3:
            w_i, fc_i, ec_i, lbl, tc_i = tok_w, C["blue_bg"], C["blue"], "Img", C["blue"]
        elif idx < 5:
            w_i, fc_i, ec_i, lbl, tc_i = tok_w, "#F1F5F9", C["muted"], "Txt", C["sub"]
        else:
            w_i, fc_i, ec_i, lbl, tc_i = aq_w, C["violet_bg"], C["violet"], "<act>", C["violet"]
        token(ax, tx, tok_y0, w_i, tok_h, lbl, fc_i, ec_i, tc_i, fs=S + 0.2, lw=1.5 if idx == 5 else 1.2)
        draw_ortho_arrow(ax, [(tx, tok_y0), (tx, vlm_top)], color=ec_i, lw=1.3, head_len=0.9, head_w=0.6)

    draw_box(ax, 4.6, vlm_y0, 42.0, vlm_h, fc=C["vlm_bg"], ec=C["vlm"], lw=1.7, radius=1.4, zorder=3)
    ax.text(12.0, vlm_y0 + 2.9, "LLM", ha="center", va="center", fontsize=MOD, fontweight="bold", color=C["ink"], zorder=6)
    draw_pill(ax, 33.0, vlm_y0 + 2.9, "×1 run once", fc="#FFFFFF", ec=C["vlm"], tc=C["ink"], fontsize=S, pad_x=0.5, h=3.4)
    for idx, tx in enumerate(tok_xs):
        ax.plot([tx, tx], [vlm_y0 + 0.6, vlm_top - 0.6], color=C["violet"] if idx == 5 else "#CBD5E1",
                lw=2.0 if idx == 5 else 1.0, ls="-" if idx == 5 else ":", zorder=4)
    for src_x, rad in [(8.4, 0.22), (14.6, 0.20), (20.8, 0.18), (27.4, 0.16), (33.6, 0.14)]:
        ax.add_patch(FancyArrowPatch((src_x, vlm_top - 2.2), (41.4, vlm_top - 9.0), connectionstyle=f"arc3,rad={rad}",
                                     arrowstyle="-|>,head_length=3.6,head_width=2.3", color=C["vlm"], lw=1.1, alpha=0.9, zorder=5))

    # Last-layer hidden states (bottom). Only <act> is used downstream.
    tx = tok_xs[5]
    ax.plot([tx, tx], [vlm_y0, hs_y0 + hs_h], color=C["violet"], lw=1.5, zorder=4)
    token(ax, tx, hs_y0, aq_w, hs_h, "<act>", C["violet_bg"], C["violet"], C["violet"], fs=B, lw=2.2)
    ax.text(tx - aq_w / 2 - 0.8, hs_y0 + hs_h / 2, "last-layer\nhidden state", ha="right", va="center", fontsize=S,
            color=C["ink"], linespacing=1.0)

    # One frame around the whole VLM (vision encoder + LLM), labelled with the Qwen3-VL wordmark.
    ax.add_patch(FancyBboxPatch((2.2, 15.6), 46.4, 70.8 - 15.6, boxstyle="round,pad=0,rounding_size=1.6",
                                fc="#FAFAFB", ec=C["vlm"], lw=1.5, zorder=1))
    logo = Image.open(src_dir / "qwen3vl_logo.png").convert("RGBA")
    arr = np.asarray(logo)
    ink = np.where((arr[..., 3] > 20) & (arr[..., :3].min(-1) < 235))
    logo = logo.crop((ink[1].min(), ink[0].min(), ink[1].max() + 1, ink[0].max() + 1))
    lw_ = 17.0
    lh_ = 17.0 * logo.size[1] / logo.size[0] * (170.0 / FIG_W) / ((96.5 - 12.0) / FIG_H)
    ax.imshow(logo, extent=(4.2, 4.2 + lw_, 17.0, 17.0 + lh_), aspect="auto", zorder=6, interpolation="lanczos")

    # =========================================================================
    # DECODER (token level). Inputs on top, flow goes down to scores.
    # =========================================================================
    dx0, dy0, dw, dh = 53.5, 19.0, 49.5, 37.0
    draw_box(ax, dx0, dy0, dw, dh, fc="#FFFAFA", ec=C["indigo"], lw=1.8, radius=2.0, zorder=2)
    draw_box(ax, dx0 + 1.4, dy0 + dh - 2.4, 26.2, 4.6, label="FocusLoop Decoder", fc=C["indigo_bg"], ec=C["indigo"],
             tc=C["indigo"], lw=1.0, radius=1.1, fontsize=B + 0.6, zorder=6)

    qx = 60.0
    pxs = [70.4, 79.0, 87.0, 95.2]
    p_lbl_in = ["patch", "patch", "⋯", "patch"]
    p_lbl_out = ["patch", "patch", "patch", "⋯", "patch"]
    tw, th = 7.6, 4.6
    in_y = 46.2
    blk_y0, blk_y1 = 29.6, 44.0
    sc_y0, sc_h = 21.4, 5.0

    # Input tokens.
    token(ax, qx, in_y, tw, th, "query", C["violet_bg"], C["violet"], C["violet"], fs=S + 0.2, lw=1.5)
    for px, lb in zip(pxs, p_lbl_in):
        w_ = tw if lb != "⋯" else 5.0
        # Stacked card: the same slot holds a coarse token (Loop 1, blue) or a 2x2 sub-patch (Loop 2, orange).
        draw_box(ax, px - w_ / 2 + 0.55, in_y + 0.6, w_, th, fc="#FFF4E0", ec=TOKEN_EC, lw=1.3, radius=0.6, zorder=5)
        token(ax, px, in_y, w_, th, lb, C["blue_bg"], C["blue"], C["blue"], fs=S + 0.2, lw=1.3, z=6)
    # Bracket over the patch tokens: both patch sources land here.
    br_y = in_y + th + 2.2
    ax.plot([pxs[0], pxs[-1]], [br_y, br_y], color=C["sub"], lw=1.6, zorder=5)
    for px in pxs:
        ax.plot([px, px], [br_y, in_y + th + 0.6], color=C["sub"], lw=1.0, zorder=4)

    # Joint self-attention block with explicit attention arcs.
    draw_box(ax, 55.6, blk_y0, 101.0 - 55.6, blk_y1 - blk_y0, fc=C["indigo_bg"], ec=C["indigo"], lw=1.6, radius=1.2, zorder=3)
    ax.text(78.3, blk_y1 - 2.6, "Joint Self-Attention + MLP", ha="center", va="center", fontsize=B + 0.6, fontweight="bold", color=C["indigo"], zorder=6)
    ax.text(78.3, blk_y1 - 5.3, "query ↔ patches  ·  patch ↔ patch", ha="center", va="center", fontsize=S, color=C["sub"], zorder=6)
    for x in [qx] + pxs:
        draw_ortho_arrow(ax, [(x, in_y), (x, blk_y1)], color=C["violet"] if x == qx else C["sub"], lw=1.2, head_len=0.8, head_w=0.55, zorder=6)
        ax.plot([x, x], [blk_y0 + 0.5, blk_y1 - 7.2], color="#CBD5E1", lw=0.9, ls=":", zorder=4)
    arc_y = 33.8
    for px in pxs:
        rad = -min(0.28, 6.4 / (px - qx))   # cap arc height so long arcs stay under the subtitle
        ax.add_patch(FancyArrowPatch((qx, arc_y), (px, arc_y), connectionstyle=f"arc3,rad={rad:.3f}",
                                     arrowstyle="<|-|>,head_length=2.6,head_width=1.6", color=C["violet"], lw=1.05, alpha=0.85, zorder=5))
    for a, b in zip(pxs[:-1], pxs[1:]):
        ax.add_patch(FancyArrowPatch((a, arc_y - 0.6), (b, arc_y - 0.6), connectionstyle="arc3,rad=0.45",
                                     arrowstyle="<|-|>,head_length=2.0,head_width=1.2", color=C["violet"], lw=0.9, alpha=0.85, zorder=5))

    # Scoring head, collapsed to one box: the per-patch dot products are an implementation detail.
    sc_x0, sc_x1 = 67.5, 99.5
    draw_ortho_arrow(ax, [((sc_x0 + sc_x1) / 2, blk_y0), ((sc_x0 + sc_x1) / 2, sc_y0 + sc_h)], color=C["indigo"], lw=1.5, head_len=0.8, head_w=0.6, zorder=6)
    draw_box(ax, sc_x0, sc_y0, sc_x1 - sc_x0, sc_h, label="softmax( query · patch )", fc="#FFFFFF", ec=C["indigo"], tc=C["indigo"],
             lw=1.4, radius=0.9, fontsize=S + 0.2, zorder=6)
    sc_right = sc_x1
    draw_pill(ax, dx0 + 7.2, sc_y0 + sc_h / 2, "×2 loops", fc="#FFFFFF", ec=C["indigo"], tc=C["indigo"], fontsize=S, pad_x=0.5, h=3.4)


    # q0: h_L -> q (left side, upper entry). Never crosses anything.
    hx = tok_xs[5] + aq_w / 2
    q0_y = in_y + th / 2
    draw_ortho_arrow(ax, [(hx, hs_y0 + hs_h / 2), (51.0, hs_y0 + hs_h / 2), (51.0, q0_y), (qx - tw / 2, q0_y)], color=C["violet"], lw=2.0, zorder=5)

    # ① Coarse patch tokens feed BOTH the VLM (left, as Img tokens) and the decoder's patch slots (right).
    bus_in_x = 85.0
    draw_ortho_arrow(ax, [(pt_right, row), (bus_in_x, row), (bus_in_x, br_y)], color=C["blue"], lw=2.0, zorder=5)
    draw_pill(ax, 60.5, row, "coarse tokens", fc=C["blue_bg"], ec=C["blue"], tc=C["blue"], fontsize=PILL, pad_x=0.6, h=3.6)

    # =========================================================================
    # TOP-RIGHT: Top-3 zoom (above decoder) <- Loop-1 heatmap (right). Clockwise loop.
    # =========================================================================
    kx0, ky0, ks = 71.8, 73.8, 18.6
    place_image(ax, p3_img, kx0, ky0, ks, ks, ec=LOOP, lw=2.0)
    # Callout: one Top-3 cell (#1, cropped from the panel itself) = one token = 2x2 sub-patches,
    # drawn in the same orange/cyan style as the encoder's sub-patch grid.
    co_s = 8.0
    sub_lbl_x = 66.0               # callout and the ② wire label share this x
    co_x0, co_y0 = sub_lbl_x - co_s / 2, 72.0 - co_s / 2   # centred ON the ② wire (y = fine_top): the patch is the wire's label
    ax.imshow(p3_img.crop((180, 180, 360, 360)), extent=(co_x0, co_x0 + co_s, co_y0, co_y0 + co_s), aspect="auto", zorder=7)
    ax.add_patch(Rectangle((co_x0, co_y0), co_s, co_s, fc="none", ec="#F59E0B", lw=2.0, zorder=8))
    cell1_x0, cell1_y0, cell_w = kx0 + ks / 3, ky0 + ks / 3, ks / 3
    # Zoom leaders from the patch's top edge, so they stay above the ② wire.
    ax.plot([co_x0, cell1_x0], [co_y0 + co_s, cell1_y0 + cell_w], color=C["muted"], lw=1.0, ls=":", zorder=4.6)
    ax.plot([co_x0 + co_s, cell1_x0], [co_y0 + co_s, cell1_y0], color=C["muted"], lw=1.0, ls=":", zorder=4.6)
    ax.text(kx0 + ks / 2, 95.1, "Loop 2: selected region", ha="center", va="center", fontsize=TITLE, fontweight="bold", color=C["ink"])

    hx0, hy0, hw, hh = 106.0, 58.65, 60.0, 33.75
    place_image(ax, p2_img, hx0, hy0, hw, hh, ec=LOOP, lw=2.0)
    ax.text(hx0 + hw / 2, 95.1, "Loop 1: coarse heatmap", ha="center", va="center", fontsize=TITLE, fontweight="bold", color=C["ink"])
    # Zoom guides: white 3x3 window (orig px x 0..360, y 240..600) sits on the heatmap's left edge.
    z_top = hy0 + hh - 240 / 1080 * hh
    z_bot = hy0 + hh - 600 / 1080 * hh
    ax.plot([hx0, kx0 + ks], [z_top, ky0 + ks], color=C["muted"], lw=1.1, ls=":", zorder=4.5)
    ax.plot([hx0, kx0 + ks], [z_bot, ky0], color=C["muted"], lw=1.1, ls=":", zorder=4.5)

    # ② fine sub-patches: features come from the Vision Encoder (each coarse token = 2x2 sub-patches);
    #    the Top-3 panel only supplies WHICH cells to gather. Gather node sits right above the patch bracket.
    fine_x = kx0 + ks / 2
    g_w, g_h = 21.0, 3.6
    fine_y = 64.6
    g_x0, g_y0 = fine_x - g_w / 2, fine_y - g_h / 2
    # ② fine path: encoder sub-patch features -> straight down into the patch slots (orange = sub-patch).
    fine_top = 72.0
    FINE = "#F59E0B"
    draw_ortho_arrow(ax, [fine_src, (fine_src[0], fine_top), (91.6, fine_top), (91.6, br_y)], color=FINE, lw=2.0, ls=DASH, zorder=5)

    # ① Loop-1 scores: right side of score row -> up into heatmap.
    l1_x = 114.0
    l1_y = sc_y0 + sc_h - 1.1
    draw_ortho_arrow(ax, [(sc_right, l1_y), (l1_x, l1_y), (l1_x, hy0)], color=C["blue"], lw=2.1, zorder=5)

    # ② Final scores: right side of score row (below the ① wire) -> Output. No crossing.
    ox0, oy0, os_ = 127.5, 13.0, 38.5
    place_image(ax, p4_img, ox0, oy0, os_, os_, ec=C["ink"], lw=2.6)
    ax.text(ox0 + os_ / 2, oy0 + os_ + 3.4, "Output: click", ha="center", va="center", fontsize=TITLE + 0.6, fontweight="bold", color="#FFFFFF",
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", fc=C["ink"], ec=C["ink"]))
    fo_y = sc_y0 + 1.1
    draw_ortho_arrow(ax, [(sc_right, fo_y), (ox0, fo_y)], color=TOKEN_EC, lw=2.1, ls=DASH, zorder=5)

    # Line-style key: one row under the decoder.
    ky = 15.0
    ax.plot([54.0, 59.0], [ky, ky], color=C["blue"], lw=2.1)
    ax.text(60.0, ky, "Loop 1 (coarse tokens)", ha="left", va="center", fontsize=S, color=C["ink"])
    ax.plot([85.0, 90.0], [ky, ky], color=TOKEN_EC, lw=2.1, ls=DASH)
    ax.text(91.0, ky, "Loop 2 (2×2 sub-patches)", ha="left", va="center", fontsize=S, color=C["ink"])

    # Teaser-like weight: thin all strokes uniformly so the saturated red/blue read lighter.
    for a in ax.patches:
        a.set_linewidth(a.get_linewidth() * 0.6)
    for l in ax.lines:
        l.set_linewidth(l.get_linewidth() * 0.6)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"main_figure_v4.{ext}"
        fig.savefig(p, dpi=450, bbox_inches="tight", pad_inches=0.12)
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    import sys
    here = Path(__file__).resolve().parent
    default_out = Path(__file__).resolve().parents[2] / "outputs"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default_out
    build_figure(out, here)
