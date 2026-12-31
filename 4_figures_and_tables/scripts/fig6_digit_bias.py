#!/usr/bin/env python3
"""Publication-ready ACL single-column bar chart for Analysis Part 2:
Non-Uniform Ones-Digit Preference under Strictly Uniform 1-px Target Translation.

Across 300 ScreenSpot-Pro screenshots shifted horizontally across 140 consecutive
1-px steps (x* in [181, 320], exact 14 full cycles of 0..9 = 42,000 images per model),
the ground-truth ones digit (x* mod 10) is strictly uniform at 10.0% per digit.

Compares representative 8B coordinate-token VLMs against FocusLoop-8B (Ours),
evaluated on the exact same [0, 1000) pixel grid (floor(x_hat) mod 10).

Outputs:
  - figures/analysis_digit_bias.{pdf,png}
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

SEC4 = Path(__file__).resolve().parents[1]
DATA_DIR_300 = SEC4 / "raw_data" / "fig6_digit_bias_300"


def tint(hex_color: str, weight: float = 0.58) -> str:
    r, g, b = mcolors.to_rgb(hex_color)
    return mcolors.to_hex((1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b))


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "axes.linewidth": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

BLUE_BASE = "#1f77b4"

# House soft-tinted diverging palette around the 10.0% uniform reference
C = {
    "ink": "#1f1f1f",
    "ours_ink": "#163e6c",
    "sub": "#4a5058",
    "grid": "#e5e8ec",
    "spine": "#8d96a2",
    "ours_bg": "#f4f8fc",
    "ours_spine": "#5b84b1",
    "ref": "#3a4048",
    "over_fill": "#f07d7f",                 # soft coral (matches ablation_loop2.py)
    "over_edge": "#d94b50",
    "under_fill": tint(BLUE_BASE, 0.58),    # #7db0d3 soft steel blue (matches ablation_loop2.py)
    "under_edge": tint(BLUE_BASE, 0.84),    # #438cc0
    "neutral_fill": "#dde2e8",
    "neutral_edge": "#9aa3af",
    "err": "#2d333b",
}


def verify_palette_cvd():
    """Verify OKLab normal-vision and Vienot 1999 CVD separation."""
    def hex_to_lin(h: str) -> np.ndarray:
        rgb = np.array([int(h[i : i + 2], 16) / 255.0 for i in (1, 3, 5)])
        return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)

    def lin_to_oklab(lin: np.ndarray) -> np.ndarray:
        M1 = np.array([
            [0.4122214708, 0.5363325363, 0.0514459929],
            [0.2119034982, 0.6806995451, 0.1073969566],
            [0.0883024619, 0.2817188376, 0.6299787005],
        ])
        M2 = np.array([
            [0.2104542553, 0.7936177850, -0.0040720468],
            [1.9779984951, -2.4285922050, 0.4505937099],
            [0.0259040371, 0.7827717662, -0.8086757660],
        ])
        lms = np.cbrt(np.clip(M1 @ lin, 0.0, None))
        return (M2 @ lms) * 100.0

    P_MAT = np.array([
        [0.152286, 1.052583, -0.204868],
        [0.114503, 0.786281, 0.099216],
        [-0.003882, -0.048116, 1.051998],
    ])
    D_MAT = np.array([
        [0.367322, 0.860646, -0.227968],
        [0.280085, 0.672501, 0.047413],
        [-0.011820, 0.042940, 0.968881],
    ])
    a, b = hex_to_lin(C["over_fill"]), hex_to_lin(C["under_fill"])
    de_norm = float(np.linalg.norm(lin_to_oklab(a) - lin_to_oklab(b)))
    de_prot = float(np.linalg.norm(lin_to_oklab(P_MAT @ a) - lin_to_oklab(P_MAT @ b)))
    de_deut = float(np.linalg.norm(lin_to_oklab(D_MAT @ a) - lin_to_oklab(D_MAT @ b)))
    print(f"[Palette OKLabx100 dE] normal={de_norm:.1f} (>=15), protan={de_prot:.1f} (>=8), deutan={de_deut:.1f} (>=8)")
    assert de_norm >= 15.0 and de_prot >= 8.0 and de_deut >= 8.0


MODELS = [
    ("holo2_8b", "Holo2-8B",             "coord", [0, 2, 7, 9]),
    ("qw8b",     "Qwen3-VL-8B (base)",   "coord", [1, 2, 5, 7]),
    ("indeed8b", "Indeed-UI-8B",         "coord", [2, 3, 7, 8]),
    ("fl8b_3m7", "FocusLoop-8B (Ours)",  "fl",    [3, 8]),
]


def load_300_digits(tag: str, kind: str) -> np.ndarray:
    files = sorted(glob.glob(str(DATA_DIR_300 / f"{tag}_*.npz")))
    assert files, f"No 300-scene shards found for {tag} in {DATA_DIR_300}"
    parts = [np.load(f) for f in files]
    idx = np.concatenate([p["sample_indices"] for p in parts])
    order = np.argsort(idx)
    idx_sorted = idx[order]
    assert len(idx_sorted) == 300 and len(set(idx_sorted.tolist())) == 300, f"{tag}: expected 300 unique scenes"
    xs = parts[0]["xs"]
    u_mask = (xs >= 181) & (xs <= 320)
    if kind == "coord":
        px = np.concatenate([p["pred_x"] for p in parts], axis=0)[order][:, u_mask]
        return px % 10
    px = np.concatenate([p["pred_x_1000"] for p in parts], axis=0)[order][:, u_mask]
    return np.floor(np.clip(px, 0.0, 999.999)).astype(int) % 10


def compute_digit_histograms() -> dict:
    out = {}
    for tag, _, kind, _ in MODELS:
        digs = load_300_digits(tag, kind)
        S, X = digs.shape
        assert (S, X) == (300, 140)

        per_s = np.array([np.bincount(digs[s], minlength=10) / X for s in range(S)])
        mean_pct = per_s.mean(axis=0) * 100.0
        sem_pct = per_s.std(axis=0, ddof=1) / np.sqrt(S) * 100.0
        p = np.clip(mean_pct / 100.0, 1e-12, 1.0)
        tvd = 0.5 * np.abs(mean_pct / 100.0 - 0.1).sum() * 100.0
        avg_delta = float(np.abs(mean_pct - 10.0).mean())
        kl = float(np.sum(p * np.log(p / 0.1)))
        even_pct = float(mean_pct[0::2].sum())
        mult5_pct = float(mean_pct[0] + mean_pct[5])
        max_min = float(mean_pct.max() / max(mean_pct.min(), 1e-6))
        out[tag] = dict(
            mean=mean_pct,
            sem=sem_pct,
            tvd=float(tvd),
            avg_delta=avg_delta,
            kl=kl,
            even=even_pct,
            mult5=mult5_pct,
            max_min=max_min,
        )
    return out


def draw_broken_bar(ax, x_center: float, y_display_top: float, width: float, facecolor: str, edgecolor: str, lw: float = 0.75):
    """Draw a sliced outlier bar with a clean diagonal gap (matching ablation_loop2.py)."""
    x0, x1 = x_center - width / 2.0, x_center + width / 2.0
    y_bot_cut, y_top_cut, tilt = 21.6, 23.8, 0.75

    yl_b, yr_b = y_bot_cut - tilt, y_bot_cut + tilt
    p_bot = mpatches.Polygon([[x0, 0.0], [x0, yl_b], [x1, yr_b], [x1, 0.0]], closed=True, facecolor=facecolor, edgecolor="none", zorder=2.5)
    ax.add_patch(p_bot)
    ax.plot([x0, x0], [0.0, yl_b], color=edgecolor, linewidth=lw, zorder=2.7)
    ax.plot([x1, x1], [0.0, yr_b], color=edgecolor, linewidth=lw, zorder=2.7)
    ax.plot([x0 - 0.04, x1 + 0.04], [yl_b, yr_b], color=edgecolor, linewidth=0.7, linestyle=(0, (2.2, 1.4)), zorder=2.8)

    yl_t, yr_t = y_top_cut - tilt, y_top_cut + tilt
    p_top = mpatches.Polygon([[x0, yl_t], [x0, y_display_top], [x1, y_display_top], [x1, yr_t]], closed=True, facecolor=facecolor, edgecolor="none", zorder=2.5)
    ax.add_patch(p_top)
    ax.plot([x0, x0, x1, x1], [yl_t, y_display_top, y_display_top, yr_t], color=edgecolor, linewidth=lw, zorder=2.7)
    ax.plot([x0 - 0.04, x1 + 0.04], [yl_t, yr_t], color=edgecolor, linewidth=0.7, linestyle=(0, (2.2, 1.4)), zorder=2.8)


def render_figure(stats: dict):
    fig = plt.figure(figsize=(3.30, 3.34))
    left_m, right_m = 0.094, 0.981
    gs = gridspec.GridSpec(
        len(MODELS), 1, figure=fig,
        left=left_m, right=right_m, top=0.935, bottom=0.064,
        hspace=0.50,
    )

    digits = np.arange(10)
    axes = []
    Y_MAX = 35.8  # Extra headroom so 37.1% (broken bar) and 27.3% never crowd panel titles
    BROKEN_TOP = 27.2

    for row_i, (tag, title, kind, callouts) in enumerate(MODELS):
        ax = fig.add_subplot(gs[row_i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        st = stats[tag]
        mean = st["mean"]
        sem = st["sem"]
        is_ours = (kind == "fl")

        if is_ours:
            ax.set_facecolor(C["ours_bg"])

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        spine_col = C["ours_spine"] if is_ours else C["spine"]
        for s in ("left", "bottom"):
            ax.spines[s].set_color(spine_col)
            ax.spines[s].set_linewidth(0.85 if is_ours else 0.75)
        ax.yaxis.grid(True, linestyle=(0, (2.5, 2.0)), linewidth=0.55, color=C["grid"], zorder=0)
        ax.set_axisbelow(True)

        for d_idx in range(10):
            v = mean[d_idx]
            if v > 10.8:
                fc, ec = C["over_fill"], C["over_edge"]
            elif v < 9.2:
                fc, ec = C["under_fill"], C["under_edge"]
            else:
                fc, ec = C["neutral_fill"], C["neutral_edge"]

            if tag == "holo2_8b" and d_idx == 0:
                draw_broken_bar(ax, d_idx, BROKEN_TOP, width=0.64, facecolor=fc, edgecolor=ec, lw=0.75)
                ax.errorbar(
                    [d_idx], [BROKEN_TOP], yerr=[sem[d_idx]],
                    fmt="none", ecolor=C["err"], elinewidth=0.72, capsize=1.8, capthick=0.72, zorder=3.5,
                )
            else:
                ax.bar(
                    d_idx, v, width=0.64,
                    facecolor=fc, edgecolor=ec, linewidth=0.75, zorder=2.5,
                )
                ax.errorbar(
                    [d_idx], [v], yerr=[sem[d_idx]],
                    fmt="none", ecolor=C["err"], elinewidth=0.72, capsize=1.8, capthick=0.72, zorder=3.5,
                )

        # Uniform 10.0% ground-truth reference line
        ax.axhline(10.0, color=C["ref"], linestyle=(0, (4.8, 2.8)), linewidth=0.95, zorder=3.0)

        ax.set_ylim(0, Y_MAX)
        ax.set_yticks([0, 10, 20, 30])
        ax.set_yticklabels(["0%", "10%", "20%", "30%"], fontsize=6.8, color=C["sub"])
        ax.tick_params(axis="y", length=2.5, pad=2.0, color=spine_col)

        if row_i < len(MODELS) - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis="x", length=0)
        else:
            ax.set_xticks(digits)
            ax.set_xticklabels([f"'{d}'" for d in digits], fontsize=7.6, color=C["ink"])
            ax.tick_params(axis="x", length=2.8, pad=2.5, color=spine_col)

        # Panel header: model name on left, Avg. |Delta| summary metric on right
        ax.text(
            0.01, 1.07, title,
            transform=ax.transAxes, ha="left", va="bottom",
            fontsize=7.9, fontweight="bold",
            color=C["ours_ink"] if is_ours else C["ink"],
        )
        badge_txt = f"Avg. $|\\Delta|$ = {st['avg_delta']:.1f}%"
        ax.text(
            0.99, 1.07, badge_txt,
            transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.1,
            fontweight="bold" if is_ours else "normal",
            color=C["ours_ink"] if is_ours else C["sub"],
        )

        # Selective direct value labels on key extrema
        bg_box = C["ours_bg"] if is_ours else "white"
        for d_idx in callouts:
            val = mean[d_idx]
            err_v = sem[d_idx]
            base_y = BROKEN_TOP if (tag == "holo2_8b" and d_idx == 0) else val
            y_pos = base_y + err_v + 0.95
            ax.text(
                d_idx, y_pos, f"{val:.1f}%",
                ha="center", va="bottom",
                fontsize=6.35, color=C["ink"],
                bbox=dict(boxstyle="square,pad=0.04", facecolor=bg_box, edgecolor="none", alpha=0.88),
                zorder=4.2,
            )

    axes[0].set_xlim(-0.62, 9.62)

    out_pdf = SEC4 / "outputs" / "fig6_digit_bias.pdf"
    out_png = SEC4 / "outputs" / "fig6_digit_bias.png"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=300)
    plt.close(fig)
    print(f"Saved {out_pdf} and {out_png}")


def update_summary_json(stats: dict):
    summary_path = SEC4 / "outputs" / "fig6_digit_bias_computed_summary.json"
    if summary_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        data = {}
    for m_tag, m_st in stats.items():
        entry = data.get(m_tag, {})
        entry.update({
            "mean_pct": [round(float(x), 4) for x in m_st["mean"]],
            "sem_pct": [round(float(x), 4) for x in m_st["sem"]],
            "avg_abs_delta": round(m_st["avg_delta"], 4),
            "tvd": round(m_st["tvd"], 4),
            "kl": round(m_st["kl"], 5),
            "max_min": round(m_st["max_min"], 3),
            "even_pct": round(m_st["even"], 3),
            "mult5_pct": round(m_st["mult5"], 3),
        })
        if m_tag == "fl8b_3m7":
            entry["quantization"] = "floor(pred_x_1000) mod 10"
        data[m_tag] = entry
    summary_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated {summary_path}")


if __name__ == "__main__":
    verify_palette_cvd()
    stats = compute_digit_histograms()
    update_summary_json(stats)
    render_figure(stats)
