#!/usr/bin/env python3
"""Publication-ready ACL single-column figure for Controlled 1M Data-Scaling SFT
under Constant Learning Rate (constant_with_warmup, lr=3e-6) with a logarithmic X-axis:
FocusLoop-8B (pure pointer localization) vs. Standard Coordinate SFT on Qwen3-VL-8B.

Reads exact metrics from:
  - analysis_results/scaling_sft/scaling_1m_constant_summary.json

Outputs:
  - figures/analysis_scaling_sft_constant.{pdf,png}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import numpy as np

SEC4 = Path(__file__).resolve().parents[1]
SUMMARY_JSON = SEC4 / "raw_data" / "fig5_scaling_1m_sft" / "scaling_1m_constant_summary.json"
OUT_PDF = SEC4 / "outputs" / "fig5_scaling_sft_constant.pdf"
OUT_PNG = SEC4 / "outputs" / "fig5_scaling_sft_constant.png"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# House palette aligned with analysis_scaling_sft.py, ablation_loop2.py, and ablation_query_source.py
C = {
    "ink": "#1f1f1f",
    "sub": "#4a5058",
    "muted": "#7b8492",
    "grid": "#e2e5ea",
    "frame": "#2b2b2b",
    "leg_edge": "#cfd5de",
    "fl": "#d94b50",       # FocusLoop-8B (Ours) coral
    "fl_fill": "#f07d7f",  # Soft coral fill
    "coord": "#257de0",    # Coordinate SFT steel blue
    "coord_fill": "#7db0d3",
}


def draw_axis_break(ax: plt.Axes, x_data: float, xlim: tuple[float, float]) -> None:
    """Draw clean '//' log-axis break marks at x_data on the bottom spine."""
    x_axes = (x_data - xlim[0]) / (xlim[1] - xlim[0])
    gap = 0.014
    dx = 0.010
    dy = 0.026
    y0 = 0.0
    ax.plot(
        [x_axes - gap, x_axes + gap],
        [y0, y0],
        transform=ax.transAxes,
        color="white",
        linewidth=2.2,
        clip_on=False,
        zorder=8,
    )
    for s in (-gap, gap):
        ax.plot(
            [x_axes + s - dx, x_axes + s + dx],
            [y0 - dy, y0 + dy],
            transform=ax.transAxes,
            color=C["frame"],
            linewidth=0.8,
            clip_on=False,
            zorder=9,
        )


def fmt_signed(val: float) -> str:
    return f"+{val:.1f}" if val >= 0 else f"\u2212{abs(val):.1f}"


def main() -> None:
    data = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    u_zero = -0.88
    u_break = -0.44
    raw_pos = np.array([100_000, 200_000, 400_000, 800_000, 1_000_000], dtype=float)
    u_pos = np.log2(raw_pos / 100_000.0)
    us = np.concatenate([[u_zero], u_pos])

    fl_acc = np.array([m["top1_sum_cw0"]["overall"] * 100.0 for m in data["FocusLoop_8B_Constant_NoLM"]["milestones"]])
    co_acc = np.array([m["official_resize"]["overall"] * 100.0 for m in data["CoordSFT_8B_Constant"]["milestones"]])

    fig, ax = plt.subplots(figsize=(3.32, 2.34), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    u_dense = np.linspace(u_pos[0], u_pos[-1], 400)
    fl_dense = np.interp(u_dense, u_pos, fl_acc[1:])
    co_dense = np.interp(u_dense, u_pos, co_acc[1:])
    ax.fill_between(
        u_dense,
        co_dense,
        fl_dense,
        where=(fl_dense >= co_dense),
        interpolate=True,
        color=C["fl_fill"],
        alpha=0.12,
        zorder=1,
    )

    ax.grid(True, which="major", linestyle="--", linewidth=0.55, color=C["grid"], zorder=0)
    ax.set_axisbelow(True)

    ax.plot(
        us[:2], co_acc[:2], color=C["coord"], linewidth=1.45,
        linestyle=(0, (2.6, 1.8)), alpha=0.85, zorder=3,
    )
    ax.plot(u_pos, co_acc[1:], color=C["coord"], linewidth=1.9, linestyle="-", zorder=3)
    ax.scatter(
        us, co_acc, s=34, marker="o", facecolor=C["coord"],
        edgecolor="white", linewidth=0.9, zorder=4,
    )

    ax.plot(
        us[:2], fl_acc[:2], color=C["fl"], linewidth=1.6,
        linestyle=(0, (2.6, 1.8)), alpha=0.88, zorder=5,
    )
    ax.plot(u_pos, fl_acc[1:], color=C["fl"], linewidth=2.15, linestyle="-", zorder=5)
    ax.scatter(
        us, fl_acc, s=78, marker="*", facecolor=C["fl"],
        edgecolor="white", linewidth=0.75, zorder=6,
    )

    lbl_halo = dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.88)

    # Selective direct labels (init 0, 800k divergence, 1M endpoint)
    ax.annotate(
        f"{co_acc[0]:.1f}",
        xy=(us[0], co_acc[0]),
        xytext=(0, 5.8),
        textcoords="offset points",
        fontsize=7.3,
        color=C["sub"],
        ha="center",
        va="bottom",
        bbox=lbl_halo,
        zorder=7,
    )
    ax.annotate(
        f"{fl_acc[0]:.1f}",
        xy=(us[0], fl_acc[0]),
        xytext=(0, -8.4),
        textcoords="offset points",
        fontsize=7.3,
        color=C["ink"],
        ha="center",
        va="top",
        bbox=lbl_halo,
        zorder=7,
    )

    # 800k dip vs climb (index 4)
    ax.annotate(
        f"{co_acc[4]:.1f}",
        xy=(us[4], co_acc[4]),
        xytext=(-4, -8.5),
        textcoords="offset points",
        fontsize=7.3,
        color=C["sub"],
        ha="center",
        va="top",
        bbox=lbl_halo,
        zorder=7,
    )

    # 1M endpoints with net delta vs. init
    fl_gain = fl_acc[-1] - fl_acc[0]
    co_gain = co_acc[-1] - co_acc[0]
    ax.annotate(
        f"{fl_acc[-1]:.1f} ({fmt_signed(fl_gain)})",
        xy=(us[-1], fl_acc[-1]),
        xytext=(3, 6.2),
        textcoords="offset points",
        fontsize=7.5,
        fontweight="bold",
        color=C["ink"],
        ha="right",
        va="bottom",
        bbox=lbl_halo,
        zorder=7,
    )
    ax.annotate(
        f"{co_acc[-1]:.1f} ({fmt_signed(co_gain)})",
        xy=(us[-1], co_acc[-1]),
        xytext=(3, 5.6),
        textcoords="offset points",
        fontsize=7.3,
        color=C["sub"],
        ha="right",
        va="bottom",
        bbox=lbl_halo,
        zorder=7,
    )

    xlim = (-1.18, 3.60)
    ax.set_xlim(*xlim)
    ax.set_ylim(45.5, 65.2)

    ax.set_xticks(us)
    ax.set_xticklabels(["0", "100k", "200k", "400k", "800k", "1M"], fontsize=7.8, color=C["ink"])
    minor_u = np.log2(np.array([3.0, 5.0, 6.0, 7.0, 9.0]))
    ax.set_xticks(minor_u, minor=True)
    ax.tick_params(axis="x", which="major", length=3.0, width=0.75, color=C["frame"], pad=2.5)
    ax.tick_params(axis="x", which="minor", length=1.8, width=0.55, color=C["muted"])

    fig.canvas.draw()
    xtick_labels = ax.get_xticklabels()
    xtick_labels[4].set_transform(
        xtick_labels[4].get_transform() + mtransforms.ScaledTranslation(-2.2 / 72.0, 0.0, fig.dpi_scale_trans)
    )
    xtick_labels[5].set_transform(
        xtick_labels[5].get_transform() + mtransforms.ScaledTranslation(2.4 / 72.0, 0.0, fig.dpi_scale_trans)
    )

    ax.set_yticks([48, 52, 56, 60, 64])
    ax.set_yticklabels(["48", "52", "56", "60", "64"], fontsize=8.0, color=C["ink"])
    ax.tick_params(axis="y", which="major", length=3.0, width=0.75, color=C["frame"], pad=2.5)

    ax.set_xlabel("SFT Grounding Actions (log scale)", fontsize=8.4, color=C["ink"], labelpad=3.5)
    ax.text(
        0.036,
        0.052,
        "Accuracy (%)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.1,
        color=C["ink"],
        bbox=lbl_halo,
        zorder=7,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(C["frame"])
        ax.spines[side].set_linewidth(0.8)

    draw_axis_break(ax, u_break, xlim)

    h_fl = mlines.Line2D(
        [], [], color=C["fl"], lw=2.1, marker="*", markersize=7.8,
        markerfacecolor=C["fl"], markeredgecolor="white", markeredgewidth=0.6,
        label="FocusLoop-8B (Ours)",
    )
    h_co = mlines.Line2D(
        [], [], color=C["coord"], lw=1.85, marker="o", markersize=5.2,
        markerfacecolor=C["coord"], markeredgecolor="white", markeredgewidth=0.7,
        label="Coordinate SFT",
    )
    leg = ax.legend(
        handles=[h_fl, h_co],
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor=C["leg_edge"],
        framealpha=0.95,
        fontsize=7.3,
        handlelength=1.8,
        handletextpad=0.5,
        borderpad=0.38,
        labelspacing=0.30,
    )
    leg.get_frame().set_linewidth(0.65)
    for txt in leg.get_texts():
        txt.set_color(C["ink"])

    fig.tight_layout(pad=0.35)
    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_PNG, dpi=350, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Saved {OUT_PDF} and {OUT_PNG}")


if __name__ == "__main__":
    main()
