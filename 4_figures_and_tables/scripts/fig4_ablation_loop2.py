"""
Publication-ready ACL single-column bar chart for Section 4.3 (Figure 4):
Effect of Coarse-to-Fine Looping on ScreenSpot-Pro (FocusLoop-8B, strictly aligned at lambda = 0).

All accuracy and latency values are computed directly from the raw per-sample evaluation
shards (N = 1,581) and isolated single-GPU end-to-end timing records (N = 100, including
full connected-region point extraction) under identical settings (official_resize 5.76 MP,
lambda = 0.0 i.e. pure Loop-2 scores s^(2)_j with zero coarse score fusion, tau = 0.3, sum ranking).
"""
from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


def tint(hex_color: str, weight: float = 0.58):
    """Blend hex_color with white (weight=1 -> original, weight=0 -> white)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (1.0 - weight + weight * r, 1.0 - weight + weight * g, 1.0 - weight + weight * b)


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "stixsans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.75,
    }
)

BLUE_BASE = "#1f77b4"
CORAL_BASE = "#e4575b"

C = {
    "ink": "#1f1f1f",
    "sub": "#4a5058",
    "muted_ink": "#5c6470",
    "grid": "#e5e8ec",
    "spine": "#98a0aa",
    "lat_fill": tint(BLUE_BASE, 0.58),
    "lat_edge": tint(BLUE_BASE, 0.84),
    "lat_muted_fill": tint(BLUE_BASE, 0.40),
    "lat_muted_edge": tint(BLUE_BASE, 0.68),
    "lat_inc_fill": tint(BLUE_BASE, 0.15),
    "lat_inc_edge": tint(BLUE_BASE, 0.90),
    "acc_fill": "#f07d7f",
    "acc_edge": "#d94b50",
    "acc_muted_fill": tint(CORAL_BASE, 0.46),
    "acc_muted_edge": tint(CORAL_BASE, 0.74),
    "acc_inc_fill": "#fde4e5",
    "acc_inc_edge": "#d44248",
    "drop_arrow": "#7a828e",
}


def resolve_raw_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[1] / "ablation_14x14_results" / "unified_lambda0",
        here.parents[1] / "raw_data" / "fig4_loop2_ablation" / "unified_lambda0",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Cannot locate unified_lambda0 raw directory in {candidates}")


def load_metrics_from_raw(raw_root: Path, ckpt_tag: str = "3m7_last") -> dict:
    """Compute exact accuracy (N=1,581) and 1-GPU end-to-end latency (N=100) from raw records."""
    lat_file = raw_root / "lat_dl" / f"latency_1gpu_lambda0_{ckpt_tag}.json"
    if not lat_file.exists():
        lat_file = raw_root / f"latency_1gpu_lambda0_{ckpt_tag}.json"
    lat_data = json.loads(lat_file.read_text(encoding="utf-8"))
    lat_recs = lat_data["per_sample_records"]
    assert len(lat_recs) == 100

    lat_loop1 = statistics.mean(r["e2e_loop1_ms"] for r in lat_recs)
    lat_global = statistics.mean(r["e2e_global_loop2_ms"] for r in lat_recs)
    lat_focus = statistics.mean(r["e2e_focused_loop2_ms"] for r in lat_recs)

    if ckpt_tag == "3m7_last":
        shard_dir = raw_root / "fig4_bundle" / "3m7_last_shards"
        if not shard_dir.exists():
            shard_dir = raw_root / "3m7_last_shards"
        shards = sorted(glob.glob(str(shard_dir / "shard_*.jsonl")))
        recs = [json.loads(ln) for sf in shards for ln in open(sf, encoding="utf-8") if ln.strip()]
        assert len(recs) == 1581, f"Expected 1581 records, got {len(recs)}"
        acc_loop1 = 100.0 * sum(r["hits"]["loop1_sum"] for r in recs) / len(recs)
        acc_global = 100.0 * sum(r["hits"]["global_loop2_lambda0_sum"] for r in recs) / len(recs)
        acc_focus = 100.0 * sum(r["hits"]["focused_loop2_lambda0_sum"] for r in recs) / len(recs)
    elif ckpt_tag == "2m":
        sum_path = raw_root / "fig4_bundle" / "2m_shards" / "summary.json"
        if not sum_path.exists():
            sum_path = raw_root.parent / "8b_official_resize" / "summary.json"
        s2m = json.loads(sum_path.read_text(encoding="utf-8"))
        n_tot = int(s2m["total_examples"])
        assert n_tot == 1581, f"Expected 1581 examples, got {n_tot}"
        acc_loop1 = 100.0 * s2m["variants"]["coarse_only"]["hits"] / n_tot
        acc_global = 100.0 * s2m["variants"]["all_14x14_cw0.0"]["hits"] / n_tot
        acc_focus = 100.0 * s2m["variants"]["focus_h1_cw0.0"]["hits"] / n_tot
    else:
        raise ValueError(f"Unknown ckpt_tag: {ckpt_tag}")

    return {
        "ckpt_tag": ckpt_tag,
        "lat_loop1": round(lat_loop1, 1),
        "lat_global": round(lat_global, 1),
        "lat_focus": round(lat_focus, 1),
        "delta_lat_global": round(lat_global - lat_loop1, 1),
        "delta_lat_focus": round(lat_focus - lat_loop1, 1),
        "acc_loop1": round(acc_loop1, 1),
        "acc_global": round(acc_global, 1),
        "acc_focus": round(acc_focus, 1),
        "delta_acc_global": round(acc_global - acc_loop1, 1),
        "delta_acc_focus": round(acc_focus - acc_loop1, 1),
    }


def draw_sliced_bar_top(ax, x_center, y_cut, tilt, y_top, width, facecolor, edgecolor, lw=0.75, zorder=3):
    """Draw upper segment of a broken bar with an exact tilted bottom cut."""
    x0, x1 = x_center - width / 2.0, x_center + width / 2.0
    yl, yr = y_cut - tilt, y_cut + tilt
    poly = mpatches.Polygon(
        [[x0, yl], [x0, y_top], [x1, y_top], [x1, yr]],
        closed=True,
        facecolor=facecolor,
        edgecolor="none",
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(poly)
    ax.plot([x0, x0, x1, x1], [yl, y_top, y_top, yr], color=edgecolor, linewidth=lw, clip_on=False, zorder=zorder + 0.2)
    ax.plot([x0 - 0.02, x1 + 0.02], [yl, yr], color=edgecolor, linewidth=0.68, linestyle=(0, (2.2, 1.4)), clip_on=False, zorder=zorder + 0.3)


def draw_sliced_bar_bot(ax, x_center, y_cut, tilt, width, facecolor, edgecolor, lw=0.75, zorder=3):
    """Draw lower segment of a broken bar anchored at y=0 with an exact tilted top cut."""
    x0, x1 = x_center - width / 2.0, x_center + width / 2.0
    yl, yr = y_cut - tilt, y_cut + tilt
    poly = mpatches.Polygon(
        [[x0, 0.0], [x0, yl], [x1, yr], [x1, 0.0]],
        closed=True,
        facecolor=facecolor,
        edgecolor="none",
        clip_on=False,
        zorder=zorder,
    )
    ax.add_patch(poly)
    ax.plot([x0, x0], [0.0, yl], color=edgecolor, linewidth=lw, clip_on=False, zorder=zorder + 0.2)
    ax.plot([x1, x1], [0.0, yr], color=edgecolor, linewidth=lw, clip_on=False, zorder=zorder + 0.2)
    ax.plot([x0 - 0.02, x1 + 0.02], [yl, yr], color=edgecolor, linewidth=0.68, linestyle=(0, (2.2, 1.4)), clip_on=False, zorder=zorder + 0.3)


def add_spine_break_slashes(ax_top, ax_bot, spine_color, ratio):
    """Add crisp parallel break slashes on the left y-axis spine."""
    dx, dy_top = 0.036, 0.024
    dy_bot = dy_top * ratio
    kw = dict(color=spine_color, linewidth=0.8, clip_on=False, zorder=8)
    ax_top.plot([-dx, +dx], [-dy_top, +dy_top], transform=ax_top.transAxes, **kw)
    ax_bot.plot([-dx, +dx], [1.0 - dy_bot, 1.0 + dy_bot], transform=ax_bot.transAxes, **kw)


def style_broken_pair(ax_top, ax_bot, xs, xlabels, ylabel):
    ax_top.set_facecolor("#FFFFFF")
    ax_bot.set_facecolor("#FFFFFF")

    for ax in (ax_top, ax_bot):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(C["spine"])
        ax.spines["left"].set_linewidth(0.75)
        ax.yaxis.grid(True, color=C["grid"], linestyle="--", linewidth=0.55, zorder=0)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.56, 2.56)

    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_bot.spines["bottom"].set_color(C["spine"])
    ax_bot.spines["bottom"].set_linewidth(0.75)

    ax_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=7.0, colors=C["ink"], length=2.4, width=0.7, pad=2.0)
    ax_bot.tick_params(axis="y", labelsize=7.0, colors=C["ink"], length=2.4, width=0.7, pad=2.0)
    ax_bot.tick_params(axis="x", labelsize=6.4, colors=C["ink"], length=0, pad=4.2)

    ax_bot.set_xticks(xs)
    ax_bot.set_xticklabels(xlabels, linespacing=1.08)
    xtick_objs = ax_bot.get_xticklabels()
    if len(xtick_objs) == 3:
        xtick_objs[2].set_fontweight("bold")
    ax_top.set_ylabel(ylabel, fontsize=7.7, color=C["ink"], labelpad=3.0)


def render_ablation_loop2(out_dir: Path, ckpt_tag: str = "3m7_last", out_stem: str = "ablation_loop2") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    m = load_metrics_from_raw(resolve_raw_dir(), ckpt_tag=ckpt_tag)

    lat_loop1, lat_global, lat_focus = m["lat_loop1"], m["lat_global"], m["lat_focus"]
    acc_loop1, acc_global, acc_focus = m["acc_loop1"], m["acc_global"], m["acc_focus"]

    fig = plt.figure(figsize=(3.60, 2.42), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    h_top, h_bot = 4.20, 0.98
    h_ratio = h_top / h_bot
    outer = gridspec.GridSpec(1, 2, figure=fig, wspace=0.39, left=0.152, right=0.988, bottom=0.165, top=0.855)
    gs_lat = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[h_top, h_bot], hspace=0.095)
    gs_acc = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1], height_ratios=[h_top, h_bot], hspace=0.095)

    ax_lat_top = fig.add_subplot(gs_lat[0])
    ax_lat_bot = fig.add_subplot(gs_lat[1])
    ax_acc_top = fig.add_subplot(gs_acc[0])
    ax_acc_bot = fig.add_subplot(gs_acc[1])

    xs = np.array([0.0, 1.0, 2.0])
    bar_w = 0.58
    xlabels = ["Loop-1", "Global\nLoop-2", "Focused\nLoop-2"]

    # ---- Left Panel: End-to-End Per-Click Latency (ms) ----
    # 540 ms span -> ticks [900, 1050, 1200, 1350] align pixel-for-pixel with [60, 64, 68, 72] on Right
    lat_y0_top, lat_y1_top = 847.5, 1387.5
    lat_span = lat_y1_top - lat_y0_top
    lat_y1_bot = lat_span / h_ratio
    lat_tilt = 0.016 * lat_span

    ax_lat_top.set_ylim(lat_y0_top, lat_y1_top)
    ax_lat_bot.set_ylim(0.0, lat_y1_bot)
    ax_lat_top.set_yticks([900, 1050, 1200, 1350])
    ax_lat_bot.set_yticks([0])
    style_broken_pair(ax_lat_top, ax_lat_bot, xs, xlabels, "Per-Click Latency (ms)")
    ax_lat_top.yaxis.set_label_coords(-0.34, 0.40)

    lat_fills = [C["lat_fill"], C["lat_muted_fill"], C["lat_fill"]]
    lat_edges = [C["lat_edge"], C["lat_muted_edge"], C["lat_edge"]]
    for idx, xc in enumerate(xs):
        draw_sliced_bar_top(ax_lat_top, xc, lat_y0_top, lat_tilt, lat_loop1, bar_w, lat_fills[idx], lat_edges[idx])
        draw_sliced_bar_bot(ax_lat_bot, xc, lat_y1_bot, lat_tilt, bar_w, lat_fills[idx], lat_edges[idx])

    ax_lat_top.plot(
        [xs[0] + bar_w / 2.0, xs[2] - bar_w / 2.0],
        [lat_loop1, lat_loop1],
        linestyle=(0, (2.6, 1.8)),
        linewidth=0.80,
        color=C["lat_inc_edge"],
        zorder=4,
    )

    lat_inc_global = mpatches.Rectangle(
        (xs[1] - bar_w / 2.0, lat_loop1),
        bar_w,
        lat_global - lat_loop1,
        facecolor=C["lat_inc_fill"],
        edgecolor=C["lat_muted_edge"],
        linewidth=0.85,
        linestyle=(0, (2.3, 1.5)),
        zorder=4.5,
    )
    ax_lat_top.add_patch(lat_inc_global)

    focus_vis_h = max(lat_focus - lat_loop1, 8.0)
    lat_inc_focus = mpatches.Rectangle(
        (xs[2] - bar_w / 2.0, lat_loop1),
        bar_w,
        focus_vis_h,
        facecolor=C["lat_inc_fill"],
        edgecolor=C["lat_inc_edge"],
        linewidth=0.80,
        linestyle=(0, (2.2, 1.4)),
        zorder=4.6,
    )
    ax_lat_top.add_patch(lat_inc_focus)
    add_spine_break_slashes(ax_lat_top, ax_lat_bot, C["spine"], h_ratio)

    ax_lat_top.text(
        xs[0],
        lat_loop1 + 10.0,
        f"{lat_loop1:.1f}",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=C["ink"],
        zorder=7,
    )
    ax_lat_top.text(
        xs[1],
        (lat_loop1 + lat_global) / 2.0,
        f"+{m['delta_lat_global']:.1f}\nms",
        ha="center",
        va="center",
        fontsize=5.7,
        color=C["sub"],
        linespacing=1.06,
        zorder=7,
    )
    ax_lat_top.text(
        xs[1],
        lat_global + 10.0,
        f"{lat_global:.1f}",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=C["muted_ink"],
        zorder=7,
    )
    ax_lat_top.text(
        xs[2],
        lat_loop1 + focus_vis_h + 10.0,
        f"{lat_focus:.1f}\n(+{m['delta_lat_focus']:.1f} ms)",
        ha="center",
        va="bottom",
        fontsize=6.3,
        fontweight="bold",
        color=C["ink"],
        linespacing=1.08,
        zorder=7,
    )

    # ---- Right Panel: ScreenSpot-Pro Accuracy (%) ----
    if ckpt_tag == "3m7_last":
        acc_y0_top, acc_y1_top = 58.6, 73.0
        acc_ticks = [60, 64, 68, 72]
    else:
        acc_y0_top, acc_y1_top = 58.6, 73.0
        acc_ticks = [60, 64, 68, 72]
    acc_span = acc_y1_top - acc_y0_top
    acc_y1_bot = acc_span / h_ratio
    acc_tilt = 0.016 * acc_span

    ax_acc_top.set_ylim(acc_y0_top, acc_y1_top)
    ax_acc_bot.set_ylim(0.0, acc_y1_bot)
    ax_acc_top.set_yticks(acc_ticks)
    ax_acc_bot.set_yticks([0])
    style_broken_pair(ax_acc_top, ax_acc_bot, xs, xlabels, "ScreenSpot-Pro Acc. (%)")
    ax_acc_top.yaxis.set_label_coords(-0.24, 0.40)

    # Bars 0 (Loop-1) and 2 (Focused Loop-2 base) span both broken segments; Bar 1 (Global Loop-2 = 0.0%) sits at y=0 in ax_acc_bot
    for xc in (xs[0], xs[2]):
        draw_sliced_bar_top(ax_acc_top, xc, acc_y0_top, acc_tilt, acc_loop1, bar_w, C["acc_fill"], C["acc_edge"])
        draw_sliced_bar_bot(ax_acc_bot, xc, acc_y1_bot, acc_tilt, bar_w, C["acc_fill"], C["acc_edge"])

    # Global Loop-2 at y = 0.0% in bottom segment: crisp zero-height baseline cap + direct 0.0% label
    ax_acc_bot.plot(
        [xs[1] - bar_w / 2.0, xs[1] + bar_w / 2.0],
        [0.08, 0.08],
        color=C["acc_muted_edge"],
        linewidth=1.5,
        solid_capstyle="butt",
        clip_on=False,
        zorder=5,
    )
    ax_acc_bot.text(
        xs[1],
        0.38,
        f"{acc_global:.1f}%",
        ha="center",
        va="bottom",
        fontsize=6.6,
        color=C["muted_ink"],
        zorder=7,
    )

    # Horizontal Loop-1 accuracy reference line across all 3 columns
    ax_acc_top.plot(
        [xs[0] + bar_w / 2.0, xs[2] - bar_w / 2.0],
        [acc_loop1, acc_loop1],
        linestyle=(0, (2.6, 1.8)),
        linewidth=0.80,
        color=C["acc_inc_edge"],
        zorder=4,
    )

    # Downward collapse arrow from Loop-1 reference line through the break toward 0.0%
    ax_acc_top.annotate(
        "",
        xy=(xs[1], acc_y0_top + 0.55),
        xytext=(xs[1], acc_loop1 - 0.18),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.30,head_width=0.19",
            color=C["drop_arrow"],
            lw=0.80,
            linestyle=(0, (2.2, 1.4)),
        ),
        zorder=5,
    )
    ax_acc_top.text(
        xs[1],
        0.5 * (acc_loop1 + acc_y0_top + 0.6),
        f"\u2212{acc_loop1 - acc_global:.1f}%",
        ha="center",
        va="center",
        fontsize=6.2,
        color=C["sub"],
        bbox=dict(boxstyle="round,pad=0.10", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
        zorder=6,
    )

    # Focused Loop-2 accuracy gain block
    acc_inc_focus = mpatches.Rectangle(
        (xs[2] - bar_w / 2.0, acc_loop1),
        bar_w,
        acc_focus - acc_loop1,
        facecolor=C["acc_inc_fill"],
        edgecolor=C["acc_inc_edge"],
        linewidth=0.95,
        linestyle=(0, (2.4, 1.6)),
        zorder=4.5,
    )
    ax_acc_top.add_patch(acc_inc_focus)
    add_spine_break_slashes(ax_acc_top, ax_acc_bot, C["spine"], h_ratio)

    ax_acc_top.text(
        xs[0],
        acc_loop1 + 0.25,
        f"{acc_loop1:.1f}%",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=C["ink"],
        zorder=7,
    )
    ax_acc_top.text(
        xs[2],
        (acc_loop1 + acc_focus) / 2.0,
        f"+{m['delta_acc_focus']:.1f}%",
        ha="center",
        va="center",
        fontsize=5.8,
        fontweight="bold",
        color=C["ink"],
        zorder=7,
    )
    ax_acc_top.text(
        xs[2],
        acc_focus + 0.25,
        f"{acc_focus:.1f}%",
        ha="center",
        va="bottom",
        fontsize=6.7,
        fontweight="bold",
        color=C["ink"],
        zorder=7,
    )

    # Shared figure-level legend at top
    leg_handles = [
        mpatches.Patch(facecolor=C["lat_fill"], edgecolor=C["lat_edge"], linewidth=0.75, label="Latency"),
        mpatches.Patch(facecolor=C["acc_fill"], edgecolor=C["acc_edge"], linewidth=0.75, label="Accuracy"),
        mpatches.Patch(
            facecolor="#eef3f8",
            edgecolor="#56616e",
            linewidth=0.80,
            linestyle=(0, (2.0, 1.2)),
            label="Loop-2 \u0394",
        ),
    ]
    fig.legend(
        handles=leg_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.992),
        ncol=3,
        frameon=False,
        fontsize=6.9,
        handlelength=1.15,
        handleheight=0.80,
        handletextpad=0.40,
        columnspacing=1.15,
    )

    pdf_path = out_dir / f"{out_stem}.pdf"
    png_path = out_dir / f"{out_stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path} | metrics={m}")
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", choices=["3m7_last", "2m"], default="3m7_last")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    ap.add_argument("--stem", default="fig4_ablation_loop2")
    args = ap.parse_args()
    render_ablation_loop2(args.out_dir, ckpt_tag=args.ckpt, out_stem=args.stem)
