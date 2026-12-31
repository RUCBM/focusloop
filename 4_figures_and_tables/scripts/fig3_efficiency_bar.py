"""Efficiency bar chart: latency (seconds per click) on ScreenSpot-Pro, horizontal bars with prefill vs. decode split.

Total latency & 95% bootstrap CI: unified harness over all 1,581 samples (baseline_eval_results/summary.json & *_s*.jsonl).
Prefill vs. decode split: measured on node-0 (8x MI300X, batch 1, PyTorch forward hooks, baseline_eval_results/prof_pd/summary_pd.json).
Palette follows the teaser: FocusLoop red, coordinate-free baselines orange, coordinate-generating blue.
Solid segment = VLM prefill (vision encoder + LLM prefill); hatched segment = action/coordinate decode.
Usage: python figures/efficiency_bar.py
"""
import json
import random
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Patch

PKG_ROOT = Path(__file__).resolve().parents[2]
S = json.loads((PKG_ROOT / "3_main_eval_logs_and_outputs" / "screenspot_pro" / "summary.json").read_text(encoding="utf-8"))
PD = json.loads((PKG_ROOT / "4_figures_and_tables" / "raw_data" / "fig1_fig3_latency_pd" / "summary_pd.json").read_text(encoding="utf-8"))


def boot_ci(key, n_boot=1000, seed=0):
    """95% bootstrap CI of the mean latency (s/click) over the 1,581 per-sample latencies."""
    lat = []
    for f in sorted((PKG_ROOT / "3_main_eval_logs_and_outputs" / "screenspot_pro" / "raw_shards").glob(f"{key}_s[0-9].jsonl")):
        lat += [json.loads(l)["model_s"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lat) == 1581, (key, len(lat))
    rng = random.Random(seed)
    bs = sorted(sum(rng.choices(lat, k=len(lat))) / len(lat) for _ in range(n_boot))
    return bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot) - 1]


def tint(hex_color, weight=0.55):
    """Blend hex_color with white (weight=1 -> original color, weight=0 -> white)."""
    r, g, b = mcolors.to_rgb(hex_color)
    return (1 - weight + weight * r, 1 - weight + weight * g, 1 - weight + weight * b)


RED, BLUE, ORANGE = "#e8000b", "#1f77b4", "#ff7f0e"
INK, GRAY = "#1f1f1f", "#7a7a7a"
CF = ("guiaima_3b",)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 6.5,
    "axes.linewidth": 0.6,
    "hatch.linewidth": 0.45,
})

NAMES = {
    "fl2b": "FocusLoop", "fl8b": "FocusLoop",
    "venus2b": "UI-Venus-1.5", "venus8b": "UI-Venus-1.5",
    "guiaima_3b": "GUI-AIMA",
    "owl15_2b": "GUI-Owl-1.5", "owl15_8b": "GUI-Owl-1.5",
    "uitars15_7b": "UI-TARS-1.5", "holo2_8b": "Holo2",
}
GROUPS = [
    ("≤3B", ["fl2b", "venus2b", "guiaima_3b", "owl15_2b"]),
    ("7–8B", ["fl8b", "uitars15_7b", "venus8b", "holo2_8b", "owl15_8b"]),
]

FW, FH = 7.7 / 2.54, 2.52
fig, axes = plt.subplots(2, 1, figsize=(FW, FH), sharex=True,
                         gridspec_kw={"height_ratios": [len(g[1]) for g in GROUPS], "hspace": 0.20})
XMAX = 2.58
H = 0.64

for ax, (title, keys) in zip(axes, GROUPS):
    # slowest at top, fastest (FocusLoop) at bottom so the arrow curves down to FocusLoop
    keys = sorted(keys, key=lambda k: S[k]["model_s_mean"], reverse=True)
    ys, his = {}, {}
    for i, k in enumerate(keys):
        y = len(keys) - 1 - i
        lat = S[k]["model_s_mean"]
        pre = lat * PD[k]["prefill_frac"]
        dec = lat - pre
        lo, hi = boot_ci(k)
        ys[k], his[k] = y, hi
        ours = k.startswith("fl")
        base_c = RED if ours else (ORANGE if k in CF else BLUE)
        pre_fc = tint(base_c, 0.92 if ours else 0.62)
        dec_fc = tint(base_c, 0.22 if ours else 0.18)
        dec_hc = tint(base_c, 0.95 if ours else 0.80)

        # Prefill segment (solid)
        ax.barh(y, pre, height=H, color=pre_fc, ec="none", zorder=3)
        # Decode segment (light fill + diagonal hatch)
        ax.barh(y, dec, left=pre, height=H, color=dec_fc, ec="none", zorder=3)
        ax.barh(y, dec, left=pre, height=H, color="none", ec=dec_hc, hatch="//////", lw=0.0, zorder=3.2)
        # Thin divider between prefill and decode + outer bar border
        ax.plot([pre, pre], [y - H / 2, y + H / 2], color="black" if ours else dec_hc, lw=0.35, zorder=3.4)
        ax.barh(y, lat, height=H, color="none", ec="black" if ours else tint(base_c, 0.78),
                lw=0.55 if ours else 0.35, zorder=3.5)

        ax.errorbar(lat, y, xerr=[[lat - lo], [hi - lat]], fmt="none", ecolor=INK, elinewidth=0.6,
                    capsize=1.5, capthick=0.6, zorder=4)
        ax.text(hi + 0.035, y, f"{lat:.2f}", va="center", ha="left", fontsize=5.8,
                color=RED if ours else INK, fontweight="bold" if ours else "normal", zorder=4)

    fl = keys[-1]
    rival = keys[-2]
    x_start = his[rival] + 0.225
    x_end = his[fl] + 0.235
    ax.add_patch(FancyArrowPatch((x_start, ys[rival] - 0.03), (x_end, ys[fl] + 0.01),
                                 arrowstyle="-|>", mutation_scale=5.6, color=RED, lw=0.8,
                                 connectionstyle="arc3,rad=-0.42", shrinkA=0, shrinkB=0, zorder=5))
    speedup = S[rival]["model_s_mean"] / S[fl]["model_s_mean"]
    ax.text(x_start + 0.06, ys[fl] + 0.34, f"{speedup:.2f}× faster",
            va="center", ha="left", fontsize=5.8, fontweight="bold", color=RED, zorder=5)

    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([NAMES[k] for k in reversed(keys)], fontsize=5.9)
    for lab, k in zip(ax.get_yticklabels(), reversed(keys)):
        if k.startswith("fl"):
            lab.set_color(RED)
            lab.set_fontweight("bold")
    ax.set_ylim(-0.60, len(keys) - 0.40)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5])
    ax.grid(axis="x", color="#e6e6e6", lw=0.5, ls="--", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", length=2, width=0.5, pad=1.8, labelsize=5.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.text(XMAX - 0.02, len(keys) - 0.48, title, ha="right", va="top", fontsize=6.0,
            fontstyle="italic", fontweight="bold", color=GRAY,
            bbox=dict(boxstyle="round,pad=0.18", fc="#f4f5f7", ec="#dcdfe3", lw=0.4))

leg_type = [
    Patch(facecolor=tint(BLUE, 0.62), edgecolor=tint(BLUE, 0.78), linewidth=0.4, label="Coord. gen."),
    Patch(facecolor=tint(ORANGE, 0.62), edgecolor=tint(ORANGE, 0.78), linewidth=0.4, label="Coord.-free"),
    Patch(facecolor=tint(RED, 0.92), edgecolor="black", linewidth=0.55, label="FocusLoop (ours)"),
]
leg_stage = [
    Patch(facecolor="#8c939d", edgecolor="#5f6670", linewidth=0.4, label="Prefill (ViT + LLM)"),
    Patch(facecolor="#e6e8ec", edgecolor="#4f5660", hatch="//////", linewidth=0.4, label="Decode"),
]
l1 = axes[0].legend(handles=leg_type, loc="lower center", bbox_to_anchor=(0.42, 1.15), ncol=3,
                    fontsize=5.2, frameon=False, handlelength=1.05, handletextpad=0.35, columnspacing=0.90)
axes[0].add_artist(l1)
axes[0].legend(handles=leg_stage, loc="lower center", bbox_to_anchor=(0.42, 1.01), ncol=2,
               fontsize=5.2, frameon=False, handlelength=1.25, handletextpad=0.38, columnspacing=1.2)

axes[-1].set_xlabel("Seconds / click (lower is better)", fontsize=6.0, labelpad=2)
fig.subplots_adjust(left=0.185, right=0.985, top=0.84, bottom=0.13)
for ext in ("pdf", "png"):
    fig.savefig(PKG_ROOT / "4_figures_and_tables" / "outputs" / f"fig3_efficiency_bar.{ext}", dpi=450, bbox_inches="tight", pad_inches=0.02)
print("saved outputs/fig3_efficiency_bar.{pdf,png}")
