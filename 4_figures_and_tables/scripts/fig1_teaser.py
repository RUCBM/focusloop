"""FocusLoop teaser (Figure 1), one ACL column (7.7 cm wide).

Top: schematic. One screenshot + instruction goes through the VLM, then
  (a) coordinate generation: the click is written out token by token;
  (b) FocusLoop: one <act> token -> coarse token map -> loop once -> fine patches -> click.
Bottom (c): accuracy vs throughput, real numbers from the unified harness (baseline_eval_results/summary.json).
Everything is drawn in an inch-based canvas so it can be nudged by hand.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

PKG_ROOT = Path(__file__).resolve().parents[2]
S = json.loads((PKG_ROOT / "3_main_eval_logs_and_outputs" / "screenspot_pro" / "summary.json").read_text(encoding="utf-8"))

RED, RED_L = "#e8000b", "#fde3e3"
BLUE, BLUE_L = "#1f77b4", "#e3eef8"
GREEN, GREEN_D = "#ff7f0e", "#b35400"   # coordinate-free baselines (GUI-Actor, GUI-AIMA)
CF = ("guiactor_3b", "guiactor_7b", "guiaima_3b")
INK, GRAY, LINE = "#1f1f1f", "#7a7a7a", "#a9adb3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 6.5, "axes.linewidth": 0.6})
FW, FH = 7.7 / 2.54, 3.78
fig = plt.figure(figsize=(FW, FH))
cv = fig.add_axes([0, 0, 1, 1]); cv.set_xlim(0, FW); cv.set_ylim(0, FH); cv.axis("off")


def box(x, y, w, h, fc, ec, lw=0.6, r=0.035, z=2):
    cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def arrow(p, q, color=INK, lw=0.7, rad=0.0, ms=6, z=3, ls="-"):
    cv.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z))


def text(x, y, s, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    cv.text(x, y, s, **kw)


def screenshot(x, y, w, h):
    """Stylised desktop app: title bar, side panel, canvas, toolbar with a small target icon."""
    box(x, y, w, h, "white", LINE, lw=0.6, r=0.03)
    tb = h * 0.13
    cv.add_patch(Rectangle((x, y + h - tb), w, tb, fc="#e6e8eb", ec="none", zorder=2.1))
    for k in range(3):
        cv.add_patch(Circle((x + 0.035 + k * 0.03, y + h - tb / 2), 0.0095,
                            fc=["#f28b82", "#fdd663", "#81c995"][k], ec="none", zorder=2.2))
    cv.add_patch(Rectangle((x + 0.025, y + 0.03), w * 0.18, h - tb - 0.06, fc="#eceef1", ec="none", zorder=2.1))
    for k in range(5):
        cv.add_patch(Rectangle((x + 0.035, y + h - tb - 0.065 - k * 0.055), w * 0.12, 0.018, fc="#cfd3d8",
                               ec="none", zorder=2.2))
    cv.add_patch(Rectangle((x + w * 0.27, y + 0.12), w * 0.46, h - tb - 0.16, fc="#f7f7f8", ec="#dcdfe3",
                           lw=0.4, zorder=2.1))
    cv.add_patch(Circle((x + w * 0.50, y + 0.12 + (h - tb - 0.16) * 0.55), 0.055, fc="#d6dbe1", ec="none",
                        zorder=2.2))
    for k in range(4):
        cv.add_patch(Rectangle((x + w * 0.80, y + h - tb - 0.08 - k * 0.07), w * 0.13, 0.04, fc="#e1e4e8",
                               ec="none", zorder=2.2))
    tx, ty, s = x + w * 0.27, y + 0.04, 0.036  # toolbar row; the 5th icon is the target
    for k in range(6):
        cv.add_patch(Rectangle((tx + k * (s + 0.016), ty), s, s, fc=RED if k == 4 else "#c9ced4", ec="none",
                               zorder=2.3))


def grid(x, y, w, h, nr, nc, heat, lw=0.35, z=2.5):
    cw, ch = w / nc, h / nr
    cm = plt.get_cmap("Reds")
    for r in range(nr):
        for c in range(nc):
            cv.add_patch(Rectangle((x + c * cw, y + (nr - 1 - r) * ch), cw, ch, fc=cm(0.06 + 0.84 * heat[r, c]),
                                   ec="white", lw=lw, zorder=z))
    cv.add_patch(Rectangle((x, y), w, h, fc="none", ec="#8d939a", lw=0.5, zorder=z + 0.1))
    return cw, ch


def blob(nr, nc, r0, c0, sigma):
    rr, cc = np.mgrid[0:nr, 0:nc]
    g = np.exp(-((rr - r0) ** 2 + (cc - c0) ** 2) / (2 * sigma ** 2))
    return g / g.max()


# ------------------------------------------------------------------ shared input: screenshot + instruction -> VLM
Y0 = 2.01                       # bottom of the schematic area
SW, SH = 0.66, 0.50
sx, sy = 0.05, Y0 + 0.40
screenshot(sx, sy, SW, SH)
text(sx + SW / 2, sy - 0.08, "“add new layer”", fontsize=5.8, style="italic", color=INK)
text(sx + SW / 2, sy + SH + 0.09, "Input", fontsize=5.4, color=GRAY)
vx, vw = 0.80, 0.26
vy0, vy1 = Y0 + 0.08, FH - 0.10
box(vx, vy0, vw, vy1 - vy0, "#eef0f3", "#8d939a", lw=0.7, r=0.05)
text(vx + vw / 2, (vy0 + vy1) / 2, "VLM", fontsize=7, fontweight="bold", rotation=90, color=INK)
arrow((sx + SW + 0.01, sy + SH / 2), (vx - 0.01, sy + SH / 2))

# ------------------------------------------------------------------ (a) coordinate generation
YA = FH - 0.46                  # token row centre
BX = vx + vw + 0.06
text(BX, FH - 0.17, "(a) Coordinate generation", fontsize=6.6, fontweight="bold", color=BLUE, ha="left")
text(BX + 0.07, YA - 0.165, "one token per step, ~10–80 steps per click", fontsize=5.2, color=BLUE, ha="left")
arrow((vx + vw + 0.005, YA), (BX + 0.05, YA), color=BLUE)
toks = ["…", "[", "9", "6", "4", ",", "9", "5", "6", "]"]
tw, gap = 0.135, 0.032
x = BX + 0.07
cent = []
for t in toks:
    if t == "…":
        text(x + 0.04, YA, "…", fontsize=7, color=GRAY); x += 0.10; continue
    digit = t.isdigit()
    box(x, YA - 0.085, tw, 0.17, BLUE_L if digit else "#f1f2f4", BLUE if digit else "#b8bcc2", lw=0.55, r=0.025)
    text(x + tw / 2, YA, t, fontsize=6.2, family="DejaVu Sans Mono", color=INK)
    cent.append(x + tw / 2)
    x += tw + gap
for a, b in zip(cent[:-1], cent[1:]):  # each token is fed back before the next one is produced
    arrow((a + 0.02, YA + 0.095), (b - 0.02, YA + 0.095), color=BLUE, lw=0.45, rad=-0.6, ms=3.5)

# ------------------------------------------------------------------ (b) FocusLoop
YB = Y0 + 0.45                  # centre of the (b) row
text(BX, Y0 + 0.97, "(b) FocusLoop (ours)", fontsize=6.6, fontweight="bold", color=RED, ha="left")
arrow((vx + vw + 0.005, YB), (BX + 0.04, YB), color=RED)
ax0 = BX + 0.05
box(ax0, YB - 0.085, 0.30, 0.17, RED_L, RED, lw=0.8, r=0.03)
text(ax0 + 0.15, YB, "<act>", fontsize=5.8, family="DejaVu Sans Mono", fontweight="bold", color=INK)
text(ax0 + 0.15, YB - 0.17, "1 token", fontsize=5.4, color=RED)
gx, gy, gw, gh = ax0 + 0.40, YB - 0.24, 0.62, 0.48       # coarse map
nr, nc, hr, hc = 6, 8, 4, 6
cw_, ch_ = grid(gx, gy, gw, gh, nr, nc, blob(nr, nc, hr, hc, 0.9))
hx0, hy0 = gx + (hc - 1) * cw_, gy + (nr - 1 - hr - 1) * ch_   # 3x3 halo around the top-1 token
cv.add_patch(Rectangle((hx0, hy0), 3 * cw_, 3 * ch_, fc="none", ec=INK, lw=0.6, ls=(0, (2, 1)), zorder=3))
cv.add_patch(Rectangle((gx + hc * cw_, gy + (nr - 1 - hr) * ch_), cw_, ch_, fc="none", ec=RED, lw=1.0, zorder=3.1))
arrow((ax0 + 0.31, YB), (gx - 0.02, YB), color=RED)
text(gx + gw / 2, gy - 0.075, "Loop 1: coarse", fontsize=5.2, color=INK)
fx, fy, fw = gx + gw + 0.20, gy, 0.48                    # fine map = zoom into the halo
# 3x3 coarse tokens of the halo, each split into its 2x2 pre-merge patches -> 6x6 fine patches
FR, FC = 2, 3                                               # peak fine patch (inside the centre coarse token)
fine_heat = np.kron(np.array([[0.10, 0.22, 0.12], [0.20, 0.45, 0.25], [0.08, 0.18, 0.10]]), np.ones((2, 2)))
fine_heat[2:4, 2:4] = [[0.55, 1.0], [0.42, 0.60]]           # inside the top-1 token: one patch stands out
fcw, fch = grid(fx, fy, fw, gh, 6, 6, fine_heat, lw=0.3)
for k in (1, 2):                                            # coarse-token boundaries
    cv.plot([fx + 2 * k * fcw] * 2, [fy, fy + gh], color="#6f757c", lw=0.8, zorder=2.6)
    cv.plot([fx, fx + fw], [fy + 2 * k * fch] * 2, color="#6f757c", lw=0.8, zorder=2.6)
cv.add_patch(Rectangle((fx + 2 * fcw, fy + 2 * fch), 2 * fcw, 2 * fch, fc="none", ec=RED, lw=1.0, zorder=2.7))
px, py = fx + FC * fcw + fcw / 2, fy + (5 - FR) * fch + fch / 2
cv.add_patch(Circle((px, py), 0.035, fc="none", ec="white", lw=1.6, zorder=4))
cv.add_patch(Circle((px, py), 0.035, fc="none", ec=INK, lw=0.7, zorder=4.1))
cv.add_patch(Circle((px, py), 0.008, fc=INK, ec="none", zorder=4.2))
text(fx + fw / 2, gy - 0.075, "Loop 2: fine", fontsize=5.2, color=INK)
for (ax_, ay_), (bx_, by_) in [((hx0 + 3 * cw_, hy0 + 3 * ch_), (fx, fy + gh)), ((hx0 + 3 * cw_, hy0), (fx, fy))]:
    cv.plot([ax_, bx_], [ay_, by_], color="#8d939a", lw=0.45, ls=(0, (2, 1.5)), zorder=2)
lx, ly = gx + gw / 2 + 0.25, gy + gh + 0.02               # "loop" arc over the two maps
cv.add_patch(Arc((lx, ly), 0.62, 0.30, theta1=10, theta2=170, color=RED, lw=0.8, zorder=3))
arrow((lx + 0.30, ly + 0.03), (lx + 0.31, ly - 0.005), color=RED, lw=0.8, ms=5)
text(lx + 0.36, ly + 0.15, "loop", fontsize=5.4, color=RED, ha="left")
text(BX + 0.05, Y0 - 0.02, "no coordinate tokens", fontsize=5.4, color=RED, ha="left")

# ------------------------------------------------------------------ (c) accuracy vs throughput (real numbers)
cv.plot([0.05, FW - 0.05], [Y0 - 0.13, Y0 - 0.13], color="#dddddd", lw=0.6)
axP = fig.add_axes([0.33 / FW, 0.27 / FH, (FW - 0.37) / FW, 1.52 / FH])
BASE = ["qw2b", "qw8b", "venus2b", "venus8b", "maiui2b", "maiui8b", "owl15_2b", "owl15_8b", "holo2_4b", "holo2_8b",
        "guiactor_3b", "guiactor_7b", "guiaima_3b", "uitars15_7b", "kvground8b", "indeed8b_kvp"]
for t in BASE:
    small = t.endswith(("2b", "3b", "4b"))
    axP.plot(S[t]["clicks_per_s"], S[t]["overall"], "o", ms=3.0 if small else 4.4,
             color=GREEN if t in CF else BLUE, alpha=0.7 if t in CF else 0.55,
             mec="white", mew=0.4, zorder=3)
for fam in [("qw2b", "qw8b"), ("venus2b", "venus8b"), ("maiui2b", "maiui8b"), ("owl15_2b", "owl15_8b"),
            ("holo2_4b", "holo2_8b"), ("guiactor_3b", "guiactor_7b")]:   # same family: small -> large
    axP.plot([S[t]["clicks_per_s"] for t in fam], [S[t]["overall"] for t in fam], ls="--", lw=0.6,
             color=GREEN if fam[0] in CF else BLUE,
             alpha=0.45, zorder=2)
fl = sorted((S[t]["clicks_per_s"], S[t]["overall"], t) for t in ["fl2b", "fl8b"])
axP.plot([p[0] for p in fl], [p[1] for p in fl], ls="--", lw=0.9, color=RED, zorder=4)
for xx, yy, t in fl:
    axP.plot(xx, yy, "*", ms=8 if t == "fl2b" else 10.5, color=RED, mec="black", mew=0.4, zorder=5)
axP.annotate("FocusLoop-8B", (S["fl8b"]["clicks_per_s"], S["fl8b"]["overall"]), xytext=(0, -10.5),
             textcoords="offset points", fontsize=5.8, fontweight="bold", color=RED, va="top", ha="left")
axP.annotate("FocusLoop-2B", (S["fl2b"]["clicks_per_s"], S["fl2b"]["overall"]), xytext=(6, -13),
             textcoords="offset points", fontsize=5.8, fontweight="bold", color=RED, va="top", ha="right")
NAMES = {"qw2b": "Qwen3-VL-2B", "qw8b": "Qwen3-VL-8B", "venus2b": "UI-Venus-1.5-2B", "venus8b": "UI-Venus-1.5-8B",
         "maiui2b": "MAI-UI-2B", "maiui8b": "MAI-UI-8B", "owl15_2b": "GUI-Owl-1.5-2B", "owl15_8b": "GUI-Owl-1.5-8B",
         "holo2_4b": "Holo2-4B", "holo2_8b": "Holo2-8B", "guiactor_3b": "GUI-Actor-3B", "guiactor_7b": "GUI-Actor-7B",
         "guiaima_3b": "GUI-AIMA-3B", "uitars15_7b": "UI-TARS-1.5-7B", "kvground8b": "KV-Ground-8B",
         "indeed8b_kvp": "Indeed-UI-8B"}
LPOS = {  # offset (pt), ha, va
    "indeed8b_kvp": ((4, 0), "left", "center"), "kvground8b": None,
    "owl15_8b": ((-4, 0), "right", "center"), "venus8b": ((0, -4), "center", "top"),
    "maiui8b": ((-4, 0), "right", "center"), "holo2_8b": ((-3, 1), "right", "bottom"),
    "qw8b": ((-4, 0), "right", "center"), "maiui2b": ((3, 1), "left", "bottom"),
    "venus2b": ((4, 0), "left", "center"), "holo2_4b": ((4, 0), "left", "center"),
    "owl15_2b": ((3, -1), "left", "top"), "guiaima_3b": ((0, -4), "center", "top"),
    "uitars15_7b": ((-3, 0), "right", "center"), "qw2b": ((0, -4), "center", "top"),
    "guiactor_7b": ((3, 1), "left", "bottom"), "guiactor_3b": ((-1, -3.5), "left", "top")}
NAMES["indeed8b_kvp"] = "Indeed-UI-8B / KV-Ground-8B"
for t in BASE:
    if LPOS[t] is None:
        continue
    off, ha, va = LPOS[t]
    axP.annotate(NAMES[t], (S[t]["clicks_per_s"], S[t]["overall"]), xytext=off, textcoords="offset points",
                 ha=ha, va=va, fontsize=4.3, color=GREEN_D if t in CF else "#3d5a75", zorder=6)
axP.text(0.015, 0.985, "(c)", transform=axP.transAxes, fontsize=6.6, fontweight="bold", ha="left", va="top")
from matplotlib.lines import Line2D
H = [Line2D([], [], ls="", marker="o", ms=4, color=BLUE, alpha=0.7, mec="white", mew=0.4, label="Coordinate generation"),
     Line2D([], [], ls="", marker="o", ms=4, color=GREEN, alpha=0.8, mec="white", mew=0.4, label="Coordinate-free"),
     Line2D([], [], ls="", marker="*", ms=5.2, color=RED, mec="black", mew=0.4, label="FocusLoop (ours)")]
axP.legend(handles=H, loc="lower right", bbox_to_anchor=(0.995, 0.015), fontsize=4.7, frameon=True, framealpha=0.9,
           edgecolor="#d0d0d0", handletextpad=0.3, borderpad=0.4, labelspacing=0.3).get_frame().set_linewidth(0.5)
axP.set_xlim(-0.12, 3.05); axP.set_ylim(40, 76)
axP.set_xlabel("Throughput (clicks / s)", fontsize=6, labelpad=1.5)
axP.set_ylabel("Accuracy (%)", fontsize=6, labelpad=1.5)
axP.tick_params(labelsize=5.5, length=2, pad=1.5)
for s in ("top", "right"):
    axP.spines[s].set_visible(False)
axP.grid(True, ls="--", lw=0.4, color="#e3e3e3"); axP.set_axisbelow(True)

out = PKG_ROOT / "4_figures_and_tables" / "outputs"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "teaser.pdf")
fig.savefig(out / "teaser.png", dpi=400)
print("ok")
