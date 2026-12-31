#!/usr/bin/env python3
"""Run all Figure (1-7), Table (1-5), and Limitation reproduction scripts end-to-end
using the records and artwork from the separate v4 archive.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "4_figures_and_tables" / "scripts"

JOBS = [
    ("Figure 1 (Teaser & Pareto Scatter)", SCRIPTS / "fig1_teaser.py"),
    ("Figure 2 (Architecture Overview)", SCRIPTS / "fig2_architecture" / "render_main.py"),
    ("Figure 3 (Per-Click Latency Bar Chart)", SCRIPTS / "fig3_efficiency_bar.py"),
    ("Figure 4 (Coarse-to-Fine Loop-2 Ablation)", SCRIPTS / "fig4_ablation_loop2.py"),
    ("Figure 5 (1M Constant-LR SFT Data Scaling)", SCRIPTS / "fig5_scaling_sft_constant.py"),
    ("Figure 6 (300-Scene Ones-Digit Preference)", SCRIPTS / "fig6_digit_bias.py"),
    ("Figure 7 (Layer-L Query-Source Ablation Curves)", SCRIPTS / "fig7_ablation_query_source.py"),
    ("Table 1 (Main ScreenSpot-Pro & OSWorld-G Results)", SCRIPTS / "tab1_main_results.py"),
    ("Table 2 (General Capability Evaluation, t=0.7)", SCRIPTS / "tab2_general_capability.py"),
    ("Table 3 (Appendix Disclosed Baseline Recipes)", SCRIPTS / "tab3_appendix_recipes.py"),
    ("Table 4 & Table 5 (Appendix Dataset & Hyperparameters)", SCRIPTS / "tab4_tab5_appendix_training.py"),
    ("Limitation (Page 9 Text Aspect-Ratio Breakdown)", SCRIPTS / "sec_limitation_aspect_ratio.py"),
]


def main() -> None:
    required = [
        ROOT / "3_main_eval_logs_and_outputs",
        ROOT / "4_figures_and_tables" / "raw_data",
        SCRIPTS / "fig2_architecture" / "component.png",
        SCRIPTS / "fig2_architecture" / "qwen3vl_logo.png",
    ]
    missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing inputs from the v4 archive (see README.md):\n  "
            + "\n  ".join(missing)
        )
    print("=" * 72)
    print("FocusLoop Reproducibility Package — Full Figure & Table Verification")
    print("=" * 72)
    for title, script in JOBS:
        print(f"\n[RUN] {title}: {script.relative_to(ROOT)}")
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr, file=sys.stderr)
            raise SystemExit(f"[FAIL] {title} exited with code {proc.returncode}")
        for line in proc.stdout.strip().splitlines()[-4:]:
            print(f"  {line}")
    print("\n" + "=" * 72)
    print("ALL 7 FIGURES, 5 TABLES, AND LIMITATION METRICS REPRODUCED SUCCESSFULLY!")
    print(f"Outputs written to: {ROOT / '4_figures_and_tables' / 'outputs'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
