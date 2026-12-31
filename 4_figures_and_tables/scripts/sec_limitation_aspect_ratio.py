#!/usr/bin/env python3
"""Reproduce the quantitative aspect-ratio analysis in the Limitation section (Page 9):
ScreenSpot-Pro Text accuracy gap between FocusLoop-8B and Indeed-UI-8B stratified by
target box aspect ratio W/H < 4 vs. W/H >= 4.
"""
from __future__ import annotations

import json
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
SS_DIR = PKG_ROOT / "3_main_eval_logs_and_outputs" / "screenspot_pro" / "per_sample_merged"
OUT_DIR = PKG_ROOT / "4_figures_and_tables" / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fl_rows = [json.loads(l) for l in (SS_DIR / "fl8b_3m7_last.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    in_rows = [json.loads(l) for l in (SS_DIR / "indeed8b_kvp.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    buckets = {"wh_lt_4": [], "wh_ge_4": []}
    for rf, ri in zip(fl_rows, in_rows):
        assert rf["index"] == ri["index"]
        if rf["ui_type"] != "text":
            continue
        x1, y1, x2, y2 = rf["gt_bbox"]
        ar = (x2 - x1) / max(1e-6, (y2 - y1))
        key = "wh_lt_4" if ar < 4.0 else "wh_ge_4"
        buckets[key].append((rf["score"], ri["score"]))

    report = {}
    for k, label in [("wh_lt_4", "W/H < 4"), ("wh_ge_4", "W/H >= 4")]:
        pairs = buckets[k]
        fl_acc = 100.0 * sum(p[0] for p in pairs) / len(pairs)
        in_acc = 100.0 * sum(p[1] for p in pairs) / len(pairs)
        report[k] = {
            "bucket": label,
            "num_text_samples": len(pairs),
            "FocusLoop_8B_acc": round(fl_acc, 2),
            "Indeed_UI_8B_acc": round(in_acc, 2),
            "gap_pp_Indeed_minus_FocusLoop": round(in_acc - fl_acc, 1),
        }

    (OUT_DIR / "sec_limitation_aspect_ratio.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved Limitation aspect-ratio breakdown -> outputs/sec_limitation_aspect_ratio.json:")
    for v in report.values():
        print(f"  {v['bucket']} (n={v['num_text_samples']}): FocusLoop-8B={v['FocusLoop_8B_acc']:.2f}%, "
              f"Indeed-UI-8B={v['Indeed_UI_8B_acc']:.2f}%, Gap={v['gap_pp_Indeed_minus_FocusLoop']:.1f} pp")


if __name__ == "__main__":
    main()
