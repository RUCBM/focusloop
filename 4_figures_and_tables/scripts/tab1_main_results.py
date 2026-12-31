#!/usr/bin/env python3
"""Reproduce Table 1 (Main ScreenSpot-Pro & OSWorld-G accuracy table) directly from
raw per-sample JSONL records in 3_main_eval_logs_and_outputs/.
"""
from __future__ import annotations

import json
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
SS_DIR = PKG_ROOT / "3_main_eval_logs_and_outputs" / "screenspot_pro" / "per_sample_merged"
OSG_DIR = PKG_ROOT / "3_main_eval_logs_and_outputs" / "osworld_g" / "per_sample_merged"
OUT_DIR = PKG_ROOT / "4_figures_and_tables" / "outputs"

SMALL_MODELS = [
    ("qwen25vl_3b", "qwen25vl_3b", "Qwen2.5-VL-3B"),
    ("qw2b", "qw2b", "Qwen3-VL-2B"),
    ("guiactor_3b", "guiactor_3b", "GUI-Actor-3B"),
    ("guiaima_3b", "guiaima_3b", "GUI-AIMA-3B"),
    ("maiui2b", "maiui2b", "MAI-UI-2B"),
    ("owl15_2b", "owl15_2b", "GUI-Owl-1.5-2B"),
    ("venus2b", "venus2b", "UI-Venus-1.5-2B"),
    ("fl2b_3m7_last", "fl2b_3m7_last", "FocusLoop-2B (Ours)"),
]

LARGE_MODELS = [
    ("qwen25vl_7b", "qwen25vl_7b", "Qwen2.5-VL-7B"),
    ("qw8b", "qw8b", "Qwen3-VL-8B"),
    ("guiactor_7b", "guiactor_7b", "GUI-Actor-7B"),
    ("uitars15_7b", "uitars15_7b", "UI-TARS-1.5-7B"),
    ("holo2_8b", "holo2_8b", "Holo2-8B"),
    ("maiui8b", "maiui8b", "MAI-UI-8B"),
    ("owl15_8b", "owl15_8b", "GUI-Owl-1.5-8B"),
    ("venus8b", "venus8b", "UI-Venus-1.5-8B"),
    ("kvground8b", "kvground8b", "KV-Ground-8B"),
    ("indeed8b_kvp", "indeed8b_kvp", "Indeed-UI-8B"),
    ("fl8b_3m7_last", "fl8b_3m7_last", "FocusLoop-8B (Ours)"),
]

SS_GROUPS = ["CAD", "Creative", "Dev", "OS", "Office", "Scientific"]
OSG_CATS = ["text_matching", "element_recognition", "layout_understanding", "fine_grained_manipulation"]


def pct(rows: list[dict]) -> float:
    return round(100.0 * sum(r["score"] for r in rows) / len(rows), 1)


def compute_row(ss_tag: str, osg_tag: str, display_name: str) -> dict:
    ss_rows = [json.loads(l) for l in (SS_DIR / f"{ss_tag}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    osg_rows = [json.loads(l) for l in (OSG_DIR / f"{osg_tag}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(ss_rows) == 1581, f"{ss_tag}: {len(ss_rows)}"
    assert len(osg_rows) == 564, f"{osg_tag}: {len(osg_rows)}"
    osg_non_ref = [r for r in osg_rows if r["included_in_table1_510"]]
    assert len(osg_non_ref) == 510

    res = {"model": display_name, "sspro_tag": ss_tag, "osg_tag": osg_tag}
    for g in SS_GROUPS:
        res[f"sspro_{g}"] = pct([r for r in ss_rows if r["group"] == g])
    res["sspro_Text"] = pct([r for r in ss_rows if r["ui_type"] == "text"])
    res["sspro_Icon"] = pct([r for r in ss_rows if r["ui_type"] == "icon"])
    res["sspro_Avg"] = pct(ss_rows)

    for c in OSG_CATS:
        res[f"osg_{c}"] = pct([r for r in osg_non_ref if c in r["categories"]])
    res["osg_Avg"] = pct(osg_non_ref)
    res["sspro_unparsed"] = sum(r["failed_or_unparsed"] for r in ss_rows)
    res["osg_unparsed"] = sum(r["failed_or_unparsed"] for r in osg_non_ref)
    return res


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows = {"small_le_3b": [], "large_7_8b": []}
    md_lines = [
        "# Table 1: Grounding Accuracy (%) on ScreenSpot-Pro (1,581 samples) and OSWorld-G (510 non-refusal samples)",
        "",
        "| Model | CAD | Crea. | Dev | OS | Office | Sci. | Text | Icon | **SS-Pro Avg** | Text | Elem. | Layout | Fine | **OSWorld-G Avg** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        "| *Small Models (<=3B)* | | | | | | | | | | | | | | |",
    ]
    for grp_key, models, banner in [
        ("small_le_3b", SMALL_MODELS, None),
        ("large_7_8b", LARGE_MODELS, "| *7-8B Models* | | | | | | | | | | | | | | |"),
    ]:
        if banner:
            md_lines.append(banner)
        for ss_t, osg_t, name in models:
            r = compute_row(ss_t, osg_t, name)
            all_rows[grp_key].append(r)
            md_lines.append(
                f"| {r['model']} | {r['sspro_CAD']:.1f} | {r['sspro_Creative']:.1f} | {r['sspro_Dev']:.1f} | "
                f"{r['sspro_OS']:.1f} | {r['sspro_Office']:.1f} | {r['sspro_Scientific']:.1f} | "
                f"{r['sspro_Text']:.1f} | {r['sspro_Icon']:.1f} | **{r['sspro_Avg']:.1f}** | "
                f"{r['osg_text_matching']:.1f} | {r['osg_element_recognition']:.1f} | "
                f"{r['osg_layout_understanding']:.1f} | {r['osg_fine_grained_manipulation']:.1f} | **{r['osg_Avg']:.1f}** |"
            )

    (OUT_DIR / "tab1_main_results.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")
    (OUT_DIR / "tab1_main_results.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("Saved Table 1 -> outputs/tab1_main_results.{json,md}")
    for grp in ["small_le_3b", "large_7_8b"]:
        for r in all_rows[grp]:
            if "FocusLoop" in r["model"]:
                print(f"  {r['model']}: SS-Pro Avg={r['sspro_Avg']:.1f}%, OSWorld-G Avg={r['osg_Avg']:.1f}%")


if __name__ == "__main__":
    main()
