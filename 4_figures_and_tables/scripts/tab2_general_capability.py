#!/usr/bin/env python3
"""Reproduce Table 2 (General Capability Evaluation at temperature=0.7 across MATH-500,
MMLU-Pro, MMMU, and MMStar) from per-sample .jsonl.gz logs and summary JSONs.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

SEC4 = Path(__file__).resolve().parents[1]
RAW_TAB2 = SEC4 / "raw_data" / "tab2_general_capability"
OUT_DIR = SEC4 / "outputs"

MODELS = [
    ("qwen3_vl_8b", "Qwen3-VL-8B (Base)"),
    ("gui_owl_8b", "GUI-Owl-1.5-8B"),
    ("indeed_ui_8b", "Indeed-UI-8B"),
    ("fl8b_q", "FocusLoop-8B (Q)"),
    ("fl8b_k", "FocusLoop-8B (K)"),
    ("fl8b_vproj", "FocusLoop-8B (V)"),
    ("fl8b_vattn", "FocusLoop-8B (V_attn)"),
    ("fl8b_hidden", "FocusLoop-8B (h_act, Ours)"),
]

BENCHES = [
    ("math500", "MATH-500", 500),
    ("mmlu_pro", "MMLU-Pro", 12032),
    ("mmmu", "MMMU", 900),
    ("mmstar", "MMStar", 1500),
]


def load_acc_from_gz(gz_path: Path, expected_n: int) -> float:
    hits = 0
    total = 0
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                h = r.get("correct", r.get("hit", 0))
                hits += int(bool(h))
                total += 1
    assert total == expected_n, f"{gz_path.name}: expected {expected_n}, got {total}"
    return 100.0 * hits / total


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    base_scores = {}

    for m_key, m_name in MODELS:
        entry = {"key": m_key, "model": m_name}
        vals = []
        for b_key, _, exp_n in BENCHES:
            sum_p = RAW_TAB2 / "summaries" / f"{m_key}_{b_key}_summary.json"
            gz_p = RAW_TAB2 / "per_sample_jsonl_gz" / f"{m_key}_{b_key}.jsonl.gz"
            sum_obj = json.loads(sum_p.read_text(encoding="utf-8"))
            s_acc = float(sum_obj.get("acc", sum_obj.get("accuracy")))
            gz_acc = load_acc_from_gz(gz_p, exp_n)
            assert abs(s_acc - gz_acc) < 0.05, f"Mismatch {m_key}_{b_key}: {s_acc} vs {gz_acc}"
            entry[b_key] = round(s_acc, 1)
            vals.append(s_acc)
        # Note: Paper Table 2 Avg is the mean of the 4 rounded 1-decimal columns (matching LaTeX table)
        entry["avg"] = round(sum(entry[b[0]] for b in BENCHES) / 4.0, 1)
        if m_key == "qwen3_vl_8b":
            base_scores = dict(entry)
        else:
            for b_key, _, _ in BENCHES:
                entry[f"{b_key}_delta"] = round(entry[b_key] - base_scores[b_key], 1)
            entry["avg_delta"] = round(entry["avg"] - base_scores["avg"], 1)
        rows.append(entry)

    md = [
        "# Table 2: General Capability Evaluation (%) at temperature=0.7",
        "",
        "| Model | MATH-500 | MMLU-Pro | MMMU | MMStar | **Avg** |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["key"] == "qwen3_vl_8b":
            md.append(
                f"| {r['model']} | {r['math500']:.1f} | {r['mmlu_pro']:.1f} | "
                f"{r['mmmu']:.1f} | {r['mmstar']:.1f} | **{r['avg']:.1f}** |"
            )
        else:
            fmt = lambda k: f"{r[k]:.1f} ({r[k + '_delta']:+.1f})"
            md.append(
                f"| {r['model']} | {fmt('math500')} | {fmt('mmlu_pro')} | "
                f"{fmt('mmmu')} | {fmt('mmstar')} | **{r['avg']:.1f} ({r['avg_delta']:+.1f})** |"
            )

    (OUT_DIR / "tab2_general_capability.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (OUT_DIR / "tab2_general_capability.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved Table 2 (verified 32/32 per-sample .jsonl.gz files) -> outputs/tab2_general_capability.{json,md}")


if __name__ == "__main__":
    main()
