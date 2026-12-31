#!/usr/bin/env python3
"""Generate Appendix Table 3 (Training recipes and disclosed GUI data scales of specialized models)
with version-specific source notes.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

# Curated literature metadata. The generator does not evaluate models or fetch references.
# "Undisclosed" means the cited release does not establish a comparable total.
TABLE3_ENTRIES = [
    {
        "model": "UI-TARS-1.5",
        "backbone": "Qwen2.5-VL",
        "stages": "RL confirmed for 1.5 (CPT and SFT in the original family paper)",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Unspecified for 1.5",
        "source_literature": "[Qin et al. (2025), UI-TARS](https://arxiv.org/abs/2501.12326) and [ByteDance Seed, 1.5-7B model card](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B)",
        "source_location": "Qin et al. describe the original UI-TARS family. The 1.5 card describes RL. We do not transfer the original token count or assume the same detailed schedule for 1.5.",
    },
    {
        "model": "Holo2",
        "backbone": "Qwen3-VL",
        "stages": "SFT followed by online GRPO",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Mixed",
        "source_literature": "[H Company, Holo2-8B model card](https://huggingface.co/Hcompany/Holo2-8B)",
        "source_location": "Training Strategy describes a mix of open, synthetic and human-annotated data.",
    },
    {
        "model": "MAI-UI",
        "backbone": "Qwen3-VL",
        "stages": "SFT + RL",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Open and self-collected",
        "source_literature": "[Zhou et al. (2025), MAI-UI Technical Report](https://arxiv.org/html/2512.22047v1)",
        "source_location": "Section 2.2 describes both public datasets and newly collected screenshots.",
    },
    {
        "model": "UI-Venus-1.5",
        "backbone": "Qwen3-VL",
        "stages": "GUI mid-training followed by offline and online RL, then model merging",
        "disclosed_gui_data": "10B GUI mid-training tokens + RL",
        "source_data_public": "Full mixture unspecified",
        "source_literature": "[Venus Team et al. (2026), UI-Venus-1.5 Technical Report](https://arxiv.org/html/2602.09082v2)",
        "source_location": "Section 2. The token count covers mid-training only.",
    },
    {
        "model": "GUI-Owl-1.5",
        "backbone": "Qwen3-VL",
        "stages": "Pre-training, SFT and RL",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Full mixture unspecified",
        "source_literature": "[Xu et al. (2026), Mobile-Agent-v3.5](https://arxiv.org/html/2602.16855v1)",
        "source_location": "Section 2.4 includes world modeling in pre-training.",
    },
    {
        "model": "KV-Ground",
        "backbone": "GUI-Owl-1.5-8B-Instruct",
        "stages": "SFT followed by GRPO",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Unspecified",
        "source_literature": "[Kingsware and Vocaela AI (2026), KV-Ground](https://github.com/vocaela/kv-ground) and [8B model card](https://huggingface.co/vocaela/KV-Ground-8B-BaseGuiOwl1.5-0315)",
        "source_location": "The 8B release describes synthetic high-resolution grounding data and continued post-training.",
    },
    {
        "model": "Indeed-UI",
        "backbone": "GUI-Owl-1.5-8B",
        "stages": "High-resolution GUI grounding post-training",
        "disclosed_gui_data": "Undisclosed",
        "source_data_public": "Unspecified",
        "source_literature": "[IntellgenceIndeed, Indeed-UI-8B model card](https://modelscope.cn/models/IntellgenceIndeed/Indeed-UI-8B)",
        "source_location": "The overview identifies the initialization and training focus. It does not specify the objective or sequence of stages.",
    },
    {
        "model": "GUI-Actor",
        "backbone": "Qwen2.5-VL",
        "stages": "SFT",
        "disclosed_gui_data": "9.6M UI elements (about 1M screenshots)",
        "source_data_public": "Yes",
        "source_literature": "[Wu et al. (2025), GUI-Actor](https://arxiv.org/html/2506.03143v1)",
        "source_location": "Appendix D, Table 7. UI elements and screenshots are different units.",
    },
    {
        "model": "GUI-AIMA",
        "backbone": "Qwen2.5-VL-3B-Instruct",
        "stages": "Full SFT for one epoch",
        "disclosed_gui_data": "509K samples (about 101K screenshots)",
        "source_data_public": "Yes",
        "source_literature": "[Zhou et al. (2026), GUI-AIMA, v4](https://arxiv.org/html/2511.00810v4)",
        "source_location": "Abstract and Training Setup for GUI-AIMA-3B. The sample count rounds to 0.5M.",
    },
    {
        "model": "FocusLoop (Ours)",
        "backbone": "Qwen3-VL",
        "stages": "Head warmup followed by full SFT",
        "disclosed_gui_data": "3,738,876 actions in the expanded Stage 2 dataset (321,837 conversations)",
        "source_data_public": "Yes",
        "source_literature": "Appendix B, Tables 4 and 5",
        "source_location": "See 1_code_and_configs/configs_and_metadata/data_splits_metadata/. Stage 1 contains 1,994,688 actions. The Stage 2 count excludes earlier training, including the extra 2B initialization, and repeated epochs.",
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tab3_appendix_recipes.json").write_text(json.dumps(TABLE3_ENTRIES, indent=2), encoding="utf-8", newline="\n")
    md = [
        "# Appendix Table 3: Training Recipes and Disclosed GUI Data Scales (with Literature Sources)",
        "",
        "Counts use the units reported by each source. Undisclosed means no comparable total is established by that source.",
        "",
        "| Model | Backbone | Training Stages | Disclosed GUI Data Scale | Data availability | Source Literature & Section/Table |",
        "|---|---|---|---|---|---|",
    ]
    for e in TABLE3_ENTRIES:
        md.append(
            f"| {e['model']} | {e['backbone']} | {e['stages']} | {e['disclosed_gui_data']} | "
            f"{e['source_data_public']} | {e['source_literature']} — {e['source_location']} |"
        )
    (OUT_DIR / "tab3_appendix_recipes.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print("Saved Table 3 -> outputs/tab3_appendix_recipes.{json,md}")


if __name__ == "__main__":
    main()
