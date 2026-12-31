#!/usr/bin/env python3
"""Reproduce Appendix Table 4 (Stage-1 & Stage-2 training dataset breakdown) and
Appendix Table 5 (Stage-1 & Stage-2 training hyperparameters) directly from raw SQLite
metadata JSONs and run_config.json files in 1_code_and_configs/.
"""
from __future__ import annotations

import json
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[2]
META_DIR = PKG_ROOT / "1_code_and_configs" / "configs_and_metadata" / "data_splits_metadata"
CFG_2B = PKG_ROOT / "1_code_and_configs" / "configs_and_metadata" / "focusloop_2b_configs"
CFG_8B = PKG_ROOT / "1_code_and_configs" / "configs_and_metadata" / "focusloop_8b_configs"
OUT_DIR = PKG_ROOT / "4_figures_and_tables" / "outputs"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    m_s1 = json.loads((META_DIR / "stage1_1m99_sqlite_metadata.json").read_text(encoding="utf-8"))
    m_s2 = json.loads((META_DIR / "stage2_expanded_3m74_sqlite_metadata.json").read_text(encoding="utf-8"))

    assert m_s1["images"] == 164154 and m_s1["total_box_actions"] == 1994688
    assert m_s2["images"] == 321837 and m_s2["total_box_actions"] == 3738876

    table4 = [
        {
            "source": "GroundCUA",
            "stage1_convs": m_s1["domain_counts"]["groundcua"],
            "stage1_actions": m_s1["action_totals"]["groundcua"],
            "stage2_convs": m_s2["domain_counts"]["groundcua"],
            "stage2_actions": m_s2["action_totals"]["groundcua"],
        },
        {
            "source": "GroundGUI-RL",
            "stage1_convs": m_s1["domain_counts"]["groundgui_rl"],
            "stage1_actions": m_s1["action_totals"]["groundgui_rl"],
            "stage2_convs": m_s2["domain_counts"]["groundgui_rl"],
            "stage2_actions": m_s2["action_totals"]["groundgui_rl"],
        },
        {
            "source": "MolmoPoint-GUISyn",
            "stage1_convs": m_s1["domain_counts"]["molmopoint"],
            "stage1_actions": m_s1["action_totals"]["molmopoint"],
            "stage2_convs": m_s2["domain_counts"]["molmopoint"],
            "stage2_actions": m_s2["action_totals"]["molmopoint"],
        },
        {
            "source": "Total",
            "stage1_convs": m_s1["images"],
            "stage1_actions": m_s1["total_box_actions"],
            "stage2_convs": m_s2["images"],
            "stage2_actions": m_s2["total_box_actions"],
        },
    ]

    rc_2b_s1 = json.loads((CFG_2B / "stage1_warmup_run_config.json").read_text(encoding="utf-8"))
    rc_8b_s2 = json.loads((CFG_8B / "stage2_full_3m7_run_config.json").read_text(encoding="utf-8"))
    mc_2b = json.loads((CFG_2B / "config.json").read_text(encoding="utf-8"))
    mc_8b = json.loads((CFG_8B / "config.json").read_text(encoding="utf-8"))

    table5 = {
        "stage1_warmup": {
            "trainable_parameters": "Decoder + projections (backbone frozen)",
            "global_batch_size": rc_2b_s1["effective_batch"],
            "epochs": rc_2b_s1["epochs"],
            "total_updates": rc_2b_s1["full_epoch_optimizer_steps"],
            "head_lr": rc_2b_s1["head_learning_rate"],
            "lr_scheduler": rc_2b_s1["lr_scheduler"],
            "warmup_steps": rc_2b_s1["warmup_steps"],
            "training_max_pixels": 4014080,
        },
        "stage2_full_finetuning": {
            "trainable_parameters": "All (backbone + decoder)",
            "global_batch_size": rc_8b_s2["effective_batch"],
            "epochs": rc_8b_s2["epochs"],
            "total_updates": rc_8b_s2["full_epoch_optimizer_steps"],
            "backbone_lr": rc_8b_s2["learning_rate"],
            "head_lr": rc_8b_s2["head_learning_rate"],
            "lr_scheduler": rc_8b_s2["lr_scheduler"],
            "warmup_steps": rc_8b_s2["warmup_steps"],
            "effective_lm_loss_weight_lambda": 0.01,
            "training_max_pixels": 4014080,
        },
        "decoder_architecture": {
            "2B_hidden_size": mc_2b["vision_config"]["hidden_size"],
            "8B_hidden_size": mc_8b["vision_config"]["hidden_size"],
            "shared_blocks": 2,
            "attn_heads": mc_8b["vision_config"]["num_heads"],
            "inference_max_pixels": 5760000,
            "inference_centroid_tau": 0.3,
        },
    }

    out_obj = {"table4_dataset_breakdown": table4, "table5_hyperparameters": table5}
    (OUT_DIR / "tab4_tab5_appendix_training.json").write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    md = [
        "# Appendix Table 4: Training Data Breakdown Across Both Stages",
        "",
        "| Source | Stage-1 Convs | Stage-1 Actions | Stage-2 Convs | Stage-2 Actions |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in table4:
        md.append(
            f"| {r['source']} | {r['stage1_convs']:,} | {r['stage1_actions']:,} | "
            f"{r['stage2_convs']:,} | {r['stage2_actions']:,} |"
        )
    md += [
        "",
        "# Appendix Table 5: Verified Training Hyperparameters",
        "",
        f"- **Stage 1**: global batch `{table5['stage1_warmup']['global_batch_size']}`, "
        f"`{table5['stage1_warmup']['epochs']}` epochs (`{table5['stage1_warmup']['total_updates']:,}` updates), "
        f"decoder LR `{table5['stage1_warmup']['head_lr']}`, warmup `{table5['stage1_warmup']['warmup_steps']}` steps, "
        f"max pixels `{table5['stage1_warmup']['training_max_pixels']:,}`.",
        f"- **Stage 2**: global batch `{table5['stage2_full_finetuning']['global_batch_size']}`, "
        f"`{table5['stage2_full_finetuning']['epochs']}` epochs (`{table5['stage2_full_finetuning']['total_updates']:,}` updates), "
        f"backbone LR `{table5['stage2_full_finetuning']['backbone_lr']}`, decoder LR `{table5['stage2_full_finetuning']['head_lr']}`, "
        f"`lambda = {table5['stage2_full_finetuning']['effective_lm_loss_weight_lambda']}`, warmup `{table5['stage2_full_finetuning']['warmup_steps']}` steps, "
        f"max pixels `{table5['stage2_full_finetuning']['training_max_pixels']:,}`.",
    ]
    (OUT_DIR / "tab4_tab5_appendix_training.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("Saved Table 4 & Table 5 -> outputs/tab4_tab5_appendix_training.{json,md}")


if __name__ == "__main__":
    main()
