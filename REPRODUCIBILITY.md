# FocusLoop: Coordinate-Free GUI Grounding with a Looped Coarse-to-Fine Decoder — Reproducibility Package

This guide indexes the full v4 archive. The [source repository](README.md) contains the code and configurations. The logs, per-example outputs, benchmark annotations and artwork referenced here are separate inputs and are omitted from the Git checkout.

> **FocusLoop: Coordinate-Free GUI Grounding with a Looped Coarse-to-Fine Decoder** (12 pages, Main Paper + Appendix A–B)

---

## Rebuild figures and tables from the supplied records

From the root of this extracted archive (`FocusLoop_ACL_Reproducibility_Package/`), install standard Python plotting dependencies (`pip install numpy matplotlib pillow`) and run:

```bash
python verify_all_figures_and_tables.py
```

The command regenerates Figures 1–7, Tables 1–5 and the aspect-ratio analysis in `4_figures_and_tables/outputs/`. It overwrites derived files in that directory. It uses saved records, summaries, artwork and curated literature entries. Training and fresh model inference require additional resources (Section 5).

---

## 1. Main Experiments Identification (`主实验说明`)

FocusLoop-2B and FocusLoop-8B use Qwen3-VL-Instruct backbones. The two main supervised stages use GroundCUA, GroundGUI-RL and MolmoPoint-GUISyn. The 2B model also uses a head and token embeddings trained for 89,451 updates on the GUI-Actor mixture before Stage 1. The 8B run expanded its Stage 2 dataset after step 4,000. The dataset sizes below describe the manifests, not cumulative training exposure.

| Main Model | Base Backbone | Stage-1 Head Warmup (`1.99M` actions, `15,390` steps) | Stage-2 Full Fine-Tuning (`3.74M` actions, `15,087` steps) | ScreenSpot-Pro (`1,581` samples) | OSWorld-G (`510` positive samples) | ScreenSpot-Pro mean `model_s` (last checkpoint) |
|---|---|---|---|---:|---:|---:|
| **`FocusLoop-2B`** | `Qwen/Qwen3-VL-2B-Instruct` (`30.4M` decoder params) | `2_main_training_logs/FocusLoop-2B/stage1_warmup_metrics.jsonl` | `2_main_training_logs/FocusLoop-2B/stage2_full_3m7_metrics.jsonl` | **`66.1%`** (`1,045 / 1,581`) | **`70.2%`** (`358 / 510`) | 0.3596 s/click (2.78 clicks/s) |
| **`FocusLoop-8B`** | `Qwen/Qwen3-VL-8B-Instruct` (`41.3M` decoder params) | `2_main_training_logs/FocusLoop-8B/stage1_warmup_curve.csv` & `stage1_periodic_evals.json` | `2_main_training_logs/FocusLoop-8B/stage2_full_3m7_metrics.jsonl` | **`70.7%`** (`1,118 / 1,581`) | **`76.3%`** (`389 / 510`) | 0.9410 s/click (1.06 clicks/s) |

Table 1 uses deterministic point-in-box or point-in-polygon scoring for visible targets. The model adapters differ in image resizing, prompts, decoding limits and output parsing. FocusLoop reads a pre-inserted `<action_query>` in one forward pass. Table 2 uses separate task-specific evaluators. The reported model times exclude `prep_s`. See Section 3 for the timing runs used in Figures 1 and 3.

---

## 2. Archive Directory Overview (Checklist Mapping)

1. **`1_code_and_configs/` (`实验代码及配置`)**
   - `training/source/` contains model code (`modeling_joint_query.py`, `modeling_gui_actor.py`), the collator (`official_conversation_data.py`), the loss policy (`training_policy.py`), and single-node training and data entry points (`train_highres_ddp16.py`, `build_highres_sqlite.py`).
   - `training/scripts/`: 16-GPU multi-node Stage-2 training launcher (`train_highres_ddp16_multinode.py`, `run_scale3m_b64_n52.sh`), 3.74M SQLite builders (`build_highres_3m_text_sqlite.py`, `build_append_3m9_sqlite.py`), and periodic evaluator (`periodic_screenspot_pro_patched.py`).
   - `training/source_qkv_tap/`: Layer-$L$ `<act>` query-source ablation tap implementation (`Q`, `K`, `V`, `V_attn`, `Hidden State` for `Figure 7` and `Table 2`).
   - `training/scaling_1m_sft/`: Controlled 1M constant-LR SFT scaling codebase (`Figure 5`).
   - `evaluation/`: Unified 19-model evaluation harness (`bl_eval.py`, `bl_adapters.py`, `bl_prompts.py`, `bl_pointer_ref.py`, `bl_agg.py`, `bl_prefill_decode.py`, `osg_prep.py`, `osg_agg.py`, `eval_fig4_unified_lambda0.py`, `eval_focus_window_ablation.py`, `run_gen_eval_8b_t07.py`, `run_mm_eval_8b_t07.py`, `eval_digit_bias_300.py`).
   - `configs_and_metadata/`:
     - `PROMPTS_AND_DATA_SPLITS.md` and `model_versions_and_prompts.json` document model identifiers, prompts and split conventions. See `evaluation/bl_adapters.py` and `bl_prompts.py` for the implemented inputs. Release identifiers alone do not verify the loaded checkpoint.
     - `data_splits_metadata/`: Raw SQLite build manifests (`stage1_1m99_sqlite_metadata.json`, `stage2_initial_3m00_sqlite_metadata.json`, `stage2_expanded_3m74_sqlite_metadata.json`).
     - `focusloop_2b_configs/` and `focusloop_8b_configs/` include model, processor and tokenizer configurations, chat templates, checkpoint metadata and `stage2_full_3m7_run_config.json`. Only the 2B directory includes `stage1_warmup_run_config.json`.
2. **`2_main_training_logs/` (`主实验训练日志`)**
   - `FocusLoop-2B/`: `stage1_warmup_metrics.jsonl`, `stage2_full_3m7_metrics.jsonl`, `stage2_dashboard_stream.jsonl`, `stage2_best_score.json`.
   - `FocusLoop-8B/`: `stage1_warmup_curve.csv` (KL from step 2,001) & `stage1_periodic_evals.json`, `stage2_full_3m7_metrics.jsonl`, `stage2_full_2m_metrics.jsonl` (2M Stage-2 run used in `Figure 7`), `stage2_best_score.json`.
3. **`3_main_eval_logs_and_outputs/` (`主实验推理日志、原始输出及评测结果`)**
   - `screenspot_pro/`:
     - `per_sample_merged/<model_tag>.jsonl` contains 1,581 examples per tag. Both benchmarks include the 19 Table 1 tags, `holo2_4b` and two additional short tags, `fl2b` and `fl8b`. For Table 1 use `fl2b_3m7_last` and `fl8b_3m7_last`. Each row includes the target, output, point, score, parse status and timing.
     - `raw_shards/*_s[0-7].jsonl` contains eight evaluation shards per tag. A failed parse may yield a fallback point. The score follows the recorded point, and the merged status flags do not establish process-level retry or timeout counts.
     - `annotations_reference.json` & `summary.json`: Complete ground-truth annotations and aggregated metrics.
   - `osworld_g/`:
     - `per_sample_merged/<model_tag>.jsonl`: Self-contained `564`-line JSONL per model (`510` positive non-refusal samples reported in `Table 1` flagged with `"included_in_table1_510": true`, plus all `54` refusal samples preserved). Each record contains `sample_id`, `index`, `box_type`, `categories`, `instruction`, `gt_coordinates`, `raw_output`, `pred_point_norm`, `score`, `parsed`, `failed_or_unparsed`, `timed_out`, and `latency_s`.
     - `raw_shards/*_s[0-7].jsonl` covers 1,128 original and refined examples per tag. Select the original split before applying the 510-example mask. `annotations_reference.json` and `summary.json` provide annotations and aggregates. Some category summaries include refusals.
4. **`4_figures_and_tables/` (`全部实验图表的原始结果及生成代码`)**
   - `raw_data/`: Records and summaries for ablation, analysis, and general-capability benchmark (`fig1_fig3_latency_pd/`, `fig4_loop2_ablation/`, `fig5_scaling_1m_sft/`, `fig6_digit_bias_300/`, `fig7_query_source_curves/`, `tab2_general_capability/`).
   - `scripts/`: Standalone Python scripts reproducing `Figure 1`–`Figure 7`, `Table 1`–`Table 5`, and Page 9 `Limitation`.
   - `outputs/`: Generated PDFs, PNGs, JSONs, and Markdown tables.

---

## 3. Figure-by-Figure and Table-by-Table Index (`按图表编号索引`)

All commands below are executed from the archive root (`FocusLoop_ACL_Reproducibility_Package/`).

### Main Paper Figures (`Figure 1` – `Figure 7`)

| Paper ID | Description | Raw Data Files | Generation / Aggregation Script | Exact Run Command |
|---|---|---|---|---|
| **`Figure 1`** (Page 1) | Illustrations (a–b) and an accuracy–throughput plot (c) with 18 points. Figures 1 and 3 use timings from the short tags `fl2b` and `fl8b` (0.3609 and 0.9340 s). The plot pairs these times with last-checkpoint accuracy. See Section 1 for timings from the matching last-checkpoint shards. | `3_main_eval_logs_and_outputs/screenspot_pro/summary.json` and the corresponding `raw_shards/` and `per_sample_merged/` records. Check the tag before joining scores to times. | `4_figures_and_tables/scripts/fig1_teaser.py` | `python 4_figures_and_tables/scripts/fig1_teaser.py` |
| **`Figure 2`** (Page 3) | Architecture overview of `FocusLoop` (Vision Encoder pre-merge `16×16` patches & merged `32×32` coarse tokens, `<act>` hidden state, Loop-1 global scoring & Loop-2 focused scoring). | Visual assets: `4_figures_and_tables/scripts/fig2_architecture/component.png`, `qwen3vl_logo.png` | `4_figures_and_tables/scripts/fig2_architecture/render_main.py` | `python 4_figures_and_tables/scripts/fig2_architecture/render_main.py` |
| **`Figure 3`** (Page 6) | Latency for four smaller and five larger models. Total latency and bootstrap intervals use 1,581 examples per model. Phase proportions use a separate 396-example profile (stride 4). The speedups compare FocusLoop with the next fastest model plotted in each group, UI-Venus-1.5-2B and UI-TARS-1.5-7B. | `3_main_eval_logs_and_outputs/screenspot_pro/summary.json`, `3_main_eval_logs_and_outputs/screenspot_pro/raw_shards/*_s[0-7].jsonl`, `4_figures_and_tables/raw_data/fig1_fig3_latency_pd/summary_pd.json` | `4_figures_and_tables/scripts/fig3_efficiency_bar.py` (profiling harness: `1_code_and_configs/evaluation/bl_prefill_decode.py`) | `python 4_figures_and_tables/scripts/fig3_efficiency_bar.py` |
| **`Figure 4`** (Page 6) | Loop-2 ablation with zero coarse prior at evaluation. Accuracy uses 1,581 examples. Single-GPU timing sums the recorded phases for 100 examples. The plotting script also supports `--ckpt 2m`. | `4_figures_and_tables/raw_data/fig4_loop2_ablation/unified_lambda0/`, including `fig4_bundle/3m7_last_shards/shard_*.jsonl` and `lat_dl/latency_1gpu_lambda0_3m7_last.json`. | `4_figures_and_tables/scripts/fig4_ablation_loop2.py` and the accuracy evaluator `1_code_and_configs/evaluation/eval_fig4_unified_lambda0.py` | `python 4_figures_and_tables/scripts/fig4_ablation_loop2.py` |
| **`Figure 5`** (Page 7) | 1,000,004 additional actions over 2,572 updates. FocusLoop starts from a warmed-up head and uses localization loss. Coordinate SFT starts from Qwen3-VL. The backbone LR is 3e-6 after warmup, and the FocusLoop head LR is 1.5e-5. The curves compare additional training budgets. | Raw training curves: `4_figures_and_tables/raw_data/fig5_scaling_1m_sft/FocusLoop-8B-1M-Constant-NoLM/metrics.jsonl`, `CoordSFT-8B-1M-Constant/metrics.jsonl`; milestone evals & per-sample predictions: `4_figures_and_tables/raw_data/fig5_scaling_1m_sft/*/screenspot_pro/step_*/` & `scaling_1m_constant_summary.json` | `4_figures_and_tables/scripts/fig5_scaling_sft_constant.py` (training code: `1_code_and_configs/training/scaling_1m_sft/`) | `python 4_figures_and_tables/scripts/fig5_scaling_sft_constant.py` |
| **`Figure 6`** (Page 7) | Predicted ones-digit frequency for `300` preselected ScreenSpot-Pro scenes shifted over `140` consecutive `1`-px steps (`x* ∈ [181, 320]`, `42,000` inputs/model): `Holo2-8B` (`mean absolute deviation = 8.9%`), `Qwen3-VL-8B` (`7.3%`), `Indeed-UI-8B` (`2.4%`), `FocusLoop-8B` (`0.4%`). | 39 raw `.npz` tensor shards + summary in `4_figures_and_tables/raw_data/fig6_digit_bias_300/` | `4_figures_and_tables/scripts/fig6_digit_bias.py` (inference harness: `1_code_and_configs/evaluation/eval_digit_bias_300.py`) | `python 4_figures_and_tables/scripts/fig6_digit_bias.py` |
| **`Figure 7`** (Page 8) | Query-source ablation on the separate 2M run. Curves use 2,000-step intervals and the final step (15,390). The plotting script supplies the hidden-state starting point (53.76%) as a constant. It exports both panel orders. | Raw training & periodic eval logs: `4_figures_and_tables/raw_data/fig7_query_source_curves/{n4_Full.txt, n0k_Full.txt, n6_Full.txt, n7_Full.txt, baseline8b_full_metrics.jsonl, n4_Warmup.txt, n0k_Warmup.txt, n6_Warmup.txt, n7_Warmup.txt}` | `4_figures_and_tables/scripts/fig7_ablation_query_source.py` (tap training code: `1_code_and_configs/training/source_qkv_tap/`) | `python 4_figures_and_tables/scripts/fig7_ablation_query_source.py` |

### Main Paper & Appendix Tables (`Table 1` – `Table 5`) + Quantitative Text Analysis

| Paper ID | Description | Raw Data Files | Generation / Aggregation Script | Exact Run Command |
|---|---|---|---|---|
| **`Table 1`** (Page 5) | Main grounding accuracy (%) on **ScreenSpot-Pro** (`1,581` samples: `CAD, Crea., Dev, OS, Office, Sci., Text, Icon, Avg`) and **OSWorld-G** (`510` non-refusal samples: `Text, Elem., Layout, Fine, Avg`) across 8 `≤3B` and 11 `7–8B` models. | `3_main_eval_logs_and_outputs/screenspot_pro/per_sample_merged/*.jsonl` (19 models × `1,581` samples) & `3_main_eval_logs_and_outputs/osworld_g/per_sample_merged/*.jsonl` (19 models × `564` samples) | `4_figures_and_tables/scripts/tab1_main_results.py` (harnesses: `1_code_and_configs/evaluation/bl_eval.py`, `bl_agg.py`, `osg_agg.py`) | `python 4_figures_and_tables/scripts/tab1_main_results.py` |
| **`Table 2`** (Page 7) | General capability evaluation (%) at `temperature=0.7` on `MATH-500` (`500`), `MMLU-Pro` (`12,032`), `MMMU` (`900`), and `MMStar` (`1,500`) across 8 `Qwen3-VL-8B`-based models (`Qwen3-VL-8B`, `GUI-Owl-1.5-8B`, `Indeed-UI-8B`, `FocusLoop-8B` with `Q, K, V, V_attn, h_act`). | All **32** per-sample raw output archives (`4_figures_and_tables/raw_data/tab2_general_capability/per_sample_jsonl_gz/*.jsonl.gz`) + all **32** summary JSONs (`summaries/*_summary.json`) | `4_figures_and_tables/scripts/tab2_general_capability.py` (harnesses: `1_code_and_configs/evaluation/run_gen_eval_8b_t07.py`, `run_mm_eval_8b_t07.py`) | `python 4_figures_and_tables/scripts/tab2_general_capability.py` |
| **`Table 3`** (Appendix A, Page 11) | Training recipes and data scales from the sources in Section 4. The generator stores curated metadata and does not query the web. | Cited technical reports & model cards (full bibliographic mapping in Section 4 below) | `4_figures_and_tables/scripts/tab3_appendix_recipes.py` | `python 4_figures_and_tables/scripts/tab3_appendix_recipes.py` |
| **`Table 4`** (Appendix B, Page 11) | Exact Stage-1 (`164,154` convs / `1,994,688` actions) and Stage-2 (`321,837` convs / `3,738,876` actions) open-source training dataset breakdown across `GroundCUA`, `GroundGUI-RL`, and `MolmoPoint-GUISyn`. | `1_code_and_configs/configs_and_metadata/data_splits_metadata/{stage1_1m99_sqlite_metadata.json, stage2_expanded_3m74_sqlite_metadata.json}` | `4_figures_and_tables/scripts/tab4_tab5_appendix_training.py` | `python 4_figures_and_tables/scripts/tab4_tab5_appendix_training.py` |
| **`Table 5`** (Appendix B, Page 12) | Training settings. The legacy Table 5 generator contains fixed values. For LM loss use 0 in warmup and 1 during full training. The training pixel cap is 5,720,064. The 8B Stage 2 schedule changes after step 4,000. See the run configurations and Appendix B. | `1_code_and_configs/configs_and_metadata/focusloop_2b_configs/*.json` & `focusloop_8b_configs/*.json` | `4_figures_and_tables/scripts/tab4_tab5_appendix_training.py` | `python 4_figures_and_tables/scripts/tab4_tab5_appendix_training.py` |
| **`Limitation`** (Page 9, Sec. 6) | Aspect-ratio stratified ScreenSpot-Pro Text accuracy gap between `FocusLoop-8B` and `Indeed-UI-8B`: `1.4 pp` (`78.31%` vs. `79.72%`, `n=498`) for `W/H < 4` vs. `8.1 pp` (`80.38%` vs. `88.52%`, `n=479`) for `W/H >= 4`. | `3_main_eval_logs_and_outputs/screenspot_pro/per_sample_merged/{fl8b_3m7_last.jsonl, indeed8b_kvp.jsonl}` | `4_figures_and_tables/scripts/sec_limitation_aspect_ratio.py` | `python 4_figures_and_tables/scripts/sec_limitation_aspect_ratio.py` |

---

## 4. Baseline sources for Appendix A, Table 3

Tables 1 and 2 use local evaluation records. Table 3 summarizes published training information. `4_figures_and_tables/scripts/tab3_appendix_recipes.py` stores the source notes and writes both the Markdown and JSON tables.

Counts below use each source's units. `Undisclosed` indicates that the cited release does not establish a comparable total. It makes no assumption about whether every example is proprietary. We cite the original UI-TARS paper for the model family and use the 1.5 release for version-specific details.

| Model | Initialization | Training | Disclosed scale | Primary source and scope |
|---|---|---|---|---|
| UI-TARS-1.5 | Qwen2.5-VL | RL confirmed for 1.5 (CPT and SFT in the original family paper) | Undisclosed | [Qin et al. (2025), UI-TARS](https://arxiv.org/abs/2501.12326) and [ByteDance Seed, 1.5-7B model card](https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B). Qin et al. describe the original UI-TARS family. The 1.5 card describes RL. We do not transfer the original token count or assume the same detailed schedule for 1.5. |
| Holo2 | Qwen3-VL | SFT followed by online GRPO | Undisclosed | [H Company, Holo2-8B model card](https://huggingface.co/Hcompany/Holo2-8B). Training Strategy describes a mix of open, synthetic and human-annotated data. |
| MAI-UI | Qwen3-VL | SFT + RL | Undisclosed | [Zhou et al. (2025), MAI-UI Technical Report](https://arxiv.org/html/2512.22047v1). Section 2.2 describes both public datasets and newly collected screenshots. |
| UI-Venus-1.5 | Qwen3-VL | GUI mid-training followed by offline and online RL, then model merging | 10B GUI mid-training tokens + RL | [Venus Team et al. (2026), UI-Venus-1.5 Technical Report](https://arxiv.org/html/2602.09082v2). Section 2. The token count covers mid-training only. |
| GUI-Owl-1.5 | Qwen3-VL | Pre-training, SFT and RL | Undisclosed | [Xu et al. (2026), Mobile-Agent-v3.5](https://arxiv.org/html/2602.16855v1). Section 2.4 includes world modeling in pre-training. |
| KV-Ground | GUI-Owl-1.5-8B-Instruct | SFT followed by GRPO | Undisclosed | [Kingsware and Vocaela AI (2026), KV-Ground](https://github.com/vocaela/kv-ground) and [8B model card](https://huggingface.co/vocaela/KV-Ground-8B-BaseGuiOwl1.5-0315). The 8B release describes synthetic high-resolution grounding data and continued post-training. |
| Indeed-UI | GUI-Owl-1.5-8B | High-resolution GUI grounding post-training | Undisclosed | [IntellgenceIndeed, Indeed-UI-8B model card](https://modelscope.cn/models/IntellgenceIndeed/Indeed-UI-8B). The overview identifies the initialization and training focus. It does not specify the objective or sequence of stages. |
| GUI-Actor | Qwen2.5-VL | SFT | 9.6M UI elements (about 1M screenshots) | [Wu et al. (2025), GUI-Actor](https://arxiv.org/html/2506.03143v1). Appendix D, Table 7. UI elements and screenshots are different units. |
| GUI-AIMA | Qwen2.5-VL-3B-Instruct | Full SFT for one epoch | 509K samples (about 101K screenshots) | [Zhou et al. (2026), GUI-AIMA, v4](https://arxiv.org/html/2511.00810v4). Abstract and Training Setup for GUI-AIMA-3B. The sample count rounds to 0.5M. |
| FocusLoop (Ours) | Qwen3-VL | Head warmup followed by full SFT | 3,738,876 actions in the expanded Stage 2 dataset (321,837 conversations) | Appendix B, Tables 4 and 5. See 1_code_and_configs/configs_and_metadata/data_splits_metadata/. Stage 1 contains 1,994,688 actions. The Stage 2 count excludes earlier training, including the extra 2B initialization, and repeated epochs. |

---

## 5. Training and evaluation entry points

The command at the top of this README rebuilds the exhibits using only the supplied records and plotting dependencies. The following Linux examples describe the interfaces for fresh runs. They require local checkpoints, datasets, system-specific path changes and a compatible GPU environment. See `requirements.txt` for runtime dependencies. Run from the package root with a new output directory for each experiment.

### Training

The single-node entry point expects a local model directory and a prepared data directory containing `COMPLETE`, `metadata.json` and `train.sqlite`. The `source_root` in the metadata must resolve to the original image archives. Set `LOCAL_INIT`, `SQLITE_ROOT` and `OUT` to the prepared model, training data and output paths.

```bash
torchrun --nproc_per_node=8 1_code_and_configs/training/source/train_highres_ddp16.py \
  --stage warmup --model "$LOCAL_INIT" --data "$SQLITE_ROOT" \
  --output "$OUT" --swanlab-exp-name fl8b-warmup \
  --effective-batch 32 --epochs 3 --lr 5e-5
```

For the published 16-GPU configuration, consult `training/scripts/train_highres_ddp16_multinode.py` under `1_code_and_configs/` and the matching run configurations in Section 2. The builders and launcher contain cluster-specific paths. Configure the cluster paths first. The bundled collator supports only the default resizing mode used by both final run configurations. The 8B run resumed at step 4,000 with an expanded database.

### Grounding

The evaluator expects `/tmp/bl/sspro/annotations/all.json` and `/tmp/bl/sspro/images/`, plus `/tmp/bl/osg/rows.json` and `/tmp/bl/osg/images/`. The adapter and decoder use the sibling `training/source` directory. Set `CKPT` to the local 8B last checkpoint and `OUT` to a fresh output directory. The loop runs the eight partitions in sequence. A partial output file may cause existing indices to be skipped.

```bash
E=1_code_and_configs/evaluation
for bench in sspro osg; do
  mkdir -p "$OUT/$bench"
  for i in 0 1 2 3 4 5 6 7; do
    python "$E/bl_eval.py" --adapter focusloop --ckpt "$CKPT" \
      --bench "$bench" --shard "$i" --nshards 8 \
      --out "$OUT/$bench/fl8b_3m7_last_s$i.jsonl"
  done
done
```

### Figure 4 and general capabilities

The Figure 4 accuracy evaluator accepts `eval` and `summarize`. The 100-example single-GPU timing observations are supplied separately in `lat_dl/`. The evaluator has no latency mode.

```bash
E=1_code_and_configs/evaluation
mkdir -p "$OUT/fig4"
for i in 0 1 2 3 4 5 6 7; do
  python "$E/eval_fig4_unified_lambda0.py" --mode eval --checkpoint "$CKPT" \
    --data-root /tmp/bl/sspro --shard "$i" --nshards 8 --out "$OUT/fig4/shard_$i.jsonl"
done
python "$E/eval_fig4_unified_lambda0.py" --mode summarize \
  --checkpoint "$CKPT" --out "$OUT/fig4"
```

For Table 2, supply `$MODELS/fl8b_hidden` and the datasets `math500`, `mmlu_pro`, `mmstar` and `mmmu_val` under `$DATA`. Set `FOCUSLOOP_PROC_PATH` to the local multimodal processor directory. The Q and K runs use `run_gen_eval_qk_sharded.py` and `run_mm_eval_qk_sharded.py`.

```bash
E=1_code_and_configs/evaluation
python "$E/run_gen_eval_8b_t07.py" --models fl8b_hidden --model-root "$MODELS" \
  --data-root "$DATA" --out-dir "$OUT/text" --gpus 8
python "$E/run_mm_eval_8b_t07.py" --models fl8b_hidden --model-root "$MODELS" \
  --data-root "$DATA" --out-dir "$OUT/mm" --gpus 8
```
