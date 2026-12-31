# FocusLoop

**FocusLoop: Coordinate-Free GUI Grounding with a Looped Coarse-to-Fine Decoder**

Given a screenshot and an instruction, FocusLoop predicts where to click in a single forward pass. It uses the hidden state of a preset `<action_query>` token to score a coarse grid over the entire screen. The same decoder then examines fine-grained visual features in the selected region and its neighboring cells to refine the click location.

This repository contains the training and evaluation code, model configurations, and scripts for the paper's figures and tables. You will need to supply model checkpoints and datasets separately.

## Code guide

| Task | Entry points |
| --- | --- |
| Inspect the model and shared decoder | [Model implementation](1_code_and_configs/training/source/modeling_joint_query.py) |
| Prepare data and train | [Training code](1_code_and_configs/training/source/) · [Data preparation and distributed training](1_code_and_configs/training/scripts/) |
| Check model settings and prompts | [2B configs](1_code_and_configs/configs_and_metadata/focusloop_2b_configs/) · [8B configs](1_code_and_configs/configs_and_metadata/focusloop_8b_configs/) · [Data splits and prompts](1_code_and_configs/configs_and_metadata/PROMPTS_AND_DATA_SPLITS.md) |
| Evaluate grounding | [Evaluator](1_code_and_configs/evaluation/bl_eval.py) · [Model adapters](1_code_and_configs/evaluation/bl_adapters.py) · [Region decoding](1_code_and_configs/evaluation/eval_decode_tricks.py) |
| Run ablations | [Scaling with 1M additional actions](1_code_and_configs/training/scaling_1m_sft/) · [Query source experiments](1_code_and_configs/training/source_qkv_tap/) |
| Rebuild figures and tables | [Scripts](4_figures_and_tables/scripts/) · [Reproducibility guide](REPRODUCIBILITY.md) |

## Setup

Run the commands below from the repository root in Bash. Install a PyTorch build that matches your GPU environment first. The training runs used Python 3.12 and PyTorch 2.8 with BF16 and scaled dot product attention (SDPA).

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/1_code_and_configs/training/source${PYTHONPATH:+:$PYTHONPATH}"
```

For general capability evaluations, also install `datasets`. The multimodal evaluator [run_mm_eval_8b_t07.py](1_code_and_configs/evaluation/run_mm_eval_8b_t07.py) reads the local processor directory from `FOCUSLOOP_PROC_PATH`. The [Q/K evaluator](1_code_and_configs/evaluation/run_mm_eval_qk_sharded.py) accepts `--proc-path`.

## Evaluate one ScreenSpot-Pro example

Use a GPU with BF16 support. Set `CKPT` to a local FocusLoop checkpoint directory containing the model and processor. Set `FOCUSLOOP_EVAL_ROOT` to the parent directory of `sspro/annotations/all.json` and `sspro/images/`. It defaults to `/tmp/bl`.

```bash
export CKPT=/path/to/focusloop-checkpoint
export FOCUSLOOP_EVAL_ROOT=/path/to/benchmarks
mkdir -p results
python 1_code_and_configs/evaluation/bl_eval.py \
  --adapter focusloop --ckpt "$CKPT" --bench sspro \
  --limit 1 --warmup 0 --out results/sspro_smoke.jsonl
```

The output records the normalized click position, whether the click hit the target, and separate preprocessing and model times. For a full run, remove `--limit 1 --warmup 0` and choose a fresh output file. The evaluator skips indices already present in that file.

For OSWorld-G, use `--bench osg` and supply `osg/rows.json` and `osg/images/` under the same root. Table 1 reports the 510 positive grounding examples from the original split. The [digit bias experiment](1_code_and_configs/evaluation/eval_digit_bias_300.py) in Figure 6 also requires a file of hit indices via `--hit-indices`.

## Training

See the [reproducibility guide](REPRODUCIBILITY.md#5-training-and-evaluation-entry-points) for warmup and evaluation commands. The training directory must contain `COMPLETE`, `metadata.json`, and `train.sqlite`. The `source_root` field in the metadata must point to accessible image archives.

- **Main runs.** Use the Stage 2 settings for [FocusLoop-2B](1_code_and_configs/configs_and_metadata/focusloop_2b_configs/stage2_full_3m7_run_config.json) or [FocusLoop-8B](1_code_and_configs/configs_and_metadata/focusloop_8b_configs/stage2_full_3m7_run_config.json). The 8B run resumed from step 4,000 with an expanded dataset. The [distributed trainer](1_code_and_configs/training/scripts/train_highres_ddp16_multinode.py) uses the default resizing mode supported by the bundled data collator.
- **Two-stage example.** [run_loop2_pipeline.sh](1_code_and_configs/training/scripts/run_loop2_pipeline.sh) demonstrates the separate training recipe with about 2M actions and an effective batch size of 32.
- **Cluster templates.** Review hostnames, paths, SSH commands, and temporary file cleanup before setting `FOCUSLOOP_CLUSTER_CONFIGURED=1`. The [two-node launcher](1_code_and_configs/training/scripts/run_scale3m_b64_n52.sh) also requires `MASTER_ADDR`.

To relocate older data indexes, use `FOCUSLOOP_WORKSPACE_ROOT` for the `/workspace/` prefix and `FOCUSLOOP_MOUNT_ROOT` for `/mnt/data_n04/`. Some auxiliary training scripts read the evaluation data directory from `SCREENSPOT_PRO_ROOT`.

## Rebuild the figures and tables

The repository follows the directory layout of the v4 reproducibility archive. Raw records, per-example predictions, artwork, and generated outputs are excluded from Git. To rebuild the paper's figures and tables, copy the following inputs from the full archive to the same relative paths in the checkout.

- `3_main_eval_logs_and_outputs/`
- `4_figures_and_tables/raw_data/`
- `4_figures_and_tables/scripts/fig2_architecture/component.png`
- `4_figures_and_tables/scripts/fig2_architecture/qwen3vl_logo.png`

```bash
python -m pip install numpy matplotlib pillow
python verify_all_figures_and_tables.py
```

The command regenerates Figures 1–7, Tables 1–5, and the aspect-ratio analysis from saved inputs. It overwrites derived files in `4_figures_and_tables/outputs/` without retraining models or running inference.

## Third-party code

The bundled GUI-Actor reference implementation includes its [license](1_code_and_configs/training/source/third_party/gui_actor_reference/LICENSE) and [upstream commit](1_code_and_configs/training/source/third_party/gui_actor_reference/COMMIT).
