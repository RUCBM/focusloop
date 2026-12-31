# Model Versions, Data Splits, and Prompt Templates

## 1. Model Versions (Backbones & Baselines)
- **FocusLoop-2B (Ours)**: Initialized from `Qwen/Qwen3-VL-2B-Instruct` (+ 2-block shared coarse-to-fine decoder initialized from the last two ViT blocks, 30.4M head parameters). Evaluated checkpoint: Stage-2 `last` (update `15,087` on 3.74M open-source targets).
- **FocusLoop-8B (Ours)**: Initialized from `Qwen/Qwen3-VL-8B-Instruct` (+ 2-block shared coarse-to-fine decoder initialized from the last two ViT blocks, 41.3M head parameters). Evaluated checkpoint: Stage-2 `last` (update `15,087` on 3.74M open-source targets).
- **Evaluated Baselines (all run locally in our unified harness `1_code_and_configs/evaluation/bl_eval.py`)**:
  - `Qwen/Qwen2.5-VL-3B-Instruct`, `Qwen/Qwen2.5-VL-7B-Instruct`
  - `Qwen/Qwen3-VL-2B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct`
  - `microsoft/GUI-Actor-3B-Qwen2.5-VL`, `microsoft/GUI-Actor-7B-Qwen2.5-VL`
  - `smz8599/GUI-AIMA-3B`
  - `Tongyi-MAI/MAI-UI-2B`, `Tongyi-MAI/MAI-UI-8B`
  - `mPLUG/GUI-Owl-1.5-2B-Instruct`, `mPLUG/GUI-Owl-1.5-8B-Instruct`
  - `inclusionAI/UI-Venus-1.5-2B`, `inclusionAI/UI-Venus-1.5-8B`
  - `ByteDance-Seed/UI-TARS-1.5-7B`
  - `Hcompany/Holo2-4B` (Figure 1c), `Hcompany/Holo2-8B`
  - `vocaela/KV-Ground-8B`
  - `IntellgenceIndeed/Indeed-UI-8B` (ModelScope)

## 2. Data Splits & Packing Rules
- **Training Data**: Strictly public GUI bounding-box datasets (`GroundCUA`, `GroundGUI-RL`, `MolmoPoint-GUISyn`), with zero benchmark overlap:
  - **Stage 1 (Head Warmup, Table 4)**: `164,154` multi-turn conversations (`1,994,688` box actions; up to 16 instructions per screenshot). Exact builder: `1_code_and_configs/training/source/build_highres_sqlite.py`; exact metadata: `data_splits_metadata/stage1_1m99_sqlite_metadata.json`.
  - **Stage 2 (Full Fine-Tuning, Table 4)**: `321,837` multi-turn conversations (`3,738,876` box actions). Exact builders: `1_code_and_configs/training/scripts/build_highres_3m_text_sqlite.py` and `build_append_3m9_sqlite.py`; exact metadata: `data_splits_metadata/stage2_expanded_3m74_sqlite_metadata.json`.
  - **Controlled 1M SFT Scaling Subset (Figure 5)**: Stratified sample (`seed=2026`) of `82,283` conversations (`1,000,004` actions) from the Stage-1 mixture (`1_code_and_configs/training/scaling_1m_sft/build_nested_subsets.py`), fed in identical order to both `FocusLoop-8B` and `Coordinate SFT`.
- **Evaluation Benchmarks**:
  - **ScreenSpot-Pro**: Official test split (`1,581` samples; pinned commit `210e78d3844251110bff86c95835ebd37a6930fa`, SHA-256 verified in `bl_download.py`).
  - **OSWorld-G**: Official benchmark (`564` samples in `OSWorld-G.json`). Following `osg_prep.py` and `osg_agg.py`, Table 1 reports the `510` positive grounding samples (`bbox` + `polygon`), excluding the `54` refusal samples; all `564` per-sample outputs are included in `3_main_eval_logs_and_outputs/osworld_g/`.
  - **300-Scene Uniform Translation Set (Figure 6)**: Deterministically selected by `select_clean_samples_300()` in `1_code_and_configs/evaluation/eval_digit_bias_300.py` (`243` text + `57` icon = `300` unique scenes × `140` consecutive `1`-px shifts `x* in [181, 320]` = `42,000` inputs per model).

## 3. Exact Prompts
All verbatim system prompts, tool schemas, and assistant prefixes are implemented in:
- `1_code_and_configs/evaluation/bl_prompts.py`
- `1_code_and_configs/evaluation/bl_adapters.py`
- **FocusLoop System & Assistant Prompt**:
  - System: `"You are a GUI agent. Given a screenshot of the current GUI and a human instruction, your task is to locate the screen element that corresponds to the instruction. You should output a PyAutoGUI action that performs a click on the correct position. To indicate the click location, we will use some special tokens, which is used to refer to a visual patch later. For example, you can output: pyautogui.click(<your_special_token_here>)."`
  - Assistant response format: `<|im_start|>assistant<|recipient|>os\npyautogui.click(<|pointer_start|><|pointer_pad|><|pointer_end|>)` (where `<|pointer_pad|>` corresponds to `<act>` in the paper).
- **General Capability Prompts (`MATH-500`, `MMLU-Pro`, `MMMU`, `MMStar`)**: See `run_gen_eval_8b_t07.py` and `run_mm_eval_8b_t07.py`.
