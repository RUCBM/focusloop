#!/usr/bin/env bash
# Cluster-specific reference. Review paths, hosts and cleanup before launching.
if [ "${FOCUSLOOP_CLUSTER_CONFIGURED:-0}" != 1 ]; then
  echo "Review this cluster template and set FOCUSLOOP_CLUSTER_CONFIGURED=1 before use." >&2
  exit 2
fi
set -euo pipefail

echo "[$(date -Is)] [node-0] Queued FocusLoop-8B 1M Constant-LR launcher started (PID=$$)"

# 1. Wait cleanly if qk_eval_8b is still finishing on node-0
while pgrep -f "/scratch/qk_eval_8b/" >/dev/null 2>&1; do
  echo "[$(date -Is)] [node-0] Waiting for active qk_eval_8b job to finish..."
  sleep 20
  if ! pgrep -f "/scratch/qk_eval_8b/" >/dev/null 2>&1; then
    sleep 6
  fi
done

# 2. Pause GPU_stable daemon and wait until all 8 GPUs release VRAM
touch /tmp/gpu_stable.pause
trap 'rm -f /tmp/gpu_stable.pause' EXIT
/opt/venv/bin/python /scratch/tmax-v1.1/GPU_stable.py --stop-workers >/dev/null 2>&1 || true

for _ in $(seq 1 60); do
  MAX_VRAM=$(PATH=/opt/rocm/bin:$PATH rocm-smi --showmemuse | awk -F': ' '/VRAM%/ {gsub(/ /,"",$3); if ($3+0 > m) m=$3+0} END {print m+0}')
  if [[ "${MAX_VRAM}" -le 2 ]]; then
    echo "[$(date -Is)] [node-0] All 8 GPUs clear (max VRAM%=${MAX_VRAM}). Launching torchrun!"
    break
  fi
  echo "[$(date -Is)] [node-0] Waiting for VRAM release (current max VRAM%=${MAX_VRAM})..."
  /opt/venv/bin/python /scratch/tmax-v1.1/GPU_stable.py --stop-workers >/dev/null 2>&1 || true
  sleep 5
done

export ZERO_OPT=1
export DDP_BUCKET_VIEW=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4
export HSA_NO_SCRATCH_RECLAIM=1
export HIP_FORCE_DEV_KERNARG=1

CODE_DIR="/scratch/gui_grounding/scaling_exp/code"
DATA_DIR="/scratch/gui_grounding/scaling_exp/subsets/sqlite_1000k"
RUN_ROOT="/scratch/gui_grounding/scaling_exp/runs"
OUT_DIR="${RUN_ROOT}/FocusLoop-8B-1M-Constant-NoLM"
INIT_CKPT="/scratch/gui_grounding/scaling_exp/init_ckpts/FocusLoop-8B-Warmup-best"
SSPRO_ROOT="/scratch/gui_grounding/data/screenspot_pro"

cd "$CODE_DIR"
mkdir -p "$OUT_DIR"

MODEL_ARG="$INIT_CKPT"
EXTRA_ARGS=()
if [[ -f "${OUT_DIR}/last/checkpoint_metadata.json" ]]; then
  RSTEP=$(/opt/ab-rocm-env/bin/python -c "import json; print(json.load(open('${OUT_DIR}/last/checkpoint_metadata.json'))['training_step'])")
  if [[ "$RSTEP" -gt 0 ]]; then
    MODEL_ARG="${OUT_DIR}/last"
    EXTRA_ARGS=(--resume-step "$RSTEP" --eval-on-resume)
    echo "[$(date -Is)] Resuming FocusLoop-8B Constant-LR from ${MODEL_ARG} at step ${RSTEP}"
  fi
fi

echo "[$(date -Is)] === Starting FocusLoop-8B Single-Stream 1M Constant-LR (constant_with_warmup, lr=3e-6, head_lr=1.5e-5, lm_loss_weight=0.0, milestones=258,514,1030,2059,2572) ==="
/opt/ab-rocm-env/bin/torchrun \
  --nnodes=1 \
  --nproc_per_node=8 \
  --master_addr=127.0.0.1 \
  --master_port=29680 \
  train_focusloop_1m_milestones.py \
  --stage full \
  --actor-source hidden \
  --lm-loss-weight 0.0 \
  --model "$MODEL_ARG" \
  --data "$DATA_DIR" \
  --output "$OUT_DIR" \
  --effective-batch 32 \
  --epochs 1 \
  --lr 3e-6 \
  --head-lr 1.5e-5 \
  --lr-scheduler constant_with_warmup \
  --save-every 500 \
  --eval-every 0 \
  "${EXTRA_ARGS[@]}" \
  --eval-steps "258,514,1030,2059" \
  --segment-bounds "8256,16448,32960,65888" \
  --screenspot-pro-root "$SSPRO_ROOT" \
  --swanlab-project "" \
  --swanlab-exp-name "Scaling-FocusLoop-8B-1M-Constant-NoLM" \
  2>&1 | tee -a "${OUT_DIR}/train.log"

echo "[$(date -Is)] === Finished FocusLoop-8B 1M Constant-LR Run ==="
