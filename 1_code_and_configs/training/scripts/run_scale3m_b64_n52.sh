#!/usr/bin/env bash
# Cluster-specific reference. Review paths, hosts and cleanup before launching.
if [ "${FOCUSLOOP_CLUSTER_CONFIGURED:-0}" != 1 ]; then
  echo "Review this cluster template and set FOCUSLOOP_CLUSTER_CONFIGURED=1 before use." >&2
  exit 2
fi
# 2-Node (node-5 rank 0 + node-2 rank 1, 16x MI300X) FocusLoop-8B Stage-2 Full Training
# Dataset: sqlite_3m_text (262,927 convs, 3,000,004 box actions, enriched with clean literal text & flat text bars)
# Architecture: 100% original hidden-state + original non-batched Loop-2 14x14 head + Uniform KL + LM loss (weight=1.0)
# Multi-node optimizations: Intra-Node ZeRO-1 (0 eth0 broadcast) + DDP bf16_compress_hook + multi-socket eth0
set -uo pipefail

export PATH="/opt/ab-rocm-env/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH"
source /home/aiscuser/azureml_job_env.sh 2>/dev/null || true

MODE="${MODE:-train}"
R="/scratch/gui_grounding"
WORK="$R/scale3m_b64"
CODE="$WORK/source"
INIT="$R/ckpt/Qwen3VL-8B-Warmup-best-baseline"
DATA="$R/data_highres/sqlite_3m_text"
SSPRO="$R/data/screenspot_pro"
FU="$R/output/Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B64-16GPU-Hidden-3MText-Full"
COSMOS_OUT="${cosmos_data_path:-}/local/User/anonymous_user/GUI-Grounding/Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B64-16GPU-Hidden-3MText-Full-3Ep"

: "${MASTER_ADDR:?Set MASTER_ADDR to the rank-zero host}"
SMOKE_PORT=29695
TRAIN_PORT=29696
LRS="--lr 4e-6 --head-lr 2e-5"

NET_ENV="HSA_NO_SCRATCH_RECLAIM=1 NCCL_DEBUG=WARN GLOO_SOCKET_IFNAME=eth0 NCCL_SOCKET_IFNAME==eth0 NCCL_SOCKET_NTHREADS=4 NCCL_NSOCKS_PERTHREAD=4 TOKENIZERS_PARALLELISM=false"
SPEED_ENV="ZERO_OPT=1 INTRA_NODE_ZERO=1 BF16_COMM_HOOK=1 DDP_BUCKET_VIEW=1 NO_VIT_GC=1 FOREACH_OPT=1"

for n in localhost node-2; do
  if [ "$n" = "localhost" ]; then
    for f in "$DATA/COMPLETE" "$DATA/train.sqlite" "$SSPRO/READY" "$SSPRO/annotations/all.json" "$INIT/model.safetensors" "$CODE/train_highres_ddp16.py"; do
      [ -e "$f" ] || { echo "ERROR on node-5: missing $f"; exit 1; }
    done
  else
    ssh -o BatchMode=yes node-2 '
      for f in /scratch/gui_grounding/data_highres/sqlite_3m_text/COMPLETE \
               /scratch/gui_grounding/data_highres/sqlite_3m_text/train.sqlite \
               /scratch/gui_grounding/data/screenspot_pro/READY \
               /scratch/gui_grounding/ckpt/Qwen3VL-8B-Warmup-best-baseline/model.safetensors \
               /scratch/gui_grounding/scale3m_b64/source/train_highres_ddp16.py; do
        [ -e "$f" ] || { echo "ERROR on node-2: missing $f"; exit 1; }
      done
    ' </dev/null || exit 1
  fi
done

N2_SSH_PID=""
cleanup() {
  echo "$(date +%F_%T) Cleanup triggered -> closing the worker SSH connection and restoring GPU_stable on node-5 & node-2"
  if [ -n "$N2_SSH_PID" ]; then
    kill "$N2_SSH_PID" 2>/dev/null || true
  fi
  ssh -o BatchMode=yes node-2 "rm -f /tmp/gpu_stable.pause" </dev/null || true
  rm -f /tmp/gpu_stable.pause
  echo "$(date +%F_%T) GPU_stable pause removed on both node-5 and node-2"
}
trap cleanup EXIT INT TERM

touch /tmp/gpu_stable.pause
ssh -o BatchMode=yes node-2 "touch /tmp/gpu_stable.pause && mkdir -p /scratch/gui_grounding/output /scratch/gui_grounding/scale3m_b64" </dev/null

for i in $(seq 1 36); do
  b5=$(rocm-smi --showuse | grep "GPU use" | grep -vc ": 0$" || true)
  b2=$(ssh -o BatchMode=yes node-2 "/opt/ab-rocm-env/bin/rocm-smi --showuse 2>/dev/null || rocm-smi --showuse" </dev/null | grep "GPU use" | grep -vc ": 0$" || true)
  if [ "${b5:-0}" = "0" ] && [ "${b2:-0}" = "0" ]; then
    break
  fi
  sleep 5
done
echo "$(date +%F_%T) GPU_stable paused (busy GPUs node-5=${b5:-0}, node-2=${b2:-0})"

mkdir -p "$R/output" "$WORK"
cd "$CODE"

if [ "$MODE" = "smoke" ]; then
  echo "=== $(date +%F_%T) Running 4-step 16-GPU B=64 Smoke Test (node-5 + node-2) ==="
  rm -rf "$R/output/_smoke_scale3m"
  ssh -o BatchMode=yes node-2 "rm -rf /scratch/gui_grounding/output/_smoke_scale3m" </dev/null

  ssh -o BatchMode=yes node-2 "
    export PATH=/opt/ab-rocm-env/bin:/usr/sbin:/usr/bin:/sbin:/bin:\$PATH
    export $NET_ENV $SPEED_ENV
    cd '$CODE'
    exec /opt/ab-rocm-env/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 \
      --master_addr=$MASTER_ADDR --master_port=$SMOKE_PORT \
      train_highres_ddp16.py --stage full --actor-source hidden \
      --model '$INIT' --data '$DATA' --output '$R/output/_smoke_scale3m' \
      --effective-batch 64 --epochs 3 $LRS --smoke-updates 4 \
      --swanlab-project '' --swanlab-exp-name smoke_scale3m_b64
  " > "$WORK/smoke_node2.log" 2>&1 </dev/null &
  N2_SSH_PID=$!

  env $NET_ENV $SPEED_ENV /opt/ab-rocm-env/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
    --master_addr=$MASTER_ADDR --master_port=$SMOKE_PORT \
    train_highres_ddp16.py --stage full --actor-source hidden \
    --model "$INIT" --data "$DATA" --output "$R/output/_smoke_scale3m" \
    --effective-batch 64 --epochs 3 $LRS --smoke-updates 4 \
    --swanlab-project "" --swanlab-exp-name smoke_scale3m_b64 || exit 1

  wait "$N2_SSH_PID" || exit 1
  N2_SSH_PID=""
  grep -q "CROSS_NODE_PARITY rank=8 max_norm_diff=0.000e+00" "$WORK/smoke_node2.log" || {
    echo "ERROR: missing rank=8 parity confirmation in smoke_node2.log"
    tail -n 30 "$WORK/smoke_node2.log"
    exit 1
  }
  cat "$WORK/smoke_node2.log" | grep "CROSS_NODE_PARITY"
  rm -rf "$R/output/_smoke_scale3m"
  ssh -o BatchMode=yes node-2 "rm -rf /scratch/gui_grounding/output/_smoke_scale3m" </dev/null
  echo "SMOKE_ALL_OK"
  exit 0
fi

if [ ! -f "$FU/COMPLETE" ]; then
  echo "=== $(date +%F_%T) Launching Stage-2 Full 3-Epoch 3M-Text B=64 on 16 GPUs (node-5 + node-2) ==="
  ssh -o BatchMode=yes node-2 "
    export PATH=/opt/ab-rocm-env/bin:/usr/sbin:/usr/bin:/sbin:/bin:\$PATH
    source /home/aiscuser/azureml_job_env.sh 2>/dev/null || true
    export $NET_ENV $SPEED_ENV
    cd '$CODE'
    exec /opt/ab-rocm-env/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=1 \
      --master_addr=$MASTER_ADDR --master_port=$TRAIN_PORT \
      train_highres_ddp16.py --stage full --actor-source hidden \
      --model '$INIT' --data '$DATA' --output '$FU' \
      --effective-batch 64 --epochs 3 $LRS --save-every 1000 --eval-every 2000 \
      --screenspot-pro-root '$SSPRO' --swanlab-project '' \
      --swanlab-exp-name 'Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B64-16GPU-Hidden-3MText-Full-3Ep'
  " > "$WORK/train_node2.log" 2>&1 </dev/null &
  N2_SSH_PID=$!

  env $NET_ENV $SPEED_ENV /opt/ab-rocm-env/bin/torchrun --nnodes=2 --nproc_per_node=8 --node_rank=0 \
    --master_addr=$MASTER_ADDR --master_port=$TRAIN_PORT \
    train_highres_ddp16.py --stage full --actor-source hidden \
    --model "$INIT" --data "$DATA" --output "$FU" \
    --effective-batch 64 --epochs 3 $LRS --save-every 1000 --eval-every 2000 \
    --screenspot-pro-root "$SSPRO" --swanlab-project "" \
    --swanlab-exp-name "Qwen3VL-8B-Query1-Loop2-14x14-HighRes-B64-16GPU-Hidden-3MText-Full-3Ep" || exit 1

  wait "$N2_SSH_PID" || exit 1
  N2_SSH_PID=""
fi

if [ -n "${cosmos_data_path:-}" ] && [ -d "${cosmos_data_path:-}" ]; then
  echo "=== $(date +%F_%T) Syncing best checkpoint & metrics to cosmos ==="
  mkdir -p "$COSMOS_OUT"
  cp -rf "$FU/best" "$FU/metrics.jsonl" "$FU/run_config.json" "$FU/COMPLETE" "$FU/screenspot_pro" "$COSMOS_OUT/" 2>/dev/null || true
fi

echo "=== $(date +%F_%T) ALL DONE ==="
