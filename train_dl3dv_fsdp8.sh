#!/usr/bin/env bash
# Single-node FSDP2. Each rank encodes its own DL3DV draw on its local GPU.
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VIEWNEXT_DIR="${VIEWNEXT_DIR:-/data2/malixin/ViewNext}"
export PYTHON="${PYTHON:-$project_dir/../4DWorldGen-env/venv311/bin/python}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"

workers="${FSDP_WORKERS:-8}"
if [[ "${1:-}" == --worker ]]; then
    shift
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
    if [[ "${LOCAL_WORLD_SIZE:-}" != "$workers" || "${#devices[@]}" != "$workers" ]]; then
        echo "Expected $workers local FSDP workers and visible GPUs." >&2
        exit 1
    fi
    export CUDA_VISIBLE_DEVICES="${devices[LOCAL_RANK]}"
    echo "rank=$RANK/$WORLD_SIZE visible_gpu=$CUDA_VISIBLE_DEVICES local_device=cuda:0" >&2
    exec bash "$project_dir/train_ref2va_lora.sh" /data3/wujiahao/Localdygs/dl3dv- \
        --dataset_format dl3dv --model_root /data2/wzk/worldmodel/worldgen/weights/MiniMax-H3 \
        --fsdp --height 352 --width 640 --ref_image_short_edge 352 --num_frames 73 \
        --encoder_device cuda:0 --text_device cuda:0 --image_device cuda:0 --lora_rank 32 --num_epochs 2 "$@"
fi
exec "$PYTHON" -m torch.distributed.run --nnodes=1 --nproc-per-node="$workers" \
    --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${MASTER_PORT:-0}" \
    --max-restarts=0 --no-python bash "$project_dir/train_dl3dv_fsdp8.sh" --worker "$@"
