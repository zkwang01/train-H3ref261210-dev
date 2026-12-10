#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --worker ]]; then
    shift
    IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
    if [[ "${LOCAL_WORLD_SIZE:-}" != 2 || "${#devices[@]}" != 8 ]]; then
        echo "This launcher requires two local workers and eight visible GPUs." >&2
        exit 1
    fi
    start=$(( LOCAL_RANK * 4 ))
    printf -v CUDA_VISIBLE_DEVICES '%s,' "${devices[@]:start:4}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%,}"
    echo "rank=$RANK world_size=$WORLD_SIZE visible_gpus=$CUDA_VISIBLE_DEVICES" >&2
    exec bash "$project_dir/train_dl3dv_static.sh" --num_epochs 2 "$@"
fi

python_bin="${PYTHON:-$project_dir/../4DWorldGen-env/venv311/bin/python}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec "$python_bin" -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
    --rdzv-backend=c10d --rdzv-endpoint="127.0.0.1:${MASTER_PORT:-0}" \
    --max-restarts=0 --no-python bash "$project_dir/train_dl3dv_8gpu.sh" --worker "$@"
