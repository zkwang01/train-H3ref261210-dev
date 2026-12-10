#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export VIEWNEXT_DIR="${VIEWNEXT_DIR:-/data2/malixin/ViewNext}"
export PYTHON="${PYTHON:-$project_dir/../4DWorldGen-env/venv311/bin/python}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
exec bash "$project_dir/train_ref2va_lora.sh" /data3/wujiahao/Localdygs/dl3dv- \
  --dataset_format dl3dv --model_root /data2/wzk/worldmodel/worldgen/weights/MiniMax-H3 \
  --height 352 --width 640 --ref_image_short_edge 352 --num_frames 73 \
  --encoder_device cuda:2 --text_device cuda:3 --block_device cuda:1 \
  --lora_rank 128 "$@"
