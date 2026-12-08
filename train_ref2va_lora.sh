#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
viewnext_dir="${VIEWNEXT_DIR:-/home/tione/notebook/projects/ViewNext}"
if [[ ! -f "$viewnext_dir/diffsynth/nvs/camera_branch.py" ]]; then
    echo 'Set VIEWNEXT_DIR to the phai-lab/ViewNext checkout containing diffsynth/nvs.' >&2
    exit 1
fi
export PYTHONPATH="$viewnext_dir${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON:-python}"
if [[ -z "${PYTHON:-}" && -x "$viewnext_dir/.venv/bin/python" ]]; then
    python_bin="$viewnext_dir/.venv/bin/python"
fi
exec "$python_bin" "$project_dir/train_ref2va_4d.py" "$@"
