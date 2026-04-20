#!/usr/bin/env bash
# ============================================================================
# entrypoint.sh — Pre-download TotalSegmentator models, then start MONAI Label
#
# Downloads the nnU-Net model weights required by TotalSegmentator into the
# volume-mounted cache directory (/root/.totalsegmentator) so they persist
# across container restarts.
#
# Required tasks:
#   Task 297 — total 3 mm  (fast mode, single model)
#   Task 298 — total 6 mm  (full-mode cropping model)
# ============================================================================
set -e

TS_DIR="/root/.totalsegmentator/nnunet/results"
mkdir -p "${TS_DIR}"

GITHUB_BASE="https://github.com/wasserth/TotalSegmentator/releases/download"

download_task() {
    local task_id="$1"
    local dataset_name="$2"
    local version_tag="${3:-v2.0.0-weights}"
    local url="${GITHUB_BASE}/${version_tag}/${dataset_name}.zip"

    if [ -d "${TS_DIR}/${dataset_name}" ]; then
        echo "[entrypoint] TotalSegmentator Task ${task_id} (${dataset_name}) — already present ✓"
        return 0
    fi

    echo "[entrypoint] Downloading TotalSegmentator Task ${task_id} (${dataset_name})..."
    wget -q --show-progress -O "${TS_DIR}/${dataset_name}.zip" "${url}" || {
        echo "[entrypoint] ERROR: Failed to download Task ${task_id}" >&2
        rm -f "${TS_DIR}/${dataset_name}.zip"
        return 1
    }

    echo "[entrypoint] Extracting Task ${task_id}..."
    python3 -c "
import zipfile, sys
try:
    with zipfile.ZipFile('${TS_DIR}/${dataset_name}.zip', 'r') as zf:
        zf.extractall('${TS_DIR}')
    print('[entrypoint] Task ${task_id} extracted successfully')
except Exception as e:
    print(f'[entrypoint] ERROR extracting Task ${task_id}: {e}', file=sys.stderr)
    sys.exit(1)
"
    rm -f "${TS_DIR}/${dataset_name}.zip"
    echo "[entrypoint] Task ${task_id} ready ✓"
}

echo "============================================"
echo " Pre-downloading TotalSegmentator models"
echo "============================================"

# Task 297 — fast mode (task=total, fast=True): single 3 mm model
download_task 297 "Dataset297_TotalSegmentator_total_3mm_1559subj"

# Task 298 — full-mode cropping model (task=total, fast=False): 6 mm rough-segmentation
download_task 298 "Dataset298_TotalSegmentator_total_6mm_1559subj"

echo "============================================"
echo " TotalSegmentator models ready — starting MONAI Label"
echo "============================================"

# nnUNet reads these env vars at module-import time and caches them as
# module-level variables.  TotalSegmentator's setup_nnunet() sets them
# later (too late — the cached copies stay None).  Exporting them HERE
# ensures they are already in the environment before Python starts.
export nnUNet_raw="${TS_DIR}"
export nnUNet_preprocessed="${TS_DIR}"
export nnUNet_results="${TS_DIR}"

exec "$@"
