#!/usr/bin/env bash
# ============================================================================
# start.sh — Start OHIF-AI with Docker Compose
#
# Pre-flight checks:
#   - Verifies the checkpoints/ directory has been populated
#   - Loads HF_TOKEN from .env if present
#   - Launches all services (OHIF Viewer, Orthanc PACS, MONAI Label + AI models)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Load .env if it exists (for HF_TOKEN, etc.)
if [ -f .env ]; then
    set -a
    source .env
    set +a
fi

# ── Pre-flight: check that checkpoints exist ────────────────────────────────
CHECKPOINTS_DIR="${SCRIPT_DIR}/checkpoints"

if [ ! -d "${CHECKPOINTS_DIR}" ] || [ ! -f "${CHECKPOINTS_DIR}/sam2.1_hiera_tiny.pt" ]; then
    echo "============================================"
    echo " Checkpoints not found!"
    echo "============================================"
    echo ""
    echo " Run the download script first:"
    echo ""
    echo "   export HF_TOKEN=\"hf_YOUR_TOKEN\"   # needed for MedGemma"
    echo "   bash download_checkpoints.sh"
    echo ""
    echo " Or see README.md for manual download instructions."
    echo "============================================"
    exit 1
fi

# Ensure TotalSegmentator cache directory exists for volume mount
mkdir -p "${CHECKPOINTS_DIR}/totalsegmentator"

echo "============================================"
echo " OHIF-AI — Starting services"
echo "============================================"
echo ""
echo " Checkpoints : ${CHECKPOINTS_DIR}"
echo " TS Cache    : ${CHECKPOINTS_DIR}/totalsegmentator"
echo " HF_TOKEN    : ${HF_TOKEN:+set}${HF_TOKEN:-NOT SET (MedGemma will fail)}"
echo ""

docker compose -f ./docker-compose.yml up --build
