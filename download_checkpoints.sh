#!/usr/bin/env bash
# Wrapper that calls the Python download script.
# On Windows, run directly: python download_checkpoints.py
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON=""
for cmd in python3 python; do
    if command -v "$cmd" &>/dev/null; then
        PYTHON="$cmd"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    echo "Error: python not found. Install Python 3.8+ or run directly:"
    echo "  python download_checkpoints.py"
    exit 1
fi

exec "$PYTHON" "${SCRIPT_DIR}/download_checkpoints.py" "$@"
