#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=4 MAX_JOBS=8
export LOOPDEPTH_OVERLAY="${PREFIX_OVERLAY:?set prefix engine overlay}"
python -u dialogue.py
python -u suffix.py
python ../serving-quality/fetch_quality.py
python ../serving-quality/quality_data.py prepare
python -u code_quality.py --limit 20
