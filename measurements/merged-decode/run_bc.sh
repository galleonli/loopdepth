#!/usr/bin/env bash
set -euo pipefail
: "${STAGE5_OVERLAY:?set the merged engine overlay}"
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MAX_JOBS=8
export LOOPDEPTH_OVERLAY="$STAGE5_OVERLAY"
case "$1" in
worker)
    for d in 1 2 3 5; do python -u fixed_batches.py fixed --depth "$d"; done
    python -u fixed_batches.py merged --depth 5
    python -u fixed_batches.py compare
    ;;
service)
    for d in 1 2 3 5; do python -u service_checks.py fixed --depth "$d"; done
    python -u service_checks.py merged
    LOOPDEPTH_OVERLAY="${PREFIX_OVERLAY:?set prefix engine overlay}" python -u service_checks.py prefix-base
    python -u service_checks.py prefix-merged
    python -u service_checks.py compare
    ;;
performance)
    python -u fixed_batches.py compare
    python -u service_checks.py compare
    shift
    python -u performance.py "$@"
    ;;
*) exit 2;;
esac
