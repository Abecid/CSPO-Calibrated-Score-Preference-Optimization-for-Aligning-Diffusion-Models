#!/usr/bin/env bash
set -euo pipefail
python -m compileall calib_dspo scripts
python - <<'PY'
from calib_dspo.pair_building import sigmoid
from calib_dspo.data import PairRecord
print('compile/import smoke test passed')
PY
