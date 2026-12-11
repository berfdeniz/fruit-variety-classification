#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PORT="${PORT:-8501}"
RUNS="${RUNS:-e1sel_baseline_rgb_ce_s0 e1sel_residual_rgb_ce_s0 e2_baseline_gray_ce_s0 e3_baseline_res32_ce_s0 e4sel_baseline_rgb_jitter_ce_s0 e2_mobilenet_v2_rgb_ce_s0 e2_efficientnet_b0_rgb_ce_s0 e2_resnet50_rgb_ce_s0}"

if [ -z "${PYTHON:-}" ]; then
  if [ ! -x .venv/bin/python ]; then
    if command -v python3.11 >/dev/null 2>&1; then BOOT=python3.11; else BOOT=python3; fi
    "$BOOT" -m venv .venv
    .venv/bin/pip install -q -r requirements.txt
    .venv/bin/pip install -q -e .
  fi
  PYTHON=.venv/bin/python
fi

if [ -n "${ALL_WEIGHTS:-}" ]; then
  "$PYTHON" -m fruitcls.weights download
else
  "$PYTHON" -m fruitcls.weights download --run $RUNS
fi

if [ -n "${WITH_TEST_SET:-}" ] && [ ! -d data/raw/fruits-360-100x100/Test ]; then
  "$PYTHON" -m fruitcls.download
fi

URL="http://localhost:$PORT"
echo "Starting the demo at $URL (stop with Ctrl+C)"
if [ -z "${NO_BROWSER:-}" ]; then
  ( sleep 4; open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null || true ) &
fi
exec "$PYTHON" -m streamlit run demo/app.py --server.headless true --server.port "$PORT"
