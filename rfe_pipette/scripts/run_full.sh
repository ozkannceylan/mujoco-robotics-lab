#!/usr/bin/env bash
# Full laptop run: 20 randomized trials, then a 60–90 s video.
# Outputs land in results/rfe_pipette/ unless RFE_OUT is set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
OUT="${RFE_OUT:-results/rfe_pipette}"
mkdir -p "$OUT"

set +e
python -m rfe_pipette.evaluate \
  --trials "${RFE_TRIALS:-20}" \
  --seed "${RFE_SEED:-0}" \
  --out "$OUT"
eval_status=$?
set -e

python -m rfe_pipette.render_video \
  --seconds "${RFE_VIDEO_SECONDS:-75}" \
  --width "${RFE_VIDEO_WIDTH:-1280}" \
  --height "${RFE_VIDEO_HEIGHT:-720}" \
  --fps "${RFE_VIDEO_FPS:-30}" \
  --report "$OUT/eval_report.json" \
  --out "$OUT/demo.mp4"

echo "Wrote ${OUT}/eval_report.json"
echo "Wrote ${OUT}/eval_report.md"
echo "Wrote ${OUT}/demo.mp4"
exit "$eval_status"
