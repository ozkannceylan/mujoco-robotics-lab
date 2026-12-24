#!/usr/bin/env bash
# Ubuntu 24.04 setup for the serial-dilution MuJoCo demo.
# Native Ubuntu with an NVIDIA GPU is the preferred machine.
# WSL2 Ubuntu is the fallback; see the README for MUJOCO_GL.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

if ! command -v python3 >/dev/null; then
  echo "python3 is required" >&2
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r rfe_pipette/requirements-dev.txt

if [[ "${RFE_INSTALL_GL_LIBS:-1}" == "1" ]] && command -v apt-get >/dev/null; then
  sudo apt-get update
  sudo apt-get install -y libegl1 libgl1 libgles2 libglib2.0-0 libosmesa6 fonts-dejavu-core
fi

echo
echo "Environment is ready. Activate it with:"
echo "  source .venv/bin/activate"
echo
echo "Native Ubuntu 24.04 with NVIDIA (no display required):"
echo "  export MUJOCO_GL=egl"
echo "  nvidia-smi    # should list the GPU before you render"
echo
echo "WSL2 Ubuntu, GPU path (otherwise EGL falls back to llvmpipe on the CPU):"
echo "  export MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA"
echo "If the renderer still cannot open a device, use OSMesa:"
echo "  export MUJOCO_GL=osmesa"
echo "OSMesa is software rendering. Lower --width, --height, and --fps if the video step is slow."
echo
echo "ROS 2 Kilted is not required. This demo is pure Python and MuJoCo."
echo "Then: bash rfe_pipette/scripts/run_full.sh"
