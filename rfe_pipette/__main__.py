"""Print the three entry points. The demo itself is ``python -m rfe_pipette.demo``."""

from __future__ import annotations


def main() -> int:
    print("Serial-dilution protocol demo")
    print("  python -m rfe_pipette.demo")
    print("  python -m rfe_pipette.evaluate --trials 20 --out results/rfe_pipette")
    print("  MUJOCO_GL=egl python -m rfe_pipette.render_video --seconds 75 --out results/rfe_pipette/demo.mp4")
    print("  python -m rfe_pipette.brain")
    print("  MUJOCO_GL=egl python -m rfe_pipette.render_brain --seconds 72 --out results/rfe_pipette/brain_demo.mp4")
    print("  bash rfe_pipette/scripts/run_full.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
