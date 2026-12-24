"""Extract stills from the FINAL mp4 using the cue times the renderer wrote. Usage: extract_stills.py DIR"""

import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

from rfe_pipette.render_brain import _INTRO


def main(folder: str) -> None:
    out = Path(folder)
    summary = json.loads((out / "video_summary.json").read_text())
    video = out / "brain_v2_demo.mp4"
    cues = {}
    for cue in summary["cues"]:
        cues.setdefault(cue["kind"], cue["video_s"])
    mids, t0 = {}, 0.0
    for name, duration in _INTRO:
        mids[name] = t0 + duration / 2
        t0 += duration
    total = summary["seconds"]
    wanted = [
        ("01_plan", mids["plan"]),
        ("02_reject", mids["reject"]),
        ("03_vlm_boxes_overhead", mids["vlm"]),
        ("04_robotiq_gripper_closeup", mids["tool"]),
        ("05_wrist_boxes_step_check_pass", cues.get("check_pass", 30.0) + 0.7),
        ("06_induced_failure_reflection_retry", cues.get("check_fail", 20.0) + 1.6),
        ("07_recovered_after_retry", cues.get("recovered", 30.0) + 0.5),
        ("08_plate_shift_halt", cues.get("shift", 60.0) + 0.7),
        ("09_recovery_dispense", cues.get("recovery", 80.0) + 0.3),
        ("10_final_volumes_summary", total - 1.6),
    ]
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    for name, t in wanted:
        path = out / f"still_{name}.png"
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", str(path)], check=True)
        print(name, round(t, 2), path)
    print("cues", cues)


if __name__ == "__main__":
    main(sys.argv[1])
