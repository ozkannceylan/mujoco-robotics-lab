"""Wrist camera: render, project, and read what the flange wrist camera sees.

The camera is ``wrist_center`` in the scene: 1152 x 1024,
horizontal FOV 0.8718 rad. Its pose comes from the arm joint angles, which the
robot knows. Plate poses come from the VLM perception, never from the simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import mujoco

from rfe_pipette.scene import BASLER_SIZE, WRIST_CAMERA, well_local

WRIST_W, WRIST_H = BASLER_SIZE


@dataclass
class WristReading:
    """One wrist-camera check, in image pixels of the 1152 x 1024 frame."""

    tip_present: bool
    tip_liquid: bool
    tip_box: tuple[float, float, float, float] | None
    discs: list[tuple[float, float, float, float]] = field(default_factory=list)
    model: str = ""
    live: bool = False
    latency_s: float = 0.0


def render_wrist(model, data, width: int = WRIST_W, height: int = WRIST_H) -> np.ndarray:
    """Render the Basler wrist camera. Flat light, so shadows are not read as objects."""
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=WRIST_CAMERA)
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return renderer.render().copy()
    finally:
        renderer.close()


def project_to_wrist(model, data, point, width: int = WRIST_W, height: int = WRIST_H) -> tuple[float, float, float]:
    """Pixel (u, v) and depth of a world point in the wrist camera."""
    cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAMERA)
    rot = data.cam_xmat[cam].reshape(3, 3)
    local = rot.T @ (np.asarray(point, dtype=float) - data.cam_xpos[cam])
    depth = -float(local[2])
    if depth <= 1e-6:
        return float("nan"), float("nan"), depth
    fovy = np.deg2rad(float(model.cam_fovy[cam]))
    focal = (height / 2.0) / np.tan(fovy / 2.0)
    return width / 2.0 + focal * float(local[0]) / depth, height / 2.0 - focal * float(local[1]) / depth, depth


def predicted_wells_px(model, data, plate_x: float, plate_y: float) -> dict[str, tuple[float, float]]:
    """Where row-A wells should appear, from a perceived plate pose."""
    out = {}
    for index in range(6):
        local = well_local(0, index)
        point = np.array([plate_x + local[0], plate_y + local[1], 0.0074])
        u, v, _ = project_to_wrist(model, data, point)
        out[f"A{index + 1}"] = (u, v)
    return out


def wells_from_wrist(model, data, discs, plate_x: float, plate_y: float) -> dict[str, str]:
    """Row-A fill state from the discs the VLM boxed. A disc claims the nearest well.

    A well counts as filled when a disc centre is within 0.6 pitch of its
    predicted pixel. Wells hidden behind the gripper read as ``unseen``.
    """
    predicted = predicted_wells_px(model, data, plate_x, plate_y)
    (u1, v1), (u2, v2) = predicted["A1"], predicted["A2"]
    pitch_px = float(np.hypot(u2 - u1, v2 - v1))
    centres = [((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0) for box in discs]
    state = {}
    for name, (u, v) in predicted.items():
        if not (0 <= u < WRIST_W and 0 <= v < WRIST_H):
            state[name] = "unseen"
            continue
        near = any(np.hypot(cu - u, cv - v) <= 0.6 * pitch_px for cu, cv in centres)
        state[name] = "filled" if near else "empty"
    return state


def _components(mask: np.ndarray, min_pixels: int):
    """Connected components of a boolean mask on a coarse grid (4-neighbour)."""
    stride = 2
    small = mask[::stride, ::stride]
    seen = np.zeros_like(small, dtype=bool)
    height, width = small.shape
    boxes = []
    for y0 in range(height):
        for x0 in range(width):
            if not small[y0, x0] or seen[y0, x0]:
                continue
            stack = [(y0, x0)]
            seen[y0, x0] = True
            ys, xs = [], []
            while stack:
                y, x = stack.pop()
                ys.append(y)
                xs.append(x)
                for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                    if 0 <= ny < height and 0 <= nx < width and small[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
            if len(ys) * stride * stride >= min_pixels:
                boxes.append((min(xs) * stride, min(ys) * stride, (max(xs) + 1) * stride, (max(ys) + 1) * stride))
    return boxes


def colour_well_states(image: np.ndarray, tip_px, wells_px: dict) -> dict[str, str]:
    """Pixel colour test at each predicted row-A well on a wrist frame (no model call).

    Used only as a cross-check when the VLM returns no liquid-disc boxes at all.
    A well outside the frame, or hidden by the pipette, is ``unseen``.
    """
    img = image.astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    blue = (b > 120) & (b - r > 55) & (b - g > 20)
    cyan = (b > 150) & (g > 140) & (r < g - 35) & (r < b - 35)
    near = np.zeros(blue.shape, dtype=bool)
    if tip_px is not None and np.isfinite(tip_px[0]):
        u, v = int(tip_px[0]), int(tip_px[1])
        near[max(0, v - 60): v + 25, max(0, u - 30): u + 30] = True
    liquid = (blue | cyan) & ~near
    out = {}
    for name, (u, v) in wells_px.items():
        if not (np.isfinite(u) and 12 <= u < WRIST_W - 12 and 12 <= v < WRIST_H - 12):
            out[name] = "unseen"
            continue
        ui, vi = int(u), int(v)
        if near[vi - 11: vi + 11, ui - 11: ui + 11].mean() > 0.5:
            out[name] = "unseen"
            continue
        out[name] = "filled" if liquid[vi - 11: vi + 11, ui - 11: ui + 11].mean() > 0.25 else "empty"
    return out


def stub_reading(
    image: np.ndarray,
    tip_px: tuple[float, float] | None = None,
    wells_px: dict | None = None,
    window: int = 60,
) -> WristReading:
    """Offline fallback: colour thresholds on the wrist frame. Labeled ``offline-stub``.

    ``tip_px`` is where forward kinematics puts the pipette end in the image, so the
    yellow tip rack and the cyan reservoir are not mistaken for the tip.
    """
    img = image.astype(int)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    yellow = (r > 120) & (g > 100) & (b < 120) & (r - b > 50) & (abs(r - g) < 70)
    blue = (b > 120) & (b - r > 55) & (b - g > 20)
    cyan = (b > 150) & (g > 140) & (r < g - 35) & (r < b - 35)
    near = np.zeros(yellow.shape, dtype=bool)
    if tip_px is not None and np.isfinite(tip_px[0]):
        u, v = int(tip_px[0]), int(tip_px[1])
        near[max(0, v - window): v + 25, max(0, u - window // 2): u + window // 2] = True
    yboxes = _components(yellow & near, 40)
    tip_box = max(yboxes, key=lambda bx: (bx[2] - bx[0]) * (bx[3] - bx[1])) if yboxes else None
    liquid_boxes = _components(blue & near, 80)
    liquid = bool(liquid_boxes)
    if liquid_boxes:
        union = (min(b[0] for b in liquid_boxes), min(b[1] for b in liquid_boxes), max(b[2] for b in liquid_boxes), max(b[3] for b in liquid_boxes))
        tip_box = union if tip_box is None else (min(tip_box[0], union[0]), min(tip_box[1], union[1]), max(tip_box[2], union[2]), max(tip_box[3], union[3]))
    discs = []
    if wells_px:
        # Colour test in a 22 px window at each predicted well. Not a detector, a fallback.
        for (u, v) in wells_px.values():
            if not (np.isfinite(u) and 12 <= u < WRIST_W - 12 and 12 <= v < WRIST_H - 12):
                continue
            ui, vi = int(u), int(v)
            patch = ((blue | cyan) & ~near)[vi - 11: vi + 11, ui - 11: ui + 11]
            if patch.mean() > 0.25:
                discs.append((u - 11.0, v - 11.0, u + 11.0, v + 11.0))
    return WristReading(
        tip_present=tip_box is not None,
        tip_liquid=liquid,
        tip_box=None if tip_box is None else tuple(float(x) for x in tip_box),
        discs=discs, model="offline-stub", live=False,
    )
