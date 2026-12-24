"""Vision interface. The planner receives poses measured from a camera image.

Ground-truth body positions are not read here. The offline stub segments
the rendered overhead image. Gemini Flash is used when ``GEMINI_API_KEY``
is set; otherwise :class:`StubVLM` runs and is labeled as the offline stub.
Eval code compares these poses to the simulator afterwards.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
import mujoco
from pydantic import BaseModel, ConfigDict, Field

from rfe_pipette.controller import solve_ik
from rfe_pipette.scene import PITCH_M, READY_SEED, well_local
from rfe_pipette.wrist import WristReading, stub_reading

log = logging.getLogger("rfe_pipette.vlm")

# Overhead camera. The arm is parked out of this view before the shutter.
OVERHEAD_LOOKAT = np.array([0.0, 0.42, 0.0])
OVERHEAD_DISTANCE = 0.72
OVERHEAD_AZIMUTH = 90.0
OVERHEAD_ELEVATION = -90.0
OVERHEAD_WIDTH = 640
OVERHEAD_HEIGHT = 480
# Inside the workspace, off the plate, so the bench is visible.
PARK_XYZ = np.array([-0.28, 0.30, 0.28])

DEFAULT_GEMINI_VLM_MODEL = "gemini-3-flash-preview"
TABLE_Z = 0.0
# The overhead camera looks straight down, yet Gemini's plate box sits about 2 px
# (3.3 mm) toward the bottom of the image, which is -Y. Measured on 10 live frames with
# five different Gemini models' answers all showing the same offset (x: about 0.0 mm,
# spread 0.7 mm). Rack and reservoir do not show it. This is a fixed calibration of the
# vision step, in metres, added to the perceived plate pose.
PLATE_BOX_BIAS_M = np.array([0.0, 0.0033])
# Drawn height of each piece of labware. A box seen from above has its centre
# about half way up, so the centre pixel is intersected with that plane instead
# of the table. Without it a tall object far from the optical axis reads 3-5 mm off.
LABWARE_HEIGHT_M = {"plate": 0.014, "rack": 0.0175, "reservoir": 0.021}


class Pose2(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x_m: float
    y_m: float


class Box(BaseModel):
    """Pixel box on the overhead image, origin at the top left."""

    model_config = ConfigDict(extra="forbid")

    name: str
    u0: float
    v0: float
    u1: float
    v1: float


class Perception(BaseModel):
    """What the planner is allowed to know about the bench."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["stub", "gemini"]
    live: bool
    plate: Pose2
    rack: Pose2
    reservoir: Pose2
    wells: dict[str, Literal["empty", "filled"]]
    boxes: list[Box] = Field(default_factory=list)


class VLM(ABC):
    name: str
    live: bool
    retries: int = 0

    @abstractmethod
    def detect_pixels(self, image: np.ndarray) -> dict:
        """Return pixel centers and boxes. No world coordinates, no simulator state."""

    def check_wrist(self, image: np.ndarray, tip_px=None, wells_px=None) -> WristReading:
        """Read the wrist frame. The default is the colour-threshold fallback."""
        return stub_reading(image, tip_px, wells_px)


class StubVLM(VLM):
    """Color segmentation of the overhead frame. Offline, and labeled as such."""

    name = "stub"
    live = False

    def detect_pixels(self, image: np.ndarray) -> dict:
        rgb = np.asarray(image)
        red, green, blue = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
        yellow = (red > 160) & (green > 120) & (blue < 150) & (red > blue + 40)
        cyan = (green > 170) & (blue > 185) & (blue > red + 30) & (green > red + 25)
        rack = _largest_box(yellow)
        reservoir = _largest_box(cyan)
        if rack is None or reservoir is None:
            raise RuntimeError("offline stub could not see the rack and the reservoir")
        wells = _well_centers(cyan, reservoir)
        plate_px = _plate_center_from_wells(wells)
        if plate_px is None:
            neutral = (
                (red > 190)
                & (green > 190)
                & (blue > 195)
                & (red < 247)
                & (np.abs(red - green) < 14)
                & (np.abs(red - blue) < 20)
            )
            plate_box = _largest_box(neutral)
            if plate_box is None:
                raise RuntimeError("offline stub could not see the plate")
            plate_px = _center(plate_box)
        return {
            "provider": "stub",
            "plate_px": plate_px,
            "rack_px": _center(rack),
            "reservoir_px": _center(reservoir),
            "rack_box": rack,
            "reservoir_box": reservoir,
            "wells": _fill_from_centers(wells),
            "well_centers": wells,
        }


class GeminiVLM(VLM):
    """Gemini Flash. The key is a header, never part of the URL or the body."""

    name = "gemini"
    live = True

    def __init__(self, api_key: str | None = None, model: str | None = None):
        """``model`` or ``GEMINI_VLM_MODEL`` may be a comma list. The free tier caps each
        model per day, so when one is out of quota the next in the list takes over."""
        self.api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        chosen = model if model is not None else os.environ.get("GEMINI_VLM_MODEL", DEFAULT_GEMINI_VLM_MODEL)
        self.models = [item.strip() for item in chosen.split(",") if item.strip()]
        self.model = self.models[0]
        self.retries = 0
        self.calls: dict[str, int] = {}
        self.last_model = self.model
        self._think: dict[str, str] = {}
        self.dead: set[str] = set()

    def _url(self) -> str:
        return (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )

    def request(self, png_bytes: bytes) -> tuple[str, dict]:
        url = self._url()
        import base64

        prompt = (
            "You see an overhead photo of a pipette bench on a white table. "
            "Find three objects and return one JSON object. For each object give "
            "box_2d as [ymin, xmin, ymax, xmax], integers normalised to 0-1000 "
            "(the whole image is 1000 x 1000, origin at the top left). "
            "Do not return metres.\n"
            '{"rack":{"box_2d":[ymin,xmin,ymax,xmax]},'
            '"reservoir":{"box_2d":[ymin,xmin,ymax,xmax]},'
            '"plate":{"box_2d":[ymin,xmin,ymax,xmax]}'
            "}\n"
            "The yellow flat box holding a row of tips is the tip rack. The "
            "light-blue tray with a dark rim is the reservoir. The clear "
            "rectangular grid of small wells is the 96-well plate. Box the "
            "whole plate."
        )
        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(png_bytes).decode("ascii")}},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                # Detection needs no chain of thought. Minimal thinking is ~1.5 s a call.
                "thinkingConfig": {"thinkingLevel": os.environ.get("GEMINI_THINKING_LEVEL", "minimal")},
            },
        }
        return url, body

    def _ask(self, url: str, body: dict, attempts: int = 12) -> dict:
        """One vision call. Transient errors and broken JSON are retried and counted.

        A per-day quota error or 404 marks that model dead and moves on to the next live
        model in ``self.models``. After a success, the first live model in ``self.models``
        becomes active again for the next call.
        """
        import time

        live_models = [m for m in self.models if m not in self.dead]
        if not live_models:
            raise VisionError("all Gemini VLM models exhausted", day_quota=True)
        if self.model in self.dead:
            self.model = live_models[0]

        last: Exception | None = None
        waits = 0
        for attempt in range(attempts):
            if attempt:
                self.retries += 1
                if not (getattr(last, "day_quota", False) or getattr(last, "skip_wait", False)):
                    time.sleep(RETRY_WAIT_S[min(waits, len(RETRY_WAIT_S) - 1)])
                    waits += 1
            try:
                level = self._think.get(self.model) or os.environ.get("GEMINI_THINKING_LEVEL", "minimal")
                body.setdefault("generationConfig", {})["thinkingConfig"] = {"thinkingLevel": level}
                raw = _post_json(
                    self._url(),
                    body,
                    headers={"Content-Type": "application/json", "x-goog-api-key": self.api_key},
                )
                parts = raw["candidates"][0]["content"]["parts"]
                text = "".join(
                    part["text"] for part in parts if "text" in part and not part.get("thought")
                )
                parsed = _parse_json_object(text)
                self.calls[self.model] = self.calls.get(self.model, 0) + 1
                self.last_model = self.model
                self.model = next((m for m in self.models if m not in self.dead), self.model)
                return parsed
            except RuntimeError as exc:
                last = exc
                message = str(exc)
                if "HTTP 400" in message and self._think.get(self.model) is None and level == "minimal":
                    # Newer Flash models do not take MINIMAL thinking. Use LOW for that model.
                    self._think[self.model] = "low"
                    exc.skip_wait = True
                    continue
                is_dead_err = bool(getattr(exc, "day_quota", False) or "HTTP 404" in message)
                if is_dead_err or "HTTP 503" in message:
                    if is_dead_err:
                        self.dead.add(self.model)
                    cur = self.models.index(self.model)
                    n = len(self.models)
                    next_model = None
                    for offset in range(1, n + 1):
                        candidate = self.models[(cur + offset) % n]
                        if candidate not in self.dead:
                            next_model = candidate
                            break
                    if next_model is None:
                        raise
                    if next_model != self.model:
                        exc.skip_wait = True
                    self.model = next_model
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                last = RuntimeError("Gemini vision response was not JSON")
                last.__cause__ = exc
        assert last is not None
        raise last

    @staticmethod
    def _png(image: np.ndarray) -> bytes:
        from PIL import Image
        import io

        buffer = io.BytesIO()
        Image.fromarray(np.asarray(image)).save(buffer, format="PNG")
        return buffer.getvalue()

    def detect_pixels(self, image: np.ndarray) -> dict:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        url, body = self.request(self._png(image))
        last: Exception | None = None
        for attempt in range(3):
            parsed = self._ask(url, body)
            try:
                return _pixels_from_gemini(parsed, image.shape[1], image.shape[0])
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                if "outside the image" in str(exc):
                    raise
                last = exc
                self.retries += 1
        raise VisionError(f"Gemini boxes could not be read: {last}") from last

    def check_wrist(self, image: np.ndarray, tip_px=None, wells_px=None) -> WristReading:
        """One wrist-camera look: is a tip mounted, is it filled, which wells hold liquid.

        Image 1 is the whole frame (for the wells). Image 2 is a 3x zoom around where
        forward kinematics puts the pipette end (for the tip). One call returns both.
        """
        import base64
        import time as _time

        from PIL import Image

        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        height, width = image.shape[:2]
        crop = None
        if tip_px is not None and np.isfinite(tip_px[0]):
            u, v = float(tip_px[0]), float(tip_px[1])
            x0, x1 = int(max(0, u - 110)), int(min(width, u + 110))
            y0, y1 = int(max(0, v - 170)), int(min(height, v + 50))
            if x1 - x0 > 40 and y1 - y0 > 40:
                crop = (x0, y0, x1, y1)
        url, body = self.request(self._png(image))
        parts = body["contents"][0]["parts"]
        if crop:
            zoom = Image.fromarray(image[crop[1]:crop[3], crop[0]:crop[2]]).resize(
                ((crop[2] - crop[0]) * 3, (crop[3] - crop[1]) * 3), Image.Resampling.BICUBIC
            )
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(self._png(np.asarray(zoom))).decode("ascii")}})
        tip_where = (
            "Image 2 is a 3x zoom on the end of the pipette. "
            if crop else "The pipette end is at the bottom centre of image 1. "
        )
        parts[0]["text"] = (
            "These are frames from the wrist camera of a robot arm. The arm holds a pipette in a "
            "black gripper. Image 1 is the whole camera frame: the dark blue pipette body is at the "
            "bottom centre and a thin dark shaft points away from the camera toward the bench. "
            + tip_where
            + "A disposable yellow pipette tip may be mounted on the end of the shaft. When the tip "
            "holds liquid it looks blue, with at most a little yellow at its top. If nothing is "
            "mounted the bare dark shaft ends in a small silver or black collar. A yellow flat box of "
            "tips (the tip rack) elsewhere in image 1 is not the mounted tip. Answer with one JSON object:\n"
            '{"tip_present": true|false, "tip_liquid": true|false, '
            '"tip_box_2d": [ymin,xmin,ymax,xmax] or null, '
            '"discs": [{"box_2d": [ymin,xmin,ymax,xmax]}, ...]}\n'
            "tip_present: a yellow or liquid-filled tip is mounted on the shaft end. tip_liquid: that "
            "tip is filled with blue liquid. tip_box_2d: box around the mounted tip, in "
            + ("image 2" if crop else "image 1")
            + ". discs: one box for every round cyan or blue liquid disc inside a well of the 96-well "
            "plate in image 1 (not the tip, not the reservoir). Boxes are integers normalised to 0-1000 "
            "with the origin at the top left of their own image. Report only what is visible."
        )
        started = _time.perf_counter()
        parsed = self._ask(url, body)

        def to_px(raw, x_off=0.0, y_off=0.0, w=width, h=height):
            ymin, xmin, ymax, xmax = (float(v) for v in raw)
            return (x_off + xmin / 1000.0 * w, y_off + ymin / 1000.0 * h, x_off + xmax / 1000.0 * w, y_off + ymax / 1000.0 * h)

        tip_box = None
        try:
            if parsed.get("tip_box_2d"):
                if crop:
                    tip_box = to_px(parsed["tip_box_2d"], crop[0], crop[1], crop[2] - crop[0], crop[3] - crop[1])
                else:
                    tip_box = to_px(parsed["tip_box_2d"])
        except (TypeError, ValueError):
            tip_box = None
        discs = []
        raw_discs = parsed.get("discs", [])
        if isinstance(raw_discs, list):
            for item in raw_discs:
                try:
                    discs.append(to_px(item["box_2d"] if isinstance(item, dict) else item))
                except (KeyError, TypeError, ValueError):
                    continue
        present = parsed.get("tip_present")
        liquid = parsed.get("tip_liquid")
        if not isinstance(present, bool) or not isinstance(liquid, bool):
            raise VisionError("Gemini wrist answer lacked tip_present/tip_liquid booleans")
        return WristReading(
            tip_present=present, tip_liquid=liquid and present, tip_box=tip_box, discs=discs,
            model=self.last_model, live=True, latency_s=_time.perf_counter() - started,
        )


def select_vlm() -> VLM:
    """Gemini when a key is set. Otherwise the labeled offline stub."""
    choice = os.environ.get("RFE_VLM_PROVIDER", "gemini").strip().lower()
    if choice == "stub":
        return StubVLM()
    if choice == "gemini":
        if not os.environ.get("GEMINI_API_KEY"):
            return StubVLM()
        return GeminiVLM()
    raise RuntimeError(f"Unknown RFE_VLM_PROVIDER={choice!r}. Use gemini or stub.")


def perceive(
    model, data, vlm: VLM | None = None, *, read_wells: bool = True
) -> tuple[Perception, np.ndarray]:
    """Park the arm, render the overhead camera, restore the arm, return poses.

    The arm joint state is restored. Labware bodies are not read.
    """
    chosen = vlm if vlm is not None else select_vlm()
    image = _render_overhead(model, data)
    pixels = chosen.detect_pixels(image)
    perception = _perception_from_pixels(pixels, model, data, provider=chosen.name, live=chosen.live)
    if chosen.live and read_wells:
        wells = _wells_via_wrist(model, data, chosen, perception)
        if wells is not None:
            perception = perception.model_copy(update={"wells": wells})
    return perception, image


WRIST_READ_Z = 0.17


def _wells_via_wrist(model, data, vlm, perception) -> dict[str, str] | None:
    """Read row A with the Basler wrist camera, from a pose above the perceived plate.

    The arm is moved there for the shot and put back. The plate pose is the
    VLM's own, so the disc-to-well match does not use simulator truth.
    """
    from rfe_pipette.wrist import predicted_wells_px, project_to_wrist, render_wrist, wells_from_wrist

    qpos, qvel, ctrl, clock = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), float(data.time)
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    plate_x, plate_y = perception.plate.x_m, perception.plate.y_m
    try:
        _q, ok = solve_ik(model, data, tip, READY_SEED, np.array([plate_x, plate_y - 0.01, WRIST_READ_Z]))
        if not ok:
            log.warning(
                "wrist well-read IK did not converge for perceived plate (%.3f, %.3f); skipping wrist well read",
                plate_x,
                plate_y,
            )
            return None
        image = render_wrist(model, data)
        tip_px = project_to_wrist(model, data, data.site_xpos[tip])[:2]
        wells_px = predicted_wells_px(model, data, plate_x, plate_y)
        reading = vlm.check_wrist(image, tip_px, wells_px)
        state = wells_from_wrist(model, data, reading.discs, plate_x, plate_y)
        return {name: ("filled" if value == "filled" else "empty") for name, value in state.items()}
    finally:
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = ctrl
        data.time = clock
        mujoco.mj_forward(model, data)


def sites_from_perception(perception: Perception) -> dict[str, np.ndarray]:
    """World site positions from perceived body origins plus the labware drawing.

    The local site offsets are the plate, rack, and reservoir models. They
    are not the simulator's current body positions.
    """
    origins = origins_from_perception(perception)
    sites: dict[str, np.ndarray] = {}
    sites["reservoir"] = origins["reservoir"] + np.array([0.0, 0.0, 0.028])
    sites["drop"] = origins["rack"] + np.array([0.0, 0.064, 0.032])
    for index in range(8):
        local_x = -0.0315 + index * PITCH_M
        sites[f"T{index + 1}"] = origins["rack"] + np.array([local_x, 0.0, 0.054])
    for row_index, row in enumerate("ABCDEFGH"):
        for col_index in range(12):
            sites[f"{row}{col_index + 1}"] = origins["plate"] + well_local(row_index, col_index)
    return sites


def origins_from_perception(perception: Perception) -> dict[str, np.ndarray]:
    return {
        "plate": np.array([perception.plate.x_m, perception.plate.y_m, 0.0]),
        "rack": np.array([perception.rack.x_m, perception.rack.y_m, 0.0]),
        "reservoir": np.array([perception.reservoir.x_m, perception.reservoir.y_m, 0.0]),
    }


def _render_overhead(model, data) -> np.ndarray:
    qpos = data.qpos.copy()
    qvel = data.qvel.copy()
    ctrl = data.ctrl.copy()
    time = float(data.time)
    tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip")
    renderer = None
    try:
        _q, ok = solve_ik(model, data, tip, READY_SEED, PARK_XYZ)
        if not ok:
            log.warning("overhead park IK did not converge for target %s", PARK_XYZ)
            raise RuntimeError("overhead park IK did not converge")
        renderer = mujoco.Renderer(model, height=OVERHEAD_HEIGHT, width=OVERHEAD_WIDTH)
        camera = _overhead_camera()
        renderer.update_scene(data, camera=camera)
        # Flat light: a cast shadow would be read as part of the object.
        renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        image = renderer.render().copy()
    finally:
        if renderer is not None:
            renderer.close()
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        data.ctrl[:] = ctrl
        data.time = time
        mujoco.mj_forward(model, data)
    return image


RETRY_WAIT_S = (3.0, 15.0, 30.0)
CLOSEUP_DISTANCE = 0.19
WELL_MATCH_PX = 13.0


def _closeup_camera(x_m: float, y_m: float) -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = np.array([x_m, y_m, 0.0])
    camera.distance = CLOSEUP_DISTANCE
    camera.azimuth = OVERHEAD_AZIMUTH
    camera.elevation = OVERHEAD_ELEVATION
    return camera


def project_point(point, head, forward, up, right, fovy: float, width: int, height: int):
    """World point to pixel (u, v) for a camera frame from ``mjv_cameraFrame``."""
    delta = np.asarray(point, dtype=float) - head
    depth = float(delta @ forward)
    half_v = np.tan(fovy / 2.0)
    half_u = half_v * (width / height)
    x_ndc = float(delta @ right) / (depth * half_u)
    y_ndc = float(delta @ up) / (depth * half_v)
    return (x_ndc + 1.0) / 2.0 * width - 0.5, (1.0 - y_ndc) / 2.0 * height - 0.5


def _wells_from_discs(discs, plate_x: float, plate_y: float, model, data) -> dict[str, str]:
    """Match the liquid discs the VLM found to row-A wells, using the perceived plate pose.

    The wells' pixel positions come from the plate drawing placed at the
    perceived pose, not from the simulator. A well is filled when a disc
    lies within :data:`WELL_MATCH_PX` of it.
    """
    camera = _closeup_camera(plate_x, plate_y)
    head, forward, up, right = (np.zeros(3) for _ in range(4))
    mujoco.mjv_cameraFrame(head, forward, up, right, data, camera)
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    origin = np.array([plate_x, plate_y, 0.0])
    state = {}
    for index in range(6):
        u, v = project_point(
            origin + well_local(0, index) + np.array([0.0, 0.0, -0.01]),
            head, forward, up, right, fovy, OVERHEAD_WIDTH, OVERHEAD_HEIGHT,
        )
        near = any(np.hypot(du - u, dv - v) <= WELL_MATCH_PX for du, dv in discs)
        state[f"A{index + 1}"] = "filled" if near else "empty"
    return state


def _overhead_camera() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = OVERHEAD_LOOKAT
    camera.distance = OVERHEAD_DISTANCE
    camera.azimuth = OVERHEAD_AZIMUTH
    camera.elevation = OVERHEAD_ELEVATION
    return camera


def _camera_rays(model, data):
    head = np.zeros(3)
    forward = np.zeros(3)
    up = np.zeros(3)
    right = np.zeros(3)
    mujoco.mjv_cameraFrame(head, forward, up, right, data, _overhead_camera())
    fovy = np.deg2rad(float(model.vis.global_.fovy))
    return head, forward, up, right, fovy


def _unproject(
    u: float, v: float, head, forward, up, right, fovy: float, plane_z: float = TABLE_Z
) -> np.ndarray:
    width, height = OVERHEAD_WIDTH, OVERHEAD_HEIGHT
    half_v = np.tan(fovy / 2.0)
    half_u = half_v * (width / height)
    x_ndc = (u + 0.5) / width * 2.0 - 1.0
    y_ndc = 1.0 - (v + 0.5) / height * 2.0
    direction = forward + right * (x_ndc * half_u) + up * (y_ndc * half_v)
    direction = direction / np.linalg.norm(direction)
    if abs(float(direction[2])) < 1e-8:
        raise RuntimeError("overhead ray is parallel to the table")
    travel = (plane_z - float(head[2])) / float(direction[2])
    return head + travel * direction


def _pixel_axes(head, forward, up, right, fovy: float) -> tuple[np.ndarray, np.ndarray]:
    """World displacement of one pixel right and one pixel down."""
    center_u = (OVERHEAD_WIDTH - 1) / 2.0
    center_v = (OVERHEAD_HEIGHT - 1) / 2.0
    origin = _unproject(center_u, center_v, head, forward, up, right, fovy)
    right_step = _unproject(center_u + 1.0, center_v, head, forward, up, right, fovy) - origin
    down_step = _unproject(center_u, center_v + 1.0, head, forward, up, right, fovy) - origin
    return right_step[:2], down_step[:2]


def _perception_from_pixels(pixels: dict, model, data, *, provider: str, live: bool) -> Perception:
    head, forward, up, right, fovy = _camera_rays(model, data)
    def locate(key: str, name: str) -> np.ndarray:
        found = _unproject(
            pixels[key][0], pixels[key][1], head, forward, up, right, fovy,
            plane_z=LABWARE_HEIGHT_M[name] / 2.0,
        )
        found[2] = 0.0
        return found

    plate = locate("plate_px", "plate")
    if provider == "gemini":
        plate = plate + np.array([PLATE_BOX_BIAS_M[0], PLATE_BOX_BIAS_M[1], 0.0])
    rack = locate("rack_px", "rack")
    reservoir = locate("reservoir_px", "reservoir")
    boxes = []
    for name, key, size_m in (
        ("plate", "plate_box", (0.134, 0.092)),
        ("rack", "rack_box", None),
        ("reservoir", "reservoir_box", None),
    ):
        if key.endswith("_box") and key in pixels and pixels[key] is not None:
            u0, v0, u1, v1 = pixels[key]
        else:
            right_step, down_step = _pixel_axes(head, forward, up, right, fovy)
            scale = float(np.linalg.norm(right_step))
            half_u = size_m[0] / 2.0 / scale
            half_v = size_m[1] / 2.0 / scale
            u, v = pixels["plate_px"]
            u0, v0, u1, v1 = u - half_u, v - half_v, u + half_u, v + half_v
        boxes.append(Box(name=name, u0=float(u0), v0=float(v0), u1=float(u1), v1=float(v1)))
    wells = {f"A{index}": pixels["wells"].get(f"A{index}", "empty") for index in range(1, 7)}
    return Perception(
        provider="gemini" if provider == "gemini" else "stub",
        live=bool(live),
        plate=Pose2(x_m=float(plate[0]), y_m=float(plate[1])),
        rack=Pose2(x_m=float(rack[0]), y_m=float(rack[1])),
        reservoir=Pose2(x_m=float(reservoir[0]), y_m=float(reservoir[1])),
        wells=wells,
        boxes=boxes,
    )


def _largest_box(mask: np.ndarray, stride: int = 2):
    """Bounding box ``(u0, v0, u1, v1)`` of the largest connected component, in full-res pixels."""
    small = mask[::stride, ::stride]
    height, width = small.shape
    labels = np.zeros((height, width), np.int32)
    parent = [0]

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    count = 0
    for y in range(height):
        for x in range(width):
            if not small[y, x]:
                continue
            west = int(labels[y, x - 1]) if x else 0
            north = int(labels[y - 1, x]) if y else 0
            if west and north:
                labels[y, x] = west
                if find(west) != find(north):
                    union(west, north)
            elif west or north:
                labels[y, x] = west or north
            else:
                count += 1
                parent.append(count)
                labels[y, x] = count
    if count == 0:
        return None
    boxes: dict[int, list[float]] = {}
    for y in range(height):
        for x in range(width):
            label = int(labels[y, x])
            if not label:
                continue
            root = find(label)
            box = boxes.get(root)
            if box is None:
                boxes[root] = [x, x, y, y, 1]
            else:
                box[0] = min(box[0], x)
                box[1] = max(box[1], x)
                box[2] = min(box[2], y)
                box[3] = max(box[3], y)
                box[4] += 1
    root = max(boxes, key=lambda key: boxes[key][4])
    x0, x1, y0, y1, _area = boxes[root]
    return (
        float(x0 * stride),
        float(y0 * stride),
        float((x1 + 1) * stride),
        float((y1 + 1) * stride),
    )


def _center(box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _well_centers(cyan: np.ndarray, reservoir_box) -> list[tuple[float, float, int]]:
    """Small cyan blobs that are not the reservoir, sorted left to right."""
    u0, v0, u1, v1 = reservoir_box
    mask = cyan.copy()
    pad = 8
    mask[
        max(0, int(v0) - pad) : min(mask.shape[0], int(v1) + pad),
        max(0, int(u0) - pad) : min(mask.shape[1], int(u1) + pad),
    ] = False
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    groups: list[tuple[float, float, int]] = []
    bucket_x = [int(xs[0])]
    bucket_y = [int(ys[0])]
    last = int(xs[0])
    for x_value, y_value in zip(xs[1:], ys[1:]):
        x_value = int(x_value)
        y_value = int(y_value)
        if x_value - last > 2:
            if len(bucket_x) >= 12:
                groups.append((float(np.mean(bucket_x)), float(np.mean(bucket_y)), len(bucket_x)))
            bucket_x, bucket_y = [], []
        bucket_x.append(x_value)
        bucket_y.append(y_value)
        last = x_value
    if len(bucket_x) >= 12:
        groups.append((float(np.mean(bucket_x)), float(np.mean(bucket_y)), len(bucket_x)))
    # Keep the row. A reservoir edge can leave a speck with a different v.
    if not groups:
        return []
    median_v = float(np.median([group[1] for group in groups]))
    return [group for group in groups if group[2] <= 80 and abs(group[1] - median_v) < 12]


def _plate_center_from_wells(wells: list[tuple[float, float, int]]) -> tuple[float, float] | None:
    """Plate center in pixels from the row-A liquid dots and the plate drawing.

    Five dots are A2–A6 (A1 starts empty). Six dots are A1–A6. The pixel
    scale is the overhead camera's, measured from its rays, but the local
    well offsets are the plate drawing.
    """
    if len(wells) < 5:
        return None
    chosen = wells[:6]
    # Pixel scale is filled in by the caller via a fixed overhead. Use the
    # known nadir scale of this camera; _perception_from_pixels unprojects
    # the resulting pixel. 0.72 m * tan(22.5 deg) * 2 / 480.
    meters_per_pixel = OVERHEAD_DISTANCE * np.tan(np.deg2rad(22.5)) * 2.0 / OVERHEAD_HEIGHT
    row_v = float(np.mean([item[1] for item in chosen]))
    if len(chosen) >= 6:
        row_u = float(np.mean([item[0] for item in chosen[:6]]))
        local_x = float(np.mean([well_local(0, index)[0] for index in range(6)]))
    else:
        # Middle of A2..A6 is A4.
        row_u = chosen[2][0]
        local_x = float(well_local(0, 3)[0])
    local_y = float(well_local(0, 0)[1])
    return (row_u - local_x / meters_per_pixel, row_v + local_y / meters_per_pixel)


def _fill_from_centers(wells: list[tuple[float, float, int]]) -> dict[str, str]:
    state = {f"A{index}": "empty" for index in range(1, 7)}
    if len(wells) >= 6:
        names = [f"A{index}" for index in range(1, 7)]
    elif len(wells) == 5:
        names = [f"A{index}" for index in range(2, 7)]
    else:
        names = []
    for name in names:
        state[name] = "filled"
    return state


def _parse_json_object(text: str) -> dict:
    """First JSON object in ``text``. Tolerates code fences and trailing text."""
    body = text.strip()
    if body.startswith("```"):
        body = body.strip("`")
        body = body[4:] if body.startswith("json") else body
    start = body.index("{")
    parsed, _end = json.JSONDecoder().raw_decode(body[start:])
    if not isinstance(parsed, dict):
        raise ValueError("not an object")
    return parsed


def _pixels_from_gemini(parsed: dict, width: int, height: int) -> dict:
    """Convert Gemini's 0-1000 ``box_2d`` answers (or plain ``u``/``v``) to pixels."""

    def box(name: str) -> tuple[float, float, float, float]:
        if name not in parsed:
            raise ValueError(f"Gemini answer has no {name}")
        item = parsed[name]
        if isinstance(item, list) and len(item) == 1:
            item = item[0]
        if isinstance(item, list) and len(item) == 4:
            raw_box = item
        elif isinstance(item, dict) and "box_2d" in item:
            raw_box = item["box_2d"]
            if isinstance(raw_box, list) and len(raw_box) == 1 and isinstance(raw_box[0], list):
                raw_box = raw_box[0]
        else:
            raw_box = None
        if raw_box is not None:
            if len(raw_box) != 4:
                raise ValueError(f"Gemini {name} box is not four numbers")
            ymin, xmin, ymax, xmax = (float(value) for value in raw_box)
            u0, u1 = xmin / 1000.0 * width, xmax / 1000.0 * width
            v0, v1 = ymin / 1000.0 * height, ymax / 1000.0 * height
        else:
            u, v = float(item["u"]), float(item["v"])
            u0, u1, v0, v1 = u - 40, u + 40, v - 20, v + 20
        u0, u1 = sorted((u0, u1))
        v0, v1 = sorted((v0, v1))
        if not (0 <= u0 < width and 0 <= v0 < height and u1 > 0 and v1 > 0):
            raise RuntimeError(f"Gemini {name} box is outside the image")
        u1, v1 = min(u1, width - 1.0), min(v1, height - 1.0)
        return u0, v0, u1, v1

    wells_in = parsed.get("wells", {})
    wells = {}
    for index in range(1, 7):
        name = f"A{index}"
        value = str(wells_in.get(name, "empty")).lower()
        wells[name] = "filled" if value == "filled" else "empty"
    plate, rack, reservoir = box("plate"), box("rack"), box("reservoir")

    def center(item):
        return ((item[0] + item[2]) / 2.0, (item[1] + item[3]) / 2.0)

    return {
        "provider": "gemini",
        "plate_px": center(plate),
        "rack_px": center(rack),
        "reservoir_px": center(reservoir),
        "plate_box": plate,
        "rack_box": rack,
        "reservoir_box": reservoir,
        "wells": wells,
        "well_centers": [],
    }


class VisionError(RuntimeError):
    """A vision call failed. ``day_quota`` is set for a per-day free-tier cap."""

    def __init__(self, message: str, day_quota: bool = False):
        super().__init__(message)
        self.day_quota = day_quota


def _post_json(url: str, body: dict, headers: dict) -> dict:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        # The message never includes the request: the headers carry the key.
        day = False
        if exc.code == 429:
            try:
                body_bytes = exc.read()
                if (exc.headers.get("Content-Encoding") or "").lower() == "gzip":
                    import gzip

                    body_bytes = gzip.decompress(body_bytes)
                day = b"PerDay" in body_bytes[:8000]
            except OSError:
                day = False
        raise VisionError(f"vision HTTP {exc.code}", day_quota=day) from exc
    except urllib.error.URLError as exc:
        raise VisionError(f"vision request failed: {exc.reason}") from exc
    except OSError as exc:  # read timeout, connection reset
        raise VisionError(f"vision request failed: {type(exc).__name__}") from exc
