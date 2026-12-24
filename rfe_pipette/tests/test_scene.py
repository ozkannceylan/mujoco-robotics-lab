"""Scene framebuffer size. A 1280x720 video composites a panel beside the view,
so the MuJoCo offscreen buffer must be larger than the default 640x480.
"""

from __future__ import annotations

import mujoco

from rfe_pipette.scene import load_scene


def test_offscreen_buffer_is_at_least_720p():
    model, data = load_scene()
    assert int(model.vis.global_.offwidth) >= 1280
    assert int(model.vis.global_.offheight) >= 720
    renderer = mujoco.Renderer(model, height=720, width=1280)
    try:
        renderer.update_scene(data)
        frame = renderer.render()
    finally:
        renderer.close()
    assert frame.shape == (720, 1280, 3)
