"""Render showcase images for optional MuJoCo modeling templates & modes."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np

from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend
from mujoco_modeling_agent.kinematics.arm_4dof import ARM_PRESETS_RAD

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "docs" / "showcase"


def write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    with path.open("wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", ihdr))
        f.write(chunk(b"IDAT", idat))
        f.write(chunk(b"IEND", b""))


def make_camera(lookat: tuple[float, float, float], distance: float, elevation: float, azimuth: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.elevation = elevation
    cam.azimuth = azimuth
    return cam


def main() -> None:
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    try:
        # 1. Sorting station template + extra primitive object
        ctrl.apply_scene_template("sorting_station")
        ctrl.add_modeled_object(
            name="blue_box_prim",
            label_cn="原语蓝块",
            kind="graspable",
            modeling_mode="primitive",
            shape="box",
            x_m=0.34,
            y_m=-0.26,
            size_m=0.019,
            color="blue",
        )
        ctrl.set_arm_preset("ready")
        r1 = mujoco.Renderer(backend.model, height=900, width=1440)
        r1.update_scene(backend.data, camera=make_camera((0.25, 0.08, 0.06), 1.25, -30.0, 134.0))
        write_png(OUT_DIR / "05_modeling_sorting_station.png", r1.render())
        r1.close()
        print("Saved 05_modeling_sorting_station.png")

        # 2. Obstacle course template
        ctrl.apply_scene_template("obstacle_course")
        ctrl.set_arm_preset("ready")
        r2 = mujoco.Renderer(backend.model, height=900, width=1440)
        r2.update_scene(backend.data, camera=make_camera((0.40, 0.0, 0.07), 1.28, -28.0, 132.0))
        write_png(OUT_DIR / "06_modeling_obstacle_course.png", r2.render())
        r2.close()
        print("Saved 06_modeling_obstacle_course.png")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
