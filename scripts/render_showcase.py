"""Render high-resolution MuJoCo showcase PNGs and animation frames (uses .venv only)."""

from __future__ import annotations

import shutil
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
FRAME_DIR = OUT_DIR / "_frames"


def write_png(path: Path, rgb: np.ndarray) -> None:
    """Write an (H, W, 3) uint8 array to an uncompressed/zlib PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, c = rgb.shape
    assert c == 3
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


def make_camera(
    lookat: tuple[float, float, float],
    distance: float,
    elevation: float,
    azimuth: float,
) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = distance
    cam.elevation = elevation
    cam.azimuth = azimuth
    return cam


def render_cam(
    renderer: mujoco.Renderer,
    data: mujoco.MjData,
    cam: str | mujoco.MjvCamera,
) -> np.ndarray:
    renderer.update_scene(data, camera=cam)
    return renderer.render().copy()


def main() -> None:
    if FRAME_DIR.exists():
        shutil.rmtree(FRAME_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAME_DIR.mkdir(parents=True, exist_ok=True)

    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    hi_renderer = mujoco.Renderer(backend.model, height=900, width=1440)
    gif_renderer = mujoco.Renderer(backend.model, height=450, width=720)

    try:
        # 1. Hero overview (arm in ready pose)
        backend.reset()
        ctrl.set_arm_preset("ready")
        cam_over = make_camera((0.36, 0.08, 0.08), distance=1.32, elevation=-28.0, azimuth=132.0)
        img_over = render_cam(hi_renderer, backend.data, cam_over)
        write_png(OUT_DIR / "01_hero_overview.png", img_over)
        print("Saved 01_hero_overview.png")

        # 2. Robot close-up (slightly angled for max 3D detail, full arm in frame)
        backend.reset()
        ctrl._move_arm_joints(np.radians([18.0, 20.0, 56.0, 95.0]), duration_s=0.6)
        ctrl.set_gripper("open")
        cam_close = make_camera((0.03, 0.0, 0.115), distance=0.52, elevation=-22.0, azimuth=130.0)
        img_close = render_cam(hi_renderer, backend.data, cam_close)
        write_png(OUT_DIR / "02_robot_closeup.png", img_close)
        print("Saved 02_robot_closeup.png")

        # 3. Pick & place sequence + GIF capture via monkey-patched backend.step
        backend.reset()
        gif_frames: list[np.ndarray] = []
        orig_step = backend.step
        step_counter = {"n": 0}
        cam_gif = make_camera((0.28, 0.18, 0.06), distance=1.08, elevation=-32.0, azimuth=135.0)

        def recording_step() -> None:
            orig_step()
            idx = step_counter["n"]
            step_counter["n"] = idx + 1
            if idx % 8 == 0:
                gif_frames.append(render_cam(gif_renderer, backend.data, cam_gif))

        backend.step = recording_step  # type: ignore[method-assign]

        res_pick = ctrl.pick_object("red_cube")
        print("pick_object:", res_pick.ok, res_pick.message)
        res_place = ctrl.place_object("blue_pad")
        print("place_object:", res_place.ok, res_place.message)
        backend.step = orig_step  # type: ignore[method-assign]

        n_frames = len(gif_frames)
        if n_frames >= 4:
            np.save(FRAME_DIR / "gif_stack.npy", np.stack(gif_frames, axis=0))
            print(f"Saved {n_frames} GIF frames to gif_stack.npy")

        # Re-run clean 4 milestone high-res snapshots for 03_grasp_sequence.png
        backend.reset()
        # Milestone 1: Approach red_cube
        ctrl.move_base(0.32)
        seq_1 = render_cam(hi_renderer, backend.data, make_camera((0.40, 0.0, 0.08), 0.68, -24.0, 128.0))
        write_png(FRAME_DIR / "seq_1.png", seq_1)

        # Milestone 2: Descend & grasp red_cube (advance to exact grasp reach x=0.35 -> cube at x_rel=0.20)
        ctrl.move_base(0.035)
        ctrl.set_gripper("open")
        ctrl.move_arm_to(0.195, 0.0, 0.08, pitch_deg=180.0)
        ctrl.move_arm_to(0.195, 0.0, 0.036, pitch_deg=180.0)
        ctrl.set_gripper("close")
        seq_2 = render_cam(hi_renderer, backend.data, make_camera((0.46, 0.0, 0.06), 0.50, -20.0, 125.0))
        write_png(FRAME_DIR / "seq_2.png", seq_2)

        # Milestone 3: Lift & carry pose
        ctrl.move_arm_to(0.195, 0.0, 0.11, pitch_deg=180.0)
        ctrl.set_arm_preset("carry")
        seq_3 = render_cam(hi_renderer, backend.data, make_camera((0.36, 0.02, 0.10), 0.68, -24.0, 130.0))
        write_png(FRAME_DIR / "seq_3.png", seq_3)

        # Milestone 4: Place on blue_pad
        backend.reset()
        ctrl.pick_object("red_cube")
        ctrl.place_object("blue_pad")
        seq_4 = render_cam(hi_renderer, backend.data, make_camera((0.12, 0.40, 0.06), 0.66, -28.0, 140.0))
        write_png(FRAME_DIR / "seq_4.png", seq_4)
        print("Saved 4 high-res sequence milestone frames")

        # 4. Safety ToF obstacle stop close-up
        backend.reset()
        res_obs = ctrl.move_base(1.20)
        print("obstacle_stop:", res_obs.ok, res_obs.status, res_obs.message)
        cam_obs = make_camera((0.83, 0.0, 0.090), distance=0.60, elevation=-22.0, azimuth=125.0)
        img_obs = render_cam(hi_renderer, backend.data, cam_obs)
        write_png(OUT_DIR / "04_safety_tof_stop.png", img_obs)
        print("Saved 04_safety_tof_stop.png")
    finally:
        hi_renderer.close()
        gif_renderer.close()
        backend.close()


if __name__ == "__main__":
    main()
