"""MuJoCo 3D physics backend implementing RobotBackend."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Optional, Sequence

import mujoco
import numpy as np

from mujoco_modeling_agent.energy.bms import BatteryBMSModel
from mujoco_modeling_agent.kinematics.arm_4dof import ARM_PRESETS_RAD, forward_kinematics
from mujoco_modeling_agent.kinematics.diff_drive import wheel_speeds_to_twist, wrap_angle
from mujoco_modeling_agent.modeling.scene_builder import MuJoCoSceneBuilder
from mujoco_modeling_agent.types import (
    ArmState,
    BaseState,
    RobotState,
    SafetyStatus,
    SceneObject,
)

DEFAULT_XML_PATH = Path(__file__).resolve().parents[3] / "assets" / "mjcf" / "mini_mobile_arm.xml"

SCENE_CATALOG: list[tuple[str, str, str]] = [
    ("red_cube", "红色方块", "graspable"),
    ("green_cylinder", "绿色圆柱", "graspable"),
    ("yellow_cube", "黄色方块", "graspable"),
    ("blue_pad", "蓝色垫子", "pad"),
    ("home_pad", "原点区域", "pad"),
    ("obstacle_box", "障碍物", "obstacle"),
]


class MujocoBackend:
    """100 Hz control loop over 500 Hz MuJoCo rigid-body + contact physics."""

    def __init__(
        self,
        xml_path: Optional[Path] = None,
        use_viewer: bool = False,
        initial_soc_pct: float = 95.0,
    ) -> None:
        self.xml_path = Path(xml_path or DEFAULT_XML_PATH)
        self.scene_builder = MuJoCoSceneBuilder(base_xml_path=self.xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.substeps = 5
        self.control_dt = self.model.opt.timestep * self.substeps
        self.use_viewer = use_viewer
        self._viewer = None

        self.bms = BatteryBMSModel(initial_soc_pct=initial_soc_pct)
        self.estop_active = False
        self.fault_reason: Optional[str] = None
        self._arm_targets = ARM_PRESETS_RAD["stow"].copy()
        self._gripper_opening_m = 0.056

        self._arm_joint_names = [
            "arm_yaw_joint",
            "arm_shoulder_joint",
            "arm_elbow_joint",
            "arm_wrist_pitch_joint",
        ]
        self._cache_ids()
        self.reset()
        if self.use_viewer:
            self._launch_viewer()

    def _launch_viewer(self) -> None:
        from mujoco import viewer as mj_viewer

        self._viewer = mj_viewer.launch_passive(self.model, self.data)
        self._viewer.cam.lookat[:] = [0.35, 0.12, 0.05]
        self._viewer.cam.distance = 1.35
        self._viewer.cam.elevation = -32.0
        self._viewer.cam.azimuth = 135.0

    def _cache_ids(self) -> None:
        self._arm_qpos_idx = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in self._arm_joint_names
        ]
        self._arm_dof_idx = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in self._arm_joint_names
        ]
        self._wheel_dof_idx = [
            self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in ("left_wheel_joint", "right_wheel_joint")
        ]
        self._finger_qpos_idx = [
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)]
            for n in ("left_finger_joint", "right_finger_joint")
        ]
        self._act_ids = {
            name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in (
                "left_wheel_act",
                "right_wheel_act",
                "arm_yaw_act",
                "arm_shoulder_act",
                "arm_elbow_act",
                "arm_wrist_pitch_act",
                "left_finger_act",
                "right_finger_act",
            )
        }
        self._tof_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "front_tof")
        self._tcp_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp_site")
        self._base_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        base_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "base_freejoint")
        self._base_qpos_adr = int(self.model.jnt_qposadr[base_jnt_id])

    def reload_from_builder(self) -> None:
        """Rebuild MJCF XML from scene_builder and reload MuJoCo model/data."""
        had_viewer = self._viewer is not None and self._viewer.is_running()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

        target_xml = (
            self.scene_builder.write_active_xml()
            if self.scene_builder.objects
            else self.xml_path
        )
        self.model = mujoco.MjModel.from_xml_path(str(target_xml))
        self.data = mujoco.MjData(self.model)
        self._cache_ids()
        self.reset()
        if had_viewer or self.use_viewer:
            self._launch_viewer()

    def _full_catalog(self) -> list[tuple[str, str, str]]:
        return list(SCENE_CATALOG) + self.scene_builder.get_dynamic_catalog()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.estop_active = False
        self.fault_reason = None
        self.bms = BatteryBMSModel(initial_soc_pct=95.0)
        self._arm_targets = ARM_PRESETS_RAD["stow"].copy()
        self._gripper_opening_m = 0.056

        for idx, val in zip(self._arm_qpos_idx, self._arm_targets):
            self.data.qpos[idx] = float(val)
        for idx in self._finger_qpos_idx:
            self.data.qpos[idx] = self._gripper_opening_m * 0.5

        self.set_wheel_velocities(0.0, 0.0)
        self.set_arm_targets(self._arm_targets)
        self.set_gripper_opening(self._gripper_opening_m)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(50):
            mujoco.mj_step(self.model, self.data)

    def step(self) -> None:
        if self.estop_active or self.bms.cutoff_triggered:
            self.data.ctrl[self._act_ids["left_wheel_act"]] = 0.0
            self.data.ctrl[self._act_ids["right_wheel_act"]] = 0.0

        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

        wheel_vels = np.array([self.data.qvel[i] for i in self._wheel_dof_idx], dtype=float)
        wheel_torques = np.array(
            [
                self.data.actuator_force[self._act_ids["left_wheel_act"]],
                self.data.actuator_force[self._act_ids["right_wheel_act"]],
            ],
            dtype=float,
        )
        arm_vels = np.array([self.data.qvel[i] for i in self._arm_dof_idx], dtype=float)
        arm_torques = np.array(
            [
                self.data.actuator_force[self._act_ids[n]]
                for n in (
                    "arm_yaw_act",
                    "arm_shoulder_act",
                    "arm_elbow_act",
                    "arm_wrist_pitch_act",
                )
            ],
            dtype=float,
        )
        is_moving = bool(np.max(np.abs(wheel_vels)) > 0.1 or np.max(np.abs(arm_vels)) > 0.05)
        self.bms.step(self.control_dt, wheel_torques, wheel_vels, arm_torques, arm_vels, is_moving)

        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()
            time.sleep(self.control_dt)

    def hold_viewer(self, duration_s: Optional[float] = None) -> None:
        """Keep the passive viewer responsive for duration_s or until closed."""
        if self._viewer is None:
            return
        start = time.monotonic()
        while self._viewer.is_running():
            self._viewer.sync()
            time.sleep(0.02)
            if duration_s is not None and (time.monotonic() - start) >= duration_s:
                break

    def set_wheel_velocities(self, w_left_rad_s: float, w_right_rad_s: float) -> None:
        if self.estop_active or self.bms.cutoff_triggered:
            w_left_rad_s = 0.0
            w_right_rad_s = 0.0
        self.data.ctrl[self._act_ids["left_wheel_act"]] = float(w_left_rad_s)
        self.data.ctrl[self._act_ids["right_wheel_act"]] = float(w_right_rad_s)

    def set_arm_targets(self, q_rad: Sequence[float]) -> None:
        if self.estop_active or self.bms.cutoff_triggered:
            return
        self._arm_targets = np.asarray(list(q_rad), dtype=float)
        for name, val in zip(
            ("arm_yaw_act", "arm_shoulder_act", "arm_elbow_act", "arm_wrist_pitch_act"),
            self._arm_targets,
        ):
            self.data.ctrl[self._act_ids[name]] = float(val)

    def set_gripper_opening(self, opening_m: float) -> None:
        if self.estop_active or self.bms.cutoff_triggered:
            return
        opening_m = max(0.0, min(0.064, float(opening_m)))
        self._gripper_opening_m = opening_m
        half = 0.5 * opening_m
        self.data.ctrl[self._act_ids["left_finger_act"]] = half
        self.data.ctrl[self._act_ids["right_finger_act"]] = half

    def _get_base_pose_2d(self) -> tuple[float, float, float]:
        adr = self._base_qpos_adr
        x = float(self.data.qpos[adr])
        y = float(self.data.qpos[adr + 1])
        qw, qx, qy, qz = [float(self.data.qpos[adr + i]) for i in range(3, 7)]
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return x, y, yaw

    def _detect_held_object(self) -> Optional[str]:
        tcp_world = self.data.site_xpos[self._tcp_site_id]
        for name, _label, kind in self._full_catalog():
            if kind != "graspable":
                continue
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            pos = self.data.xpos[bid]
            dist = float(np.linalg.norm(pos - tcp_world))
            if dist < 0.065 and pos[2] > 0.035:
                return name
        return None

    def read_state(self) -> RobotState:
        x, y, yaw = self._get_base_pose_2d()
        w_left = float(self.data.qvel[self._wheel_dof_idx[0]])
        w_right = float(self.data.qvel[self._wheel_dof_idx[1]])
        v_lin, w_ang = wheel_speeds_to_twist(w_left, w_right)

        tof_adr = self.model.sensor_adr[self._tof_sensor_id]
        raw_tof = float(self.data.sensordata[tof_adr])
        front_tof_m = 2.5 if raw_tof < 0.0 else raw_tof

        q_arm = np.array([self.data.qpos[i] for i in self._arm_qpos_idx], dtype=float)
        tcp_base, phi = forward_kinematics(q_arm)
        arm_torques = [
            abs(float(self.data.actuator_force[self._act_ids[n]]))
            for n in ("arm_yaw_act", "arm_shoulder_act", "arm_elbow_act", "arm_wrist_pitch_act")
        ]
        # Approximate STS3215 current: ~0.12A idle + 0.85 A/(N·m)
        joint_currents = [round(0.12 + 0.85 * t, 3) for t in arm_torques]
        opening = float(self.data.qpos[self._finger_qpos_idx[0]] + self.data.qpos[self._finger_qpos_idx[1]])

        stow_err = float(np.max(np.abs(q_arm - ARM_PRESETS_RAD["stow"])))
        carry_err = float(np.max(np.abs(q_arm - ARM_PRESETS_RAD["carry"])))
        is_stowed = stow_err < 0.12 or carry_err < 0.12

        energy = self.bms.get_state()
        safety = SafetyStatus(
            estop_active=self.estop_active,
            obstacle_blocked=front_tof_m < 0.16,
            bms_cutoff=energy.cutoff_triggered,
            overcurrent_fault=max(joint_currents) > 3.5,
            fault_reason=self.fault_reason,
        )

        return RobotState(
            timestamp_s=round(float(self.data.time), 3),
            backend="mujoco",
            base=BaseState(
                x_m=round(x, 4),
                y_m=round(y, 4),
                yaw_deg=round(math.degrees(yaw), 2),
                linear_vel_m_s=round(v_lin, 3),
                angular_vel_deg_s=round(math.degrees(w_ang), 2),
                front_tof_m=round(front_tof_m, 3),
            ),
            arm=ArmState(
                joint_angles_deg=[round(math.degrees(float(a)), 2) for a in q_arm],
                joint_currents_a=joint_currents,
                tcp_in_base_m=[round(float(v), 4) for v in tcp_base],
                tcp_pitch_deg=round(math.degrees(phi), 2),
                gripper_opening_m=round(opening, 4),
                is_stowed=is_stowed,
                held_object=self._detect_held_object(),
            ),
            energy=energy,
            safety=safety,
        )

    def scan_scene(self) -> list[SceneObject]:
        bx, by, byaw = self._get_base_pose_2d()
        c, s = math.cos(byaw), math.sin(byaw)
        objects: list[SceneObject] = []
        for name, label_cn, kind in self._full_catalog():
            if kind == "graspable":
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
                if bid < 0:
                    continue
                pos = self.data.xpos[bid]
            else:
                gid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)
                if gid < 0:
                    continue
                pos = self.data.geom_xpos[gid]

            dx_w = float(pos[0]) - bx
            dy_w = float(pos[1]) - by
            dx_b = c * dx_w + s * dy_w
            dy_b = -s * dx_w + c * dy_w
            dist = math.hypot(dx_b, dy_b)
            bearing = math.degrees(wrap_angle(math.atan2(dy_b, dx_b)))
            objects.append(
                SceneObject(
                    name=name,
                    label_cn=label_cn,
                    kind=kind,  # type: ignore[arg-type]
                    world_pos_m=[round(float(pos[0]), 4), round(float(pos[1]), 4), round(float(pos[2]), 4)],
                    rel_in_base_m=[round(dx_b, 4), round(dy_b, 4), round(float(pos[2]) - 0.035, 4)],
                    planar_distance_m=round(dist, 4),
                    bearing_deg=round(bearing, 2),
                )
            )
        objects.sort(key=lambda o: o.planar_distance_m)
        return objects

    def emergency_stop(self, reason: str = "Manual E-Stop") -> None:
        self.estop_active = True
        self.fault_reason = reason
        self.data.ctrl[self._act_ids["left_wheel_act"]] = 0.0
        self.data.ctrl[self._act_ids["right_wheel_act"]] = 0.0

    def reset_fault(self) -> bool:
        if self.bms.cutoff_triggered:
            self.fault_reason = "BMS 低电量保护未解除，请先充电或恢复电量"
            return False
        self.estop_active = False
        self.fault_reason = None
        return True

    def set_battery_soc(self, soc_pct: float) -> None:
        self.bms.set_soc(soc_pct)
        if self.bms.cutoff_triggered:
            self.estop_active = False
            self.fault_reason = f"BMS 触发欠压/低电量保护 (SOC={self.bms.soc_pct:.1f}%)"

    def close(self) -> None:
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
