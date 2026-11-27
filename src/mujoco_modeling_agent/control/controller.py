"""High-level mobile manipulator controller (base PID + 4-DOF arm + pick/place)."""

from __future__ import annotations

import math
from typing import Iterable, Optional
import numpy as np

from mujoco_modeling_agent.hal.base import RobotBackend
from mujoco_modeling_agent.kinematics.arm_4dof import (
    ARM_PRESETS_RAD,
    interpolate_joints,
    inverse_kinematics,
)
from mujoco_modeling_agent.kinematics.diff_drive import twist_to_wheel_speeds, wrap_angle
from mujoco_modeling_agent.modeling.scene_builder import MODELING_OPTIONS, ModeledObject
from mujoco_modeling_agent.safety.gate import SafetyGate, SafetyViolation
from mujoco_modeling_agent.types import ActionResult, RobotState, SceneObject

OBJECT_ALIASES: dict[str, str] = {
    "red_cube": "red_cube",
    "红色方块": "red_cube",
    "红方块": "red_cube",
    "红块": "red_cube",
    "green_cylinder": "green_cylinder",
    "绿色圆柱": "green_cylinder",
    "绿圆柱": "green_cylinder",
    "yellow_cube": "yellow_cube",
    "黄色方块": "yellow_cube",
    "黄方块": "yellow_cube",
    "黄块": "yellow_cube",
    "blue_pad": "blue_pad",
    "蓝色垫子": "blue_pad",
    "蓝垫子": "blue_pad",
    "home_pad": "home_pad",
    "原点": "home_pad",
    "原点区域": "home_pad",
    "obstacle_box": "obstacle_box",
    "障碍物": "obstacle_box",
}


class RobotController:
    """Coordinated base + 4-DOF arm controller sitting above HAL and SafetyGate."""

    def __init__(self, backend: RobotBackend, gate: Optional[SafetyGate] = None) -> None:
        self.backend = backend
        self.gate = gate or SafetyGate()

    def read_manifest(self) -> dict:
        return self.gate.manifest

    def read_state(self) -> RobotState:
        return self.backend.read_state()

    def scan_scene(self) -> list[SceneObject]:
        return self.backend.scan_scene()

    def _step_n(self, steps: int) -> None:
        for _ in range(steps):
            self.backend.step()

    def _current_arm_rad(self) -> np.ndarray:
        return np.radians(self.backend.read_state().arm.joint_angles_deg)

    def _move_arm_joints(self, q_target: Iterable[float], duration_s: float = 0.6) -> None:
        q_start = self._current_arm_rad()
        steps = max(10, int(duration_s / self.backend.control_dt))
        traj = interpolate_joints(q_start, q_target, steps)
        for q_step in traj:
            state = self.backend.read_state()
            if state.safety.estop_active or state.safety.bms_cutoff:
                break
            self.backend.set_arm_targets(q_step)
            self.backend.step()
        self._step_n(12)

    def _ensure_safe_arm_for_drive(self) -> None:
        if not self.gate.anti_tip_auto_stow:
            return
        state = self.backend.read_state()
        if state.arm.is_stowed:
            return
        target_preset = "carry" if state.arm.held_object else "stow"
        self._move_arm_joints(ARM_PRESETS_RAD[target_preset], duration_s=0.45)

    def set_arm_preset(self, preset: str) -> ActionResult:
        key = preset.strip().lower()
        if key not in ARM_PRESETS_RAD:
            return ActionResult(
                ok=False,
                status="INVALID_PRESET",
                message=f"未知机械臂预设姿态 '{preset}'，可选: {list(ARM_PRESETS_RAD.keys())}",
            )
        try:
            self.gate.check_motion_allowed(self.backend.read_state())
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        self._move_arm_joints(ARM_PRESETS_RAD[key], duration_s=0.55)
        return ActionResult(
            ok=True,
            status="OK",
            message=f"机械臂已切换至预设姿态 '{key}'。",
            details={"preset": key},
        )

    def move_arm_to(
        self,
        x_m: float,
        y_m: float,
        z_m: float,
        pitch_deg: float = 180.0,
        duration_s: float = 0.65,
    ) -> ActionResult:
        try:
            self.gate.check_motion_allowed(self.backend.read_state())
            q_sol = inverse_kinematics((x_m, y_m, z_m), math.radians(pitch_deg))
        except (SafetyViolation, ValueError) as exc:
            return ActionResult(ok=False, status="IK_OR_SAFETY_ERROR", message=str(exc))

        self._move_arm_joints(q_sol, duration_s=duration_s)
        state = self.backend.read_state()
        return ActionResult(
            ok=True,
            status="OK",
            message=f"机械臂末端已移动至基座坐标 ({x_m:.3f}, {y_m:.3f}, {z_m:.3f}) m。",
            details={"tcp_in_base_m": state.arm.tcp_in_base_m},
        )

    def set_gripper(self, action: str) -> ActionResult:
        try:
            self.gate.check_motion_allowed(self.backend.read_state())
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        act = action.strip().lower()
        if act in ("open", "打开", "张开"):
            opening = 0.058
        elif act in ("close", "关闭", "闭合", "抓紧"):
            opening = 0.0
        else:
            return ActionResult(ok=False, status="INVALID_ARG", message=f"不支持的夹爪动作: {action}")

        self.backend.set_gripper_opening(opening)
        self._step_n(35)
        return ActionResult(
            ok=True,
            status="OK",
            message=f"夹爪已{'张开' if opening > 0 else '闭合'}。",
            details={"opening_m": self.backend.read_state().arm.gripper_opening_m},
        )

    def move_base(self, distance_m: float, speed_m_s: float = 0.22) -> ActionResult:
        state0 = self.backend.read_state()
        try:
            distance_m, speed_m_s = self.gate.validate_move_base(distance_m, speed_m_s, state0)
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        self._ensure_safe_arm_for_drive()
        state0 = self.backend.read_state()
        x0, y0 = state0.base.x_m, state0.base.y_m
        yaw0 = math.radians(state0.base.yaw_deg)

        max_steps = int((abs(distance_m) / max(speed_m_s, 0.05) + 3.5) / self.backend.control_dt)
        stopped_by_obstacle = False
        traveled = 0.0

        for _ in range(max_steps):
            st = self.backend.read_state()
            if st.safety.estop_active or st.safety.bms_cutoff:
                self.backend.set_wheel_velocities(0.0, 0.0)
                return ActionResult(
                    ok=False,
                    status="SAFETY_ABORT",
                    message=st.safety.fault_reason or "运动中触发安全保护已停机。",
                    details={"traveled_m": round(traveled, 3)},
                )

            if distance_m > 0.0 and st.base.front_tof_m < self.gate.front_tof_stop:
                stopped_by_obstacle = True
                break

            dx = st.base.x_m - x0
            dy = st.base.y_m - y0
            traveled = dx * math.cos(yaw0) + dy * math.sin(yaw0)
            rem = distance_m - traveled
            if abs(rem) < 0.006:
                break

            v_cmd = max(-speed_m_s, min(speed_m_s, 2.6 * rem))
            if abs(rem) > 0.015 and abs(v_cmd) < 0.06:
                v_cmd = math.copysign(0.06, rem)

            yaw_cur = math.radians(st.base.yaw_deg)
            yaw_err = wrap_angle(yaw0 - yaw_cur)
            omega_cmd = max(-1.0, min(1.0, 2.2 * yaw_err))
            w_l, w_r = twist_to_wheel_speeds(v_cmd, omega_cmd)
            self.backend.set_wheel_velocities(w_l, w_r)
            self.backend.step()

        self.backend.set_wheel_velocities(0.0, 0.0)
        self._step_n(20)
        st_end = self.backend.read_state()
        final_dist = (st_end.base.x_m - x0) * math.cos(yaw0) + (st_end.base.y_m - y0) * math.sin(yaw0)

        if stopped_by_obstacle:
            return ActionResult(
                ok=False,
                status="OBSTACLE_STOP",
                message=(
                    f"前方 {st_end.base.front_tof_m:.2f} m 检测到障碍物，已自动刹停！"
                    f"本次实际前行 {final_dist:.3f} m。"
                ),
                details={"traveled_m": round(final_dist, 3), "front_tof_m": st_end.base.front_tof_m},
            )

        direction = "前进" if distance_m >= 0 else "后退"
        return ActionResult(
            ok=True,
            status="OK",
            message=f"底盘已{direction} {abs(final_dist):.3f} m（目标 {abs(distance_m):.3f} m）。",
            details={"traveled_m": round(final_dist, 3), "x_m": st_end.base.x_m, "y_m": st_end.base.y_m},
        )

    def turn_base(self, angle_deg: float, angular_speed_deg_s: float = 60.0) -> ActionResult:
        state0 = self.backend.read_state()
        try:
            angle_deg, angular_speed_deg_s = self.gate.validate_turn_base(
                angle_deg, angular_speed_deg_s, state0
            )
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        self._ensure_safe_arm_for_drive()
        target_rad = math.radians(angle_deg)
        max_omega = math.radians(angular_speed_deg_s)

        st0 = self.backend.read_state()
        prev_yaw = math.radians(st0.base.yaw_deg)
        accum_yaw = 0.0
        max_steps = int((abs(angle_deg) / max(angular_speed_deg_s, 15.0) + 3.0) / self.backend.control_dt)

        for _ in range(max_steps):
            st = self.backend.read_state()
            if st.safety.estop_active or st.safety.bms_cutoff:
                self.backend.set_wheel_velocities(0.0, 0.0)
                return ActionResult(
                    ok=False,
                    status="SAFETY_ABORT",
                    message=st.safety.fault_reason or "转向中触发安全保护已停机。",
                    details={"turned_deg": round(math.degrees(accum_yaw), 2)},
                )

            cur_yaw = math.radians(st.base.yaw_deg)
            accum_yaw += wrap_angle(cur_yaw - prev_yaw)
            prev_yaw = cur_yaw

            rem = target_rad - accum_yaw
            if abs(rem) < math.radians(1.2):
                break

            omega_cmd = max(-max_omega, min(max_omega, 3.0 * rem))
            if abs(rem) > math.radians(3.0) and abs(omega_cmd) < math.radians(18.0):
                omega_cmd = math.copysign(math.radians(18.0), rem)

            w_l, w_r = twist_to_wheel_speeds(0.0, omega_cmd)
            self.backend.set_wheel_velocities(w_l, w_r)
            self.backend.step()

        self.backend.set_wheel_velocities(0.0, 0.0)
        self._step_n(20)
        turned_deg = math.degrees(accum_yaw)
        direction = "左转" if angle_deg >= 0 else "右转"
        return ActionResult(
            ok=True,
            status="OK",
            message=f"底盘已{direction} {abs(turned_deg):.1f}°（当前朝向 {self.backend.read_state().base.yaw_deg:.1f}°）。",
            details={"turned_deg": round(turned_deg, 2), "yaw_deg": self.backend.read_state().base.yaw_deg},
        )

    def _resolve_object(self, name_or_alias: str) -> Optional[SceneObject]:
        key = OBJECT_ALIASES.get(name_or_alias.strip(), name_or_alias.strip())
        for obj in self.scan_scene():
            if obj.name == key or obj.label_cn == name_or_alias.strip():
                return obj
        return None

    def _approach_target(self, canonical_name: str, desired_dist_m: float = 0.195) -> Optional[ActionResult]:
        for _ in range(2):
            obj = self._resolve_object(canonical_name)
            if obj is None:
                return ActionResult(ok=False, status="NOT_FOUND", message=f"未找到目标 '{canonical_name}'。")
            if abs(obj.bearing_deg) > 6.0:
                res = self.turn_base(obj.bearing_deg)
                if not res.ok:
                    return res
                obj = self._resolve_object(canonical_name)
                if obj is None:
                    return ActionResult(ok=False, status="NOT_FOUND", message=f"未找到目标 '{canonical_name}'。")

            delta = obj.planar_distance_m - desired_dist_m
            if abs(delta) > 0.025:
                # Split into chunks <= max_single_move if needed
                step_d = max(-1.2, min(1.2, delta))
                res = self.move_base(step_d)
                if not res.ok:
                    return res
            else:
                break
        return None

    def pick_object(self, object_name: str) -> ActionResult:
        try:
            self.gate.check_motion_allowed(self.backend.read_state())
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        obj = self._resolve_object(object_name)
        if obj is None or obj.kind != "graspable":
            return ActionResult(
                ok=False,
                status="NOT_GRASPABLE",
                message=f"未找到可抓取物体 '{object_name}'。",
            )

        err = self._approach_target(obj.name, desired_dist_m=0.195)
        if err is not None:
            return err

        obj = self._resolve_object(obj.name)
        assert obj is not None
        dx_b, dy_b, _ = obj.rel_in_base_m
        # World center z minus base_link z (0.035)
        z_grasp = max(-0.020, obj.world_pos_m[2] - 0.035)

        try:
            q_pre = inverse_kinematics((dx_b, dy_b, z_grasp + 0.085), math.pi)
            q_grasp = inverse_kinematics((dx_b, dy_b, z_grasp), math.pi)
            q_lift = inverse_kinematics((dx_b, dy_b, z_grasp + 0.110), math.pi)
        except ValueError as exc:
            return ActionResult(ok=False, status="UNREACHABLE", message=f"抓取逆解失败: {exc}")

        self.backend.set_gripper_opening(0.058)
        self._step_n(20)
        self._move_arm_joints(q_pre, duration_s=0.55)
        self._move_arm_joints(q_grasp, duration_s=0.45)

        # Close gripper and build clamping force
        self.backend.set_gripper_opening(0.0)
        self._step_n(45)

        self._move_arm_joints(q_lift, duration_s=0.55)
        self._move_arm_joints(ARM_PRESETS_RAD["carry"], duration_s=0.55)

        st = self.backend.read_state()
        held = st.arm.held_object
        if held == obj.name:
            return ActionResult(
                ok=True,
                status="OK",
                message=f"已成功抓起 {obj.label_cn} ({obj.name}) 并收至携带姿态。",
                details={"held_object": held},
            )
        return ActionResult(
            ok=False,
            status="GRASP_MISSED",
            message=f"尝试抓取 {obj.label_cn} 后未检测到稳定夹持 (held={held})。",
            details={"held_object": held},
        )

    def place_object(self, target_name: str = "blue_pad") -> ActionResult:
        try:
            self.gate.check_motion_allowed(self.backend.read_state())
        except SafetyViolation as exc:
            return ActionResult(ok=False, status="SAFETY_BLOCKED", message=str(exc))

        target = self._resolve_object(target_name)
        if target is None:
            return ActionResult(ok=False, status="NOT_FOUND", message=f"未找到放置目标 '{target_name}'。")

        err = self._approach_target(target.name, desired_dist_m=0.200)
        if err is not None:
            return err

        target = self._resolve_object(target.name)
        assert target is not None
        dx_b, dy_b, _ = target.rel_in_base_m

        try:
            q_above = inverse_kinematics((dx_b, dy_b, 0.070), math.pi)
            q_place = inverse_kinematics((dx_b, dy_b, 0.005), math.pi)
        except ValueError as exc:
            return ActionResult(ok=False, status="UNREACHABLE", message=f"放置逆解失败: {exc}")

        self._move_arm_joints(q_above, duration_s=0.55)
        self._move_arm_joints(q_place, duration_s=0.45)
        self.backend.set_gripper_opening(0.058)
        self._step_n(30)
        self._move_arm_joints(q_above, duration_s=0.45)
        self._move_arm_joints(ARM_PRESETS_RAD["stow"], duration_s=0.50)

        return ActionResult(
            ok=True,
            status="OK",
            message=f"已将物体放置到 {target.label_cn} ({target.name}) 并收臂。",
            details={"target": target.name},
        )

    def emergency_stop(self, reason: str = "用户触发急停") -> ActionResult:
        self.backend.emergency_stop(reason)
        return ActionResult(ok=True, status="ESTOP", message=f"已触发急停：{reason}。")

    def reset_fault(self) -> ActionResult:
        ok = self.backend.reset_fault()
        st = self.backend.read_state()
        if ok:
            return ActionResult(ok=True, status="OK", message="故障已复位，系统恢复待命。")
        return ActionResult(
            ok=False,
            status="RESET_DENIED",
            message=st.safety.fault_reason or "无法复位故障。",
        )

    def set_battery_level(self, soc_pct: float) -> ActionResult:
        self.backend.set_battery_soc(soc_pct)
        st = self.backend.read_state()
        return ActionResult(
            ok=True,
            status="OK",
            message=f"虚拟 3S 电池电量已设为 {st.energy.soc_pct:.1f}% ({st.energy.voltage_v:.2f} V)。",
            details=st.energy.model_dump(),
        )

    def _require_scene_builder(self):
        builder = getattr(self.backend, "scene_builder", None)
        if builder is None:
            raise RuntimeError("当前硬件后端不支持 MuJoCo 动态建模。")
        return builder

    def list_modeling_options(self) -> dict:
        builder = self._require_scene_builder()
        return {
            **MODELING_OPTIONS,
            "active_template": builder.active_template,
            "dynamic_objects": [o.model_dump() for o in builder.objects.values()],
        }

    def add_modeled_object(
        self,
        name: str,
        kind: str = "graspable",
        modeling_mode: str = "mesh",
        shape: str = "chamfered_cube",
        x_m: float = 0.45,
        y_m: float = 0.20,
        size_m: float = 0.019,
        color: str = "purple",
        label_cn: str = "",
    ) -> ActionResult:
        try:
            builder = self._require_scene_builder()
            obj = ModeledObject(
                name=name,
                label_cn=label_cn or name,
                kind=kind,  # type: ignore[arg-type]
                modeling_mode=modeling_mode,  # type: ignore[arg-type]
                shape=shape,
                x_m=x_m,
                y_m=y_m,
                size_m=size_m,
                color=color,
            )
            created = builder.add_object(obj)
            self.backend.reload_from_builder()
            return ActionResult(
                ok=True,
                status="OK",
                message=(
                    f"已使用 {created.modeling_mode} 模式在 ({created.x_m:.2f}, {created.y_m:.2f}) "
                    f"建模 {created.label_cn} ({created.name}, {created.shape}, {created.color})。"
                ),
                details=created.model_dump(),
            )
        except Exception as exc:
            return ActionResult(ok=False, status="MODELING_ERROR", message=f"建模失败: {exc}")

    def remove_modeled_object(self, name: str) -> ActionResult:
        try:
            builder = self._require_scene_builder()
            removed = builder.remove_object(name)
            if not removed:
                return ActionResult(
                    ok=False,
                    status="NOT_FOUND",
                    message=f"未在动态建模列表中找到 '{name}'。",
                )
            self.backend.reload_from_builder()
            return ActionResult(
                ok=True,
                status="OK",
                message=f"已从 MuJoCo 场景移除 '{name}' 并重载物理模型。",
            )
        except Exception as exc:
            return ActionResult(ok=False, status="MODELING_ERROR", message=f"移除失败: {exc}")

    def apply_scene_template(self, template_name: str = "default") -> ActionResult:
        try:
            builder = self._require_scene_builder()
            items = builder.apply_template(template_name)
            self.backend.reload_from_builder()
            return ActionResult(
                ok=True,
                status="OK",
                message=f"已切换场景模板 '{builder.active_template}'（共 {len(items)} 个动态建模物体）。",
                details={
                    "template": builder.active_template,
                    "objects": [i.name for i in items],
                },
            )
        except Exception as exc:
            return ActionResult(ok=False, status="MODELING_ERROR", message=f"模板切换失败: {exc}")

    def export_scene_mjcf(self) -> str:
        builder = self._require_scene_builder()
        return builder.build_xml()
