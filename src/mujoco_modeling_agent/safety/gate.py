"""Safety Gate & hardware manifest loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import yaml

from mujoco_modeling_agent.types import RobotState

DEFAULT_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "configs" / "device_manifest.yaml"


class SafetyViolation(ValueError):
    """Raised when a command violates hardware or energy safety boundaries."""


class SafetyGate:
    """Enforces MHS device_manifest limits before commands reach the actuator loop."""

    def __init__(self, manifest_path: Path | None = None) -> None:
        self.manifest_path = Path(manifest_path or DEFAULT_MANIFEST_PATH)
        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest: dict[str, Any] = yaml.safe_load(f)

        self.max_linear_speed = float(self.manifest["chassis"]["max_linear_speed_m_s"])
        self.max_angular_speed = float(self.manifest["chassis"]["max_angular_speed_deg_s"])
        self.max_single_move = float(self.manifest["chassis"]["max_single_move_m"])
        self.front_tof_stop = float(self.manifest["safety"]["front_tof_stop_m"])
        self.cutoff_soc = float(self.manifest["energy_bms"]["cutoff_soc_pct"])
        self.anti_tip_auto_stow = bool(self.manifest["safety"]["anti_tip_auto_stow"])

    def check_motion_allowed(self, state: RobotState) -> None:
        if state.safety.estop_active:
            raise SafetyViolation(
                f"急停状态生效中 ({state.safety.fault_reason or 'E-Stop'})，请先调用 reset_fault 复位。"
            )
        if state.safety.bms_cutoff or state.energy.soc_pct <= self.cutoff_soc:
            raise SafetyViolation(
                f"BMS 低电量硬保护已触发 (SOC={state.energy.soc_pct:.1f}% <= {self.cutoff_soc:.0f}%)，禁止运动，请先充电。"
            )

    def validate_move_base(self, distance_m: float, speed_m_s: float, state: RobotState) -> tuple[float, float]:
        self.check_motion_allowed(state)
        if abs(distance_m) > self.max_single_move:
            raise SafetyViolation(
                f"单次移动距离 {distance_m:.2f} m 超出安全上限 ±{self.max_single_move:.2f} m。"
            )
        if speed_m_s <= 0.0 or speed_m_s > self.max_linear_speed:
            raise SafetyViolation(
                f"线速度 {speed_m_s:.2f} m/s 超出安全范围 (0, {self.max_linear_speed:.2f}] m/s。"
            )
        if distance_m > 0.0 and state.base.front_tof_m < self.front_tof_stop:
            raise SafetyViolation(
                f"前方 {state.base.front_tof_m:.2f} m 处存在障碍物（安全阈值 {self.front_tof_stop:.2f} m），禁止前进。"
            )
        return float(distance_m), float(speed_m_s)

    def validate_turn_base(self, angle_deg: float, angular_speed_deg_s: float, state: RobotState) -> tuple[float, float]:
        self.check_motion_allowed(state)
        if abs(angle_deg) > 360.0:
            raise SafetyViolation(f"单次转向角度 {angle_deg:.1f}° 超出 [-360, 360]°。")
        if angular_speed_deg_s <= 0.0 or angular_speed_deg_s > self.max_angular_speed:
            raise SafetyViolation(
                f"角速度 {angular_speed_deg_s:.1f} deg/s 超出安全范围 (0, {self.max_angular_speed:.1f}] deg/s。"
            )
        return float(angle_deg), float(angular_speed_deg_s)
