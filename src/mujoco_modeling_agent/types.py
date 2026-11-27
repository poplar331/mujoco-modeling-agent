"""Shared Pydantic data models for the mini mobile manipulator."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class BaseState(BaseModel):
    x_m: float
    y_m: float
    yaw_deg: float
    linear_vel_m_s: float = 0.0
    angular_vel_deg_s: float = 0.0
    front_tof_m: float = 2.0


class ArmState(BaseModel):
    joint_angles_deg: list[float] = Field(min_length=4, max_length=4)
    joint_currents_a: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    tcp_in_base_m: list[float] = Field(min_length=3, max_length=3)
    tcp_pitch_deg: float
    gripper_opening_m: float
    is_stowed: bool = False
    held_object: Optional[str] = None


class EnergyState(BaseModel):
    soc_pct: float
    voltage_v: float
    current_a: float
    power_w: float
    consumed_wh: float
    servo_temp_c: float
    warning_low_battery: bool = False
    cutoff_triggered: bool = False


class SafetyStatus(BaseModel):
    estop_active: bool = False
    obstacle_blocked: bool = False
    bms_cutoff: bool = False
    overcurrent_fault: bool = False
    fault_reason: Optional[str] = None


class RobotState(BaseModel):
    timestamp_s: float
    backend: str
    base: BaseState
    arm: ArmState
    energy: EnergyState
    safety: SafetyStatus


class SceneObject(BaseModel):
    name: str
    label_cn: str
    kind: Literal["graspable", "pad", "obstacle"]
    world_pos_m: list[float]
    rel_in_base_m: list[float]
    planar_distance_m: float
    bearing_deg: float


class ActionResult(BaseModel):
    ok: bool
    status: str
    message: str
    details: dict = Field(default_factory=dict)
