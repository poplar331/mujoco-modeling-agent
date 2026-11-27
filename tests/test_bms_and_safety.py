"""Unit tests for 3S Li-ion BMS energy model and SafetyGate boundaries."""

import numpy as np
import pytest

from mujoco_modeling_agent.energy.bms import BatteryBMSModel
from mujoco_modeling_agent.safety.gate import SafetyGate, SafetyViolation
from mujoco_modeling_agent.types import ArmState, BaseState, EnergyState, RobotState, SafetyStatus


def _dummy_state(soc: float = 90.0, tof_m: float = 1.5, estop: bool = False) -> RobotState:
    return RobotState(
        timestamp_s=0.0,
        backend="test",
        base=BaseState(x_m=0.0, y_m=0.0, yaw_deg=0.0, front_tof_m=tof_m),
        arm=ArmState(
            joint_angles_deg=[0.0, -35.0, 105.0, 40.0],
            tcp_in_base_m=[0.1, 0.0, 0.15],
            tcp_pitch_deg=110.0,
            gripper_opening_m=0.05,
            is_stowed=True,
        ),
        energy=EnergyState(
            soc_pct=soc,
            voltage_v=11.8 if soc > 15 else 9.7,
            current_a=0.5,
            power_w=5.5,
            consumed_wh=0.1,
            servo_temp_c=28.0,
            warning_low_battery=soc <= 20.0,
            cutoff_triggered=soc <= 10.0,
        ),
        safety=SafetyStatus(estop_active=estop, bms_cutoff=soc <= 10.0),
    )


def test_bms_discharge_and_cutoff():
    bms = BatteryBMSModel(initial_soc_pct=10.5)
    for _ in range(200):
        st = bms.step(
            dt=1.0,
            wheel_torques=np.array([1.2, 1.2]),
            wheel_vels=np.array([8.0, 8.0]),
            arm_torques=np.array([0.4, 0.8, 0.5, 0.2]),
            arm_vels=np.array([0.5, 0.5, 0.5, 0.5]),
            is_moving=True,
        )
    assert st.soc_pct < 10.5
    assert st.consumed_wh > 0.0
    assert st.warning_low_battery is True
    assert st.cutoff_triggered is True


def test_safety_gate_blocks_violations():
    gate = SafetyGate()
    st_ok = _dummy_state()
    assert gate.validate_move_base(0.5, 0.25, st_ok) == (0.5, 0.25)

    with pytest.raises(SafetyViolation):
        gate.validate_move_base(2.5, 0.25, st_ok)  # Exceeds 1.5 m max single move

    with pytest.raises(SafetyViolation):
        gate.validate_move_base(0.5, 0.80, st_ok)  # Exceeds 0.35 m/s max speed

    with pytest.raises(SafetyViolation):
        gate.validate_move_base(0.5, 0.20, _dummy_state(tof_m=0.10))  # Obstacle ahead

    with pytest.raises(SafetyViolation):
        gate.validate_move_base(0.3, 0.20, _dummy_state(soc=8.0))  # BMS cutoff

    with pytest.raises(SafetyViolation):
        gate.validate_move_base(0.3, 0.20, _dummy_state(estop=True))  # E-Stop active
