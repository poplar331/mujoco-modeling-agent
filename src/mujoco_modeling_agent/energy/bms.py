"""Virtual 3S Li-ion Battery Management System (BMS) & thermal estimator."""

from __future__ import annotations

import numpy as np
from mujoco_modeling_agent.types import EnergyState


class BatteryBMSModel:
    """Simulates a 3S 11.1V 2200mAh Li-ion pack + INA226 power monitor."""

    def __init__(
        self,
        capacity_wh: float = 24.42,
        internal_resistance_ohm: float = 0.12,
        logic_rail_power_w: float = 2.5,
        warning_soc_pct: float = 20.0,
        cutoff_soc_pct: float = 10.0,
        cutoff_voltage_v: float = 9.6,
        initial_soc_pct: float = 95.0,
    ) -> None:
        self.capacity_wh = capacity_wh
        self.internal_resistance_ohm = internal_resistance_ohm
        self.logic_rail_power_w = logic_rail_power_w
        self.warning_soc_pct = warning_soc_pct
        self.cutoff_soc_pct = cutoff_soc_pct
        self.cutoff_voltage_v = cutoff_voltage_v

        self.soc_pct = float(initial_soc_pct)
        self.consumed_wh = 0.0
        self.servo_temp_c = 28.0
        self.last_power_w = logic_rail_power_w
        self.last_current_a = logic_rail_power_w / self._open_circuit_voltage(self.soc_pct)
        self.last_voltage_v = self._open_circuit_voltage(self.soc_pct)
        self.cutoff_triggered = self.soc_pct <= self.cutoff_soc_pct

    @staticmethod
    def _open_circuit_voltage(soc_pct: float) -> float:
        s = max(0.0, min(100.0, soc_pct)) / 100.0
        # Smooth 3S Li-ion discharge curve: 9.6V (0%) -> 11.1V (50%) -> 12.6V (100%)
        return 9.6 + 2.4 * (s ** 0.7) + 0.6 * (s ** 3.0)

    def set_soc(self, soc_pct: float) -> None:
        """Manually set battery SOC (useful for testing low-battery safety cutoffs)."""
        self.soc_pct = max(0.0, min(100.0, float(soc_pct)))
        ocv = self._open_circuit_voltage(self.soc_pct)
        self.last_voltage_v = ocv - self.last_current_a * self.internal_resistance_ohm
        self.cutoff_triggered = (
            self.soc_pct <= self.cutoff_soc_pct or self.last_voltage_v <= self.cutoff_voltage_v
        )

    def step(
        self,
        dt: float,
        wheel_torques: np.ndarray,
        wheel_vels: np.ndarray,
        arm_torques: np.ndarray,
        arm_vels: np.ndarray,
        is_moving: bool = False,
    ) -> EnergyState:
        """Advance electrical & thermal state by dt seconds."""
        mech_wheels = float(np.sum(np.abs(wheel_torques * wheel_vels)))
        mech_arm = float(np.sum(np.abs(arm_torques * arm_vels)))
        # Servo holding + driver inefficiency losses
        quiescent_actuators_w = 1.8 if is_moving else 0.7
        electrical_actuators_w = (mech_wheels + mech_arm) / 0.72 + quiescent_actuators_w
        total_power_w = self.logic_rail_power_w + electrical_actuators_w

        ocv = self._open_circuit_voltage(self.soc_pct)
        current_a = total_power_w / max(ocv, 8.5)
        terminal_v = max(8.5, ocv - current_a * self.internal_resistance_ohm)

        d_wh = total_power_w * (dt / 3600.0)
        self.consumed_wh += d_wh
        self.soc_pct = max(0.0, self.soc_pct - (d_wh / self.capacity_wh) * 100.0)

        # First-order lumped thermal model for bus servos
        ambient_c = 25.0
        heat_in = 0.35 * (mech_arm + 0.3 * float(np.sum(np.abs(arm_torques))))
        d_temp = (heat_in - 0.04 * (self.servo_temp_c - ambient_c)) * dt
        self.servo_temp_c = max(ambient_c, min(85.0, self.servo_temp_c + d_temp))

        self.last_power_w = total_power_w
        self.last_current_a = current_a
        self.last_voltage_v = terminal_v
        if self.soc_pct <= self.cutoff_soc_pct or terminal_v <= self.cutoff_voltage_v:
            self.cutoff_triggered = True

        return self.get_state()

    def get_state(self) -> EnergyState:
        return EnergyState(
            soc_pct=round(self.soc_pct, 2),
            voltage_v=round(self.last_voltage_v, 3),
            current_a=round(self.last_current_a, 3),
            power_w=round(self.last_power_w, 2),
            consumed_wh=round(self.consumed_wh, 4),
            servo_temp_c=round(self.servo_temp_c, 2),
            warning_low_battery=self.soc_pct <= self.warning_soc_pct,
            cutoff_triggered=self.cutoff_triggered,
        )
