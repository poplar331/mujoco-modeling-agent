"""Differential drive forward and inverse velocity kinematics."""

from __future__ import annotations

import math


def wrap_angle(angle_rad: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (angle_rad + math.pi) % (2.0 * math.pi) - math.pi


def twist_to_wheel_speeds(
    linear_v: float,
    angular_w: float,
    wheel_radius_m: float = 0.035,
    track_width_m: float = 0.21,
) -> tuple[float, float]:
    """Convert chassis (v, omega) to (w_left, w_right) in rad/s."""
    v_left = linear_v - 0.5 * angular_w * track_width_m
    v_right = linear_v + 0.5 * angular_w * track_width_m
    return v_left / wheel_radius_m, v_right / wheel_radius_m


def wheel_speeds_to_twist(
    w_left: float,
    w_right: float,
    wheel_radius_m: float = 0.035,
    track_width_m: float = 0.21,
) -> tuple[float, float]:
    """Convert wheel angular velocities (rad/s) to chassis (v, omega)."""
    v_left = w_left * wheel_radius_m
    v_right = w_right * wheel_radius_m
    linear_v = 0.5 * (v_left + v_right)
    angular_w = (v_right - v_left) / track_width_m
    return linear_v, angular_w
