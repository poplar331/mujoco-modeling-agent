"""Closed-form 4-DOF serial arm kinematics, quintic interpolation, and presets."""

from __future__ import annotations

import math
from typing import Iterable
import numpy as np

# Geometry matching configs/device_manifest.yaml & assets/mjcf/mujoco_modeling_agent.xml
SHOULDER_OFFSET_IN_BASE = np.array([0.04, 0.0, 0.090], dtype=float)
L2 = 0.120
L3 = 0.110
L4 = 0.075

JOINT_LIMITS_RAD = [
    (math.radians(-150.0), math.radians(150.0)),  # J1: arm_yaw
    (math.radians(-100.0), math.radians(100.0)),  # J2: arm_shoulder
    (math.radians(-135.0), math.radians(135.0)),  # J3: arm_elbow
    (math.radians(-135.0), math.radians(135.0)),  # J4: arm_wrist_pitch
]

ARM_PRESETS_RAD: dict[str, np.ndarray] = {
    "home": np.array([0.0, 0.0, 0.0, 0.0], dtype=float),
    # Compact low-CG pose for driving without tipping
    "stow": np.radians([0.0, -35.0, 105.0, 40.0]),
    # Compact upright pose while holding a grasped object
    "carry": np.radians([0.0, -15.0, 70.0, 125.0]),
    # Ready to inspect / approach in front
    "ready": np.radians([0.0, 20.0, 55.0, 105.0]),
}


def within_limits(q: Iterable[float], tol: float = 1e-4) -> bool:
    """Check whether all 4 joint angles lie inside configured limits."""
    q_arr = np.asarray(list(q), dtype=float)
    if q_arr.shape != (4,):
        return False
    for val, (lo, hi) in zip(q_arr, JOINT_LIMITS_RAD):
        if val < lo - tol or val > hi + tol:
            return False
    return True


def forward_kinematics(q: Iterable[float]) -> tuple[np.ndarray, float]:
    """Compute TCP position in base_link frame (m) and cumulative pitch phi (rad).

    At q = [0, 0, 0, 0], the arm points straight up (+Z), so phi = q2 + q3 + q4 = 0.
    For a top-down grasp pointing along -Z, phi = pi.
    """
    q1, q2, q3, q4 = [float(v) for v in q]
    phi = q2 + q3 + q4
    r = L2 * math.sin(q2) + L3 * math.sin(q2 + q3) + L4 * math.sin(phi)
    dz = L2 * math.cos(q2) + L3 * math.cos(q2 + q3) + L4 * math.cos(phi)

    x = SHOULDER_OFFSET_IN_BASE[0] + math.cos(q1) * r
    y = SHOULDER_OFFSET_IN_BASE[1] + math.sin(q1) * r
    z = SHOULDER_OFFSET_IN_BASE[2] + dz
    return np.array([x, y, z], dtype=float), phi


def inverse_kinematics(
    target_xyz: Iterable[float],
    pitch_rad: float = math.pi,
) -> np.ndarray:
    """Exact closed-form 4-DOF IK with elbow-up primary and elbow-down fallback.

    Raises ValueError if target is unreachable or violates joint limits.
    """
    tx, ty, tz = [float(v) for v in target_xyz]
    dx = tx - SHOULDER_OFFSET_IN_BASE[0]
    dy = ty - SHOULDER_OFFSET_IN_BASE[1]
    dz = tz - SHOULDER_OFFSET_IN_BASE[2]

    r = math.hypot(dx, dy)
    q1_candidates: list[float] = []
    if r < 1e-6:
        q1_candidates.append(0.0)
    else:
        q1_main = math.atan2(dy, dx)
        q1_candidates.append(q1_main)
        # Also allow backward yaw if target is behind shoulder
        q1_alt = q1_main - math.pi if q1_main > 0 else q1_main + math.pi
        q1_candidates.append(q1_alt)

    solutions: list[np.ndarray] = []
    for idx_q1, q1 in enumerate(q1_candidates):
        r_signed = r if idx_q1 == 0 else -r
        r_w = r_signed - L4 * math.sin(pitch_rad)
        z_w = dz - L4 * math.cos(pitch_rad)
        d_sq = r_w * r_w + z_w * z_w
        cos_q3 = (d_sq - L2 * L2 - L3 * L3) / (2.0 * L2 * L3)
        if abs(cos_q3) > 1.0 + 1e-6:
            continue
        cos_q3 = max(-1.0, min(1.0, cos_q3))

        # Try elbow-up (q3 > 0) first so forearm stays above workspace, then elbow-down
        for sign in (1.0, -1.0):
            q3 = sign * math.acos(cos_q3)
            q2 = math.atan2(r_w, z_w) - math.atan2(L3 * math.sin(q3), L2 + L3 * math.cos(q3))
            q4 = pitch_rad - q2 - q3
            # Normalize q4 into [-pi, pi] if equivalent
            q4 = (q4 + math.pi) % (2.0 * math.pi) - math.pi
            cand = np.array([q1, q2, q3, q4], dtype=float)
            if within_limits(cand):
                solutions.append(cand)

    if not solutions:
        raise ValueError(
            f"Target {target_xyz} with pitch {math.degrees(pitch_rad):.1f} deg "
            "is unreachable or exceeds 4-DOF joint limits."
        )
    return solutions[0]


def interpolate_joints(
    q_start: Iterable[float],
    q_end: Iterable[float],
    steps: int,
) -> np.ndarray:
    """Generate a smooth quintic (minimum-jerk) joint trajectory of shape (steps, 4)."""
    q0 = np.asarray(list(q_start), dtype=float)
    q1 = np.asarray(list(q_end), dtype=float)
    if steps <= 1:
        return q1.reshape(1, -1)
    s = np.linspace(0.0, 1.0, steps)
    tau = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    return q0[None, :] + tau[:, None] * (q1 - q0)[None, :]
