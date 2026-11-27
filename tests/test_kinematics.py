"""Unit tests for 4-DOF closed-form kinematics and differential-drive math."""

import math
import numpy as np
import pytest

from mujoco_modeling_agent.kinematics.arm_4dof import (
    ARM_PRESETS_RAD,
    forward_kinematics,
    interpolate_joints,
    inverse_kinematics,
)
from mujoco_modeling_agent.kinematics.diff_drive import twist_to_wheel_speeds, wheel_speeds_to_twist


def test_diff_drive_round_trip():
    for v, w in [(0.25, 0.0), (0.0, 1.2), (-0.18, -0.6)]:
        wl, wr = twist_to_wheel_speeds(v, w)
        v2, w2 = wheel_speeds_to_twist(wl, wr)
        assert math.isclose(v, v2, abs_tol=1e-9)
        assert math.isclose(w, w2, abs_tol=1e-9)


def test_4dof_fk_ik_round_trip():
    # Test top-down and angled grasp points across reachable workspace
    targets = [
        ((0.18, 0.0, -0.016), math.pi),
        ((0.20, 0.04, 0.010), math.pi),
        ((0.16, -0.05, 0.030), math.pi),
        ((0.22, 0.02, 0.080), math.radians(120.0)),
        ((0.14, 0.10, 0.050), math.radians(150.0)),
    ]
    for xyz, pitch in targets:
        q = inverse_kinematics(xyz, pitch)
        tcp, phi = forward_kinematics(q)
        assert np.linalg.norm(tcp - np.array(xyz)) < 1e-5
        assert abs((phi - pitch + math.pi) % (2 * math.pi) - math.pi) < 1e-5


def test_4dof_ik_rejects_unreachable():
    with pytest.raises(ValueError):
        inverse_kinematics((0.80, 0.0, 0.10), math.pi)


def test_quintic_interpolation_endpoints():
    q0 = ARM_PRESETS_RAD["stow"]
    q1 = ARM_PRESETS_RAD["ready"]
    traj = interpolate_joints(q0, q1, steps=40)
    assert traj.shape == (40, 4)
    assert np.allclose(traj[0], q0)
    assert np.allclose(traj[-1], q1)
