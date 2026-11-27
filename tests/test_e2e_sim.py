"""End-to-end MuJoCo physics tests: drive, turn, ToF stop, BMS cutoff, and Chinese dialogue pick & place."""

import math
import mujoco
import numpy as np

from mujoco_modeling_agent.agent.dialogue import DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend


def test_e2e_drive_turn_and_obstacle_stop():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    try:
        # 1. Forward 0.30 m
        res_move = ctrl.move_base(0.30)
        assert res_move.ok, res_move.message
        st = ctrl.read_state()
        assert abs(st.base.x_m - 0.30) < 0.03
        assert st.arm.is_stowed is True

        # 2. Turn left 90 deg
        res_turn = ctrl.turn_base(90.0)
        assert res_turn.ok, res_turn.message
        st2 = ctrl.read_state()
        assert abs(st2.base.yaw_deg - 90.0) < 4.0

        # 3. Reset and drive toward obstacle_box at x=0.95 -> should auto-stop before collision
        backend.reset()
        res_obs = ctrl.move_base(1.20)
        assert res_obs.ok is False
        assert res_obs.status == "OBSTACLE_STOP"
        st3 = ctrl.read_state()
        assert st3.base.x_m < 0.85
        assert st3.base.front_tof_m <= 0.17

        # 4. BMS low-battery cutoff blocks motion while read_state stays accessible
        backend.reset()
        ctrl.set_battery_level(8.0)
        res_low = ctrl.move_base(0.20)
        assert res_low.ok is False
        assert res_low.status == "SAFETY_BLOCKED"
        assert ctrl.read_state().energy.cutoff_triggered is True
    finally:
        backend.close()


def test_e2e_chinese_dialogue_pick_and_place():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    agent = DialogueAgent(controller=ctrl)
    try:
        reply = agent.handle_text("看看前面有什么，把红色方块抓起来放到蓝色垫子上，顺便告诉我还有多少电")
        assert "红色方块" in reply
        assert "蓝色垫子" in reply
        assert "3S 电池剩余" in reply

        # Verify red_cube physically moved near blue_pad (0.10, 0.45)
        bid = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_BODY, "red_cube")
        red_pos = backend.data.xpos[bid]
        dist_to_pad = math.hypot(float(red_pos[0]) - 0.10, float(red_pos[1]) - 0.45)
        assert dist_to_pad < 0.12, f"red_cube landed at {red_pos}, dist_to_pad={dist_to_pad:.3f} m"
    finally:
        backend.close()
