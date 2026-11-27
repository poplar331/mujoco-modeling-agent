"""Tests for optional MuJoCo scene modeling (primitive, STL mesh, templates, dialogue, and Web API)."""

from __future__ import annotations

import math

import mujoco
from starlette.testclient import TestClient

from mujoco_modeling_agent.agent.dialogue import DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend
from mujoco_modeling_agent.ui.web_app import create_web_app


def test_primitive_and_mesh_modeling_plus_pick():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    try:
        # 1. Primitive modeling
        res_prim = ctrl.add_modeled_object(
            name="blue_box_test",
            label_cn="测试蓝块",
            kind="graspable",
            modeling_mode="primitive",
            shape="box",
            x_m=0.42,
            y_m=-0.22,
            size_m=0.019,
            color="blue",
        )
        assert res_prim.ok, res_prim.message
        names = [o.name for o in ctrl.scan_scene()]
        assert "blue_box_test" in names

        # 2. Mesh modeling & end-to-end pick & place onto blue_pad
        res_mesh = ctrl.add_modeled_object(
            name="purple_cube",
            label_cn="紫色方块",
            kind="graspable",
            modeling_mode="mesh",
            shape="chamfered_cube",
            x_m=0.42,
            y_m=0.18,
            size_m=0.019,
            color="purple",
        )
        assert res_mesh.ok, res_mesh.message
        res_pick = ctrl.pick_object("purple_cube")
        assert res_pick.ok, res_pick.message
        res_place = ctrl.place_object("blue_pad")
        assert res_place.ok, res_place.message

        bid = mujoco.mj_name2id(backend.model, mujoco.mjtObj.mjOBJ_BODY, "purple_cube")
        pos = backend.data.xpos[bid]
        assert math.hypot(float(pos[0]) - 0.10, float(pos[1]) - 0.45) < 0.14

        # 3. Safety bounds reject out-of-range or origin-colliding coordinates
        res_bad = ctrl.add_modeled_object(name="bad_origin", x_m=0.05, y_m=0.05)
        assert res_bad.ok is False
        assert res_bad.status == "MODELING_ERROR"

        # 4. Remove object
        res_rm = ctrl.remove_modeled_object("blue_box_test")
        assert res_rm.ok, res_rm.message
        assert "blue_box_test" not in [o.name for o in ctrl.scan_scene()]
    finally:
        backend.close()


def test_scene_templates_and_offline_dialogue():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    agent = DialogueAgent(controller=ctrl, provider="offline")
    try:
        opts_reply = agent.handle_text("有哪些建模方式")
        assert "mesh" in opts_reply and "primitive" in opts_reply

        tpl_reply = agent.handle_text("切换成多物体分拣模板")
        assert "sorting_station" in tpl_reply
        names = [o.name for o in ctrl.scan_scene()]
        assert "purple_cube" in names and "cyan_canister" in names and "green_pad" in names

        add_reply = agent.handle_text("用原语建模在 (0.45, 0.25) 放一个橙色球")
        assert "primitive" in add_reply

        reset_reply = agent.handle_text("重置场景模型")
        assert "default" in reset_reply
        assert "purple_cube" not in [o.name for o in ctrl.scan_scene()]
    finally:
        backend.close()


def test_web_modeling_endpoints():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    agent = DialogueAgent(controller=ctrl, provider="offline")
    app = create_web_app(controller=ctrl, agent=agent)
    try:
        with TestClient(app) as client:
            r_opts = client.get("/api/modeling/options")
            assert r_opts.status_code == 200
            assert len(r_opts.json()["modeling_modes"]) == 2

            r_add = client.post(
                "/api/modeling/add",
                json={
                    "name": "web_canister",
                    "modeling_mode": "mesh",
                    "kind": "graspable",
                    "shape": "canister",
                    "color": "cyan",
                    "x_m": 0.44,
                    "y_m": -0.15,
                },
            )
            assert r_add.status_code == 200
            assert r_add.json()["ok"] is True

            r_exp = client.get("/api/modeling/export")
            assert r_exp.status_code == 200
            assert "web_canister" in r_exp.json()["xml"]

            r_tpl = client.post("/api/modeling/template", json={"template_name": "obstacle_course"})
            assert r_tpl.status_code == 200
            assert "obstacle_course" in r_tpl.json()["message"]

            r_rm = client.post("/api/modeling/remove", json={"name": "crate_left"})
            assert r_rm.status_code == 200
    finally:
        backend.close()
