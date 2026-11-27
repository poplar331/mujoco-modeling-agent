"""Unit tests for DialogueAgent provider selection, runtime switching, and mocked tool_calls."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from mujoco_modeling_agent.agent.dialogue import DialogueAgent, _build_tool_specs
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend


def test_default_provider_is_offline_and_switches(monkeypatch):
    monkeypatch.delenv("ROBOT_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("USE_LLM_AGENT", raising=False)
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    try:
        agent = DialogueAgent(ctrl)
        assert agent.provider == "offline"
        assert "offline" in agent.describe_provider()

        msg_ds = agent.set_provider("deepseek")
        assert agent.provider == "deepseek"
        assert "deepseek" in msg_ds

        msg_bad = agent.set_provider("unknown_provider")
        assert "不支持" in msg_bad
        assert agent.provider == "deepseek"

        msg_off = agent.set_provider("offline")
        assert agent.provider == "offline"
        assert "offline" in msg_off

        reply = agent.handle_text("还有多少电")
        assert "3S 电池剩余" in reply
    finally:
        backend.close()


def test_mocked_deepseek_multi_step_tool_calls(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test-dummy")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    agent = DialogueAgent(ctrl, provider="deepseek")

    # Round 1: model requests turn_base and read_robot_state; Round 2: model returns final text
    responses = [
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "turn_base",
                                    "arguments": json.dumps({"angle_deg": 45.0}),
                                },
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {
                                    "name": "read_robot_state",
                                    "arguments": "{}",
                                },
                            },
                        ],
                    }
                }
            ]
        },
        {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "已左转 45 度，并确认电池电量正常。",
                    }
                }
            ]
        },
    ]
    captured_payloads = []

    def fake_urlopen(req, timeout=30):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        resp_obj = MagicMock()
        resp_obj.read.return_value = json.dumps(responses.pop(0)).encode("utf-8")
        resp_obj.__enter__.return_value = resp_obj
        resp_obj.__exit__.return_value = False
        return resp_obj

    try:
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            reply = agent.handle_text("帮我往左稍微转45度看看电量")

        assert "已左转 45 度" in reply
        assert len(captured_payloads) == 2
        assert captured_payloads[0]["model"] == "deepseek-chat"
        assert len(captured_payloads[0]["tools"]) == len(_build_tool_specs()) == 15
        # Verify tool results were appended in round 2
        tool_msgs = [m for m in captured_payloads[1]["messages"] if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert abs(ctrl.read_state().base.yaw_deg - 45.0) < 4.0
    finally:
        backend.close()
