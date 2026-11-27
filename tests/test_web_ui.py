"""Integration tests for the Mini Mobile Arm Web Control Panel APIs."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import uvicorn

from mujoco_modeling_agent.agent.dialogue import DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend
from mujoco_modeling_agent.ui.web_app import create_web_app


def _request_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def test_web_ui_endpoints():
    backend = MujocoBackend(use_viewer=False)
    ctrl = RobotController(backend=backend)
    agent = DialogueAgent(ctrl, provider="offline")
    shutdown_called = threading.Event()

    app = create_web_app(
        controller=ctrl,
        agent=agent,
        mode="windows",
        on_shutdown=shutdown_called.set,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    port = sock.getsockname()[1]

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    try:
        # Wait for server startup
        for _ in range(30):
            try:
                code, health = _request_json(f"{base_url}/api/health")
                if code == 200 and health.get("ok"):
                    break
            except Exception:
                time.sleep(0.05)

        # 1. GET /
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            assert resp.status == 200
            assert "MuJoCo Modeling Agent 控制台" in html

        # 2. GET /api/state
        code, st = _request_json(f"{base_url}/api/state")
        assert code == 200
        assert st["mode"] == "windows"
        assert st["provider"] == "offline"
        assert st["state"]["energy"]["soc_pct"] > 90.0

        # 3. POST /api/model switching
        code, m1 = _request_json(f"{base_url}/api/model", "POST", {"provider": "deepseek", "model": "deepseek-reasoner"})
        assert code == 200 and m1["ok"] is True
        assert m1["provider"] == "deepseek"
        assert m1["model"] == "deepseek-reasoner"

        code, m2 = _request_json(f"{base_url}/api/model", "POST", {"provider": "ollama", "model": "qwen2.5:7b"})
        assert code == 200 and m2["ok"] is True
        assert m2["provider"] == "ollama"
        assert m2["model"] == "qwen2.5:7b"

        code, m3 = _request_json(f"{base_url}/api/model", "POST", {"provider": "offline"})
        assert code == 200 and m3["ok"] is True
        assert m3["provider"] == "offline"

        # 4. POST /api/action (jog, gripper, scan, estop, reset_fault, reset_scene)
        for act in ("jog_forward", "gripper_open", "scan", "estop", "reset_fault", "reset_scene"):
            code, res = _request_json(f"{base_url}/api/action", "POST", {"action": act})
            assert code == 200, (act, res)
            assert "state" in res

        # 5. POST /api/chat in offline mode
        code, chat = _request_json(f"{base_url}/api/chat", "POST", {"text": "还有多少电"})
        assert code == 200 and chat["ok"] is True
        assert "3S 电池剩余" in chat["reply"]

        # 6. POST /api/shutdown
        code, sd = _request_json(f"{base_url}/api/shutdown", "POST", {})
        assert code == 200 and sd["ok"] is True
        assert shutdown_called.is_set()
    finally:
        server.should_exit = True
        thread.join(timeout=3)
        sock.close()
        backend.close()
