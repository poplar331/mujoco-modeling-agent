"""Starlette ASGI Web Control Panel backend for mini-mobile-arm."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable, Optional

import anyio
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from mujoco_modeling_agent.agent.dialogue import DialogueAgent, _resolve_provider_config
from mujoco_modeling_agent.control.controller import RobotController

STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


def _resolved_model_name(agent: DialogueAgent) -> str:
    if agent.provider == "offline":
        return "offline"
    try:
        _, model, _ = _resolve_provider_config(agent.provider, agent.model)
        return model
    except Exception:
        return agent.model or agent.provider


def create_web_app(
    controller: RobotController,
    agent: DialogueAgent,
    lock: Optional[threading.RLock] = None,
    mode: str = "windows",
    ros2_node: Any = None,
    on_shutdown: Optional[Callable[[], None]] = None,
) -> Starlette:
    """Create the Starlette app exposing the Web Control Panel and JSON APIs."""
    motion_lock = lock or threading.RLock()
    state_cache_lock = threading.Lock()
    cached_state: dict[str, Any] = controller.read_state().model_dump()

    def _refresh_state_nonblocking() -> tuple[dict[str, Any], bool]:
        acquired = motion_lock.acquire(blocking=False)
        if acquired:
            try:
                snap = controller.read_state().model_dump()
                with state_cache_lock:
                    cached_state.clear()
                    cached_state.update(snap)
                return snap, False
            finally:
                motion_lock.release()
        with state_cache_lock:
            return dict(cached_state), True

    def _update_cache(snap: dict[str, Any]) -> None:
        with state_cache_lock:
            cached_state.clear()
            cached_state.update(snap)

    async def index(_request: Request) -> HTMLResponse:
        html = STATIC_HTML_PATH.read_text(encoding="utf-8")
        return HTMLResponse(html)

    async def api_health(_request: Request) -> JSONResponse:
        return JSONResponse({"ok": True, "mode": mode, "ros2": ros2_node is not None})

    async def api_state(_request: Request) -> JSONResponse:
        snap, busy = _refresh_state_nonblocking()
        ros2_info = ros2_node.get_ros2_status() if ros2_node is not None else {"enabled": False}
        return JSONResponse(
            {
                "state": snap,
                "provider": agent.provider,
                "model": _resolved_model_name(agent),
                "provider_label": agent.describe_provider(),
                "mode": mode,
                "ros2": ros2_info,
                "busy": busy,
            }
        )

    async def api_chat(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)
        text = str(body.get("text", "")).strip()
        if not text:
            return JSONResponse({"ok": False, "error": "指令不能为空"}, status_code=400)

        def _run_chat() -> tuple[str, dict[str, Any]]:
            with motion_lock:
                reply_text = agent.handle_text(text)
                snap = controller.read_state().model_dump()
                _update_cache(snap)
                if ros2_node is not None:
                    ros2_node.publish_reply(reply_text)
                return reply_text, snap

        reply, snap = await anyio.to_thread.run_sync(_run_chat)
        return JSONResponse(
            {
                "ok": True,
                "reply": reply,
                "provider": agent.provider,
                "model": _resolved_model_name(agent),
                "provider_label": agent.describe_provider(),
                "state": snap,
            }
        )

    async def api_model(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)
        provider = str(body.get("provider", "")).strip()
        model_raw = body.get("model")
        model = str(model_raw).strip() if model_raw else None
        msg = agent.set_provider(provider, model)
        ok = not msg.startswith("不支持的模型后端")
        return JSONResponse(
            {
                "ok": ok,
                "message": msg,
                "provider": agent.provider,
                "model": _resolved_model_name(agent),
                "provider_label": agent.describe_provider(),
            },
            status_code=200 if ok else 400,
        )

    async def api_action(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)

        action = str(body.get("action", "")).strip()
        params = body.get("params") or {}
        if not isinstance(params, dict):
            params = {}

        if action == "estop":
            # Interrupt any ongoing motion immediately without waiting for motion_lock
            res = controller.emergency_stop("控制面板一键急停")
            snap, _ = _refresh_state_nonblocking()
            return JSONResponse(
                {
                    "ok": res.ok,
                    "status": res.status,
                    "message": res.message,
                    "state": snap,
                }
            )

        def _run_action() -> tuple[bool, str, str, dict[str, Any]]:
            with motion_lock:
                if action == "pick_red_to_blue":
                    r1 = controller.pick_object("red_cube")
                    if not r1.ok:
                        snap = controller.read_state().model_dump()
                        _update_cache(snap)
                        return r1.ok, r1.status, r1.message, snap
                    r2 = controller.place_object("blue_pad")
                    snap = controller.read_state().model_dump()
                    _update_cache(snap)
                    return r2.ok, r2.status, f"{r1.message}；{r2.message}", snap

                if action == "scan":
                    objs = controller.scan_scene()
                    summary = "；".join(
                        f"{o.label_cn}({o.planar_distance_m:.2f}m, {o.bearing_deg:+.0f}°)"
                        for o in objs
                    )
                    snap = controller.read_state().model_dump()
                    _update_cache(snap)
                    return True, "OK", f"桌面扫描结果：{summary}。", snap

                if action == "stow":
                    res = controller.set_arm_preset("stow")
                elif action == "reset_scene":
                    controller.backend.reset()
                    snap = controller.read_state().model_dump()
                    _update_cache(snap)
                    return True, "OK", "已复位仿真场景与电量状态。", snap
                elif action == "reset_fault":
                    res = controller.reset_fault()
                elif action == "jog_forward":
                    res = controller.move_base(abs(float(params.get("distance_m", 0.15))))
                elif action == "jog_backward":
                    res = controller.move_base(-abs(float(params.get("distance_m", 0.15))))
                elif action == "jog_left":
                    res = controller.turn_base(abs(float(params.get("angle_deg", 30.0))))
                elif action == "jog_right":
                    res = controller.turn_base(-abs(float(params.get("angle_deg", 30.0))))
                elif action == "gripper_open":
                    res = controller.set_gripper("open")
                elif action == "gripper_close":
                    res = controller.set_gripper("close")
                else:
                    snap = controller.read_state().model_dump()
                    return False, "UNKNOWN_ACTION", f"未知动作: {action}", snap

                snap = controller.read_state().model_dump()
                _update_cache(snap)
                return res.ok, res.status, res.message, snap

        ok, status, message, snap = await anyio.to_thread.run_sync(_run_action)
        return JSONResponse(
            {"ok": ok, "status": status, "message": message, "state": snap},
            status_code=200 if status != "UNKNOWN_ACTION" else 400,
        )

    async def api_shutdown(_request: Request) -> JSONResponse:
        if on_shutdown is not None:
            on_shutdown()
        return JSONResponse({"ok": True})

    async def api_modeling_options(_request: Request) -> JSONResponse:
        with motion_lock:
            return JSONResponse({"ok": True, **controller.list_modeling_options()})

    async def api_modeling_add(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)

        def _run_add() -> tuple[bool, str, str, dict[str, Any]]:
            with motion_lock:
                res = controller.add_modeled_object(
                    name=str(body.get("name", "")).strip(),
                    kind=str(body.get("kind", "graspable")).strip(),
                    modeling_mode=str(body.get("modeling_mode", "mesh")).strip(),
                    shape=str(body.get("shape", "chamfered_cube")).strip(),
                    x_m=float(body.get("x_m", 0.45)),
                    y_m=float(body.get("y_m", 0.20)),
                    size_m=float(body.get("size_m", 0.019)),
                    color=str(body.get("color", "purple")).strip(),
                    label_cn=str(body.get("label_cn", "")).strip(),
                )
                snap = controller.read_state().model_dump()
                _update_cache(snap)
                return res.ok, res.status, res.message, snap

        ok, status, message, snap = await anyio.to_thread.run_sync(_run_add)
        return JSONResponse(
            {"ok": ok, "status": status, "message": message, "state": snap},
            status_code=200 if ok else 400,
        )

    async def api_modeling_remove(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)
        name = str(body.get("name", "")).strip()

        def _run_rm() -> tuple[bool, str, str, dict[str, Any]]:
            with motion_lock:
                res = controller.remove_modeled_object(name)
                snap = controller.read_state().model_dump()
                _update_cache(snap)
                return res.ok, res.status, res.message, snap

        ok, status, message, snap = await anyio.to_thread.run_sync(_run_rm)
        return JSONResponse(
            {"ok": ok, "status": status, "message": message, "state": snap},
            status_code=200 if ok else 404,
        )

    async def api_modeling_template(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"ok": False, "error": "无效的 JSON 请求"}, status_code=400)
        template_name = str(body.get("template_name", "default")).strip()

        def _run_tpl() -> tuple[bool, str, str, dict[str, Any]]:
            with motion_lock:
                res = controller.apply_scene_template(template_name)
                snap = controller.read_state().model_dump()
                _update_cache(snap)
                return res.ok, res.status, res.message, snap

        ok, status, message, snap = await anyio.to_thread.run_sync(_run_tpl)
        return JSONResponse(
            {"ok": ok, "status": status, "message": message, "state": snap},
            status_code=200 if ok else 400,
        )

    async def api_modeling_export(_request: Request) -> JSONResponse:
        with motion_lock:
            xml = controller.export_scene_mjcf()
            return JSONResponse({"ok": True, "xml": xml})

    routes = [
        Route("/", index, methods=["GET"]),
        Route("/api/health", api_health, methods=["GET"]),
        Route("/api/state", api_state, methods=["GET"]),
        Route("/api/chat", api_chat, methods=["POST"]),
        Route("/api/model", api_model, methods=["POST"]),
        Route("/api/action", api_action, methods=["POST"]),
        Route("/api/shutdown", api_shutdown, methods=["POST"]),
        Route("/api/modeling/options", api_modeling_options, methods=["GET"]),
        Route("/api/modeling/add", api_modeling_add, methods=["POST"]),
        Route("/api/modeling/remove", api_modeling_remove, methods=["POST"]),
        Route("/api/modeling/template", api_modeling_template, methods=["POST"]),
        Route("/api/modeling/export", api_modeling_export, methods=["GET"]),
    ]
    return Starlette(routes=routes)
