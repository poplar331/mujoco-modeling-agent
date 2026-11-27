"""Web Control Panel server entrypoint for Windows native and WSL2 ROS 2 modes."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import time
from pathlib import Path

import uvicorn

from mujoco_modeling_agent.agent.dialogue import SUPPORTED_PROVIDERS, DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend
from mujoco_modeling_agent.ui.web_app import create_web_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini Mobile Arm Web 控制台服务")
    parser.add_argument(
        "--viewer",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否打开 MuJoCo 3D 实时物理视窗（默认开启）",
    )
    parser.add_argument("--ros2", action="store_true", help="启用 ROS 2 节点桥接（WSL2 Ubuntu 模式）")
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default="deepseek",
        help="默认对话模型后端（默认 deepseek）",
    )
    parser.add_argument("--model", default=None, help="可选：覆盖默认模型名")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=0, help="监听端口（默认 0 自动分配空闲端口）")
    parser.add_argument("--port-file", default=None, help="可选：将实际监听端口写入文件")
    args = parser.parse_args()

    stop_event = threading.Event()
    server_holder: dict[str, uvicorn.Server] = {}
    ros2_node = None
    rclpy_mod = None

    if args.ros2:
        import rclpy
        from mujoco_modeling_agent.ros2_node.robot_node import MiniMobileArmNode

        rclpy_mod = rclpy
        rclpy.init()
        ros2_node = MiniMobileArmNode(
            use_viewer=args.viewer,
            provider=args.provider,
            model=args.model,
        )
        backend = ros2_node.backend
        controller = ros2_node.controller
        agent = ros2_node.agent
        motion_lock = ros2_node._lock
        mode = "wsl-ros2"
    else:
        backend = MujocoBackend(use_viewer=args.viewer)
        controller = RobotController(backend=backend)
        agent = DialogueAgent(controller=controller, provider=args.provider, model=args.model)
        motion_lock = threading.RLock()
        mode = "windows"

    def trigger_shutdown() -> None:
        stop_event.set()
        srv = server_holder.get("server")
        if srv is not None:
            srv.should_exit = True

    app = create_web_app(
        controller=controller,
        agent=agent,
        lock=motion_lock,
        mode=mode,
        ros2_node=ros2_node,
        on_shutdown=trigger_shutdown,
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((args.host, args.port))
    sock.listen(64)
    sock.set_inheritable(True)
    actual_port = int(sock.getsockname()[1])

    if args.port_file:
        pf = Path(args.port_file)
        pf.parent.mkdir(parents=True, exist_ok=True)
        pf.write_text(str(actual_port), encoding="utf-8")

    config = uvicorn.Config(
        app,
        host=args.host,
        port=actual_port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server_holder["server"] = server

    def _background_loop() -> None:
        while not stop_event.is_set():
            if args.ros2 and rclpy_mod is not None and ros2_node is not None:
                try:
                    rclpy_mod.spin_once(ros2_node, timeout_sec=0.05)
                except Exception:
                    break
            else:
                time.sleep(0.033)
                if backend._viewer is not None:
                    acquired = motion_lock.acquire(blocking=False)
                    if acquired:
                        try:
                            backend._viewer.sync()
                        except Exception:
                            pass
                        finally:
                            motion_lock.release()

            if backend._viewer is not None:
                try:
                    if not backend._viewer.is_running():
                        trigger_shutdown()
                        break
                except Exception:
                    trigger_shutdown()
                    break

    bg_thread = threading.Thread(target=_background_loop, daemon=True)
    bg_thread.start()

    if sys.stdout is not None:
        print(f"READY_PORT={actual_port}", flush=True)
        print(f"MINI_MOBILE_ARM_READY http://{args.host}:{actual_port}", flush=True)

    try:
        server.run(sockets=[sock])
    finally:
        stop_event.set()
        bg_thread.join(timeout=1.5)
        try:
            sock.close()
        except Exception:
            pass
        if args.ros2 and ros2_node is not None and rclpy_mod is not None:
            try:
                ros2_node.destroy_node()
            except Exception:
                pass
            try:
                if rclpy_mod.ok():
                    rclpy_mod.shutdown()
            except Exception:
                pass
        else:
            try:
                backend.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
