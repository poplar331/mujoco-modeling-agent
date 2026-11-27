"""Automated end-to-end demo script showcasing dialogue control, ToF obstacle stop & BMS cutoff."""

from __future__ import annotations

import argparse

from mujoco_modeling_agent.agent.dialogue import DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="桌面迷你移动机械臂端到端仿真演示")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 3D 视窗观看演示")
    args = parser.parse_args()

    backend = MujocoBackend(use_viewer=args.viewer)
    controller = RobotController(backend=backend)
    agent = DialogueAgent(controller=controller)

    try:
        if args.viewer:
            backend.hold_viewer(1.2)

        print("=== [演示 1] 多步自然语言：扫描 -> 抓取红色方块 -> 放到蓝色垫子 -> 查电量 ===")
        cmd1 = "看看前面有什么，把红色方块抓起来放到蓝色垫子上，顺便告诉我还有多少电"
        print(f"用户: {cmd1}")
        print(agent.handle_text(cmd1))

        if args.viewer:
            backend.hold_viewer(1.5)

        print("\n=== [演示 2] 重置场景并测试前向 ToF 障碍物自动刹停 ===")
        backend.reset()
        cmd2 = "往前走1.2米"
        print(f"用户: {cmd2}")
        print(agent.handle_text(cmd2))

        if args.viewer:
            backend.hold_viewer(1.5)

        print("\n=== [演示 3] 3S 锂电池 BMS 低电量硬保护测试 ===")
        print(agent.handle_text("设置电量8%，往前走30厘米"))

        if args.viewer:
            print("\n演示结束，窗口保持打开，你可以拖动旋转视角，关闭窗口即可退出。")
            backend.hold_viewer(None)
    finally:
        backend.close()


if __name__ == "__main__":
    main()
