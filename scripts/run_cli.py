"""Interactive Chinese text dialogue CLI (with optional --viewer for MuJoCo 3D window)."""

from __future__ import annotations

import argparse

from mujoco_modeling_agent.agent.dialogue import SUPPORTED_PROVIDERS, DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend


def main() -> None:
    parser = argparse.ArgumentParser(description="桌面迷你移动机械臂文字对话控制终端（无语音播报）")
    parser.add_argument("--viewer", action="store_true", help="打开 MuJoCo 3D 实时物理视窗")
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="对话模型后端，默认读取 ROBOT_LLM_PROVIDER 或使用 offline；传 deepseek 启用 DeepSeek",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="可选：覆盖默认模型名，例如 deepseek-chat / qwen2.5:7b",
    )
    args = parser.parse_args()

    backend = MujocoBackend(use_viewer=args.viewer)
    controller = RobotController(backend=backend)
    agent = DialogueAgent(controller=controller, provider=args.provider, model=args.model)

    print("=== 桌面迷你移动机械臂控制台（纯文字模式）===")
    print(f"当前模型后端: {agent.describe_provider()}")
    print("示例指令：")
    print("  1) 往前走40厘米，左转90度，看看前面有什么")
    print("  2) 把红色方块抓起来放到蓝色垫子上，顺便告诉我还有多少电")
    print("  3) 往前走1.2米   （可测试 ToF 障碍物自动刹停）")
    print("  切换模型：输入 /model deepseek | /model offline | /model ollama | /model")
    print("  输入 exit / quit 退出。\n")

    try:
        while True:
            try:
                user_input = input("你: ").strip()
            except EOFError:
                break
            if user_input.lower() in ("exit", "quit", "退出"):
                break
            if not user_input:
                continue
            if user_input == "/model" or user_input.startswith("/model "):
                parts = user_input.split(maxsplit=2)
                if len(parts) == 1:
                    print(
                        f"系统: 当前模型为 {agent.describe_provider()}；"
                        f"可选后端: {', '.join(SUPPORTED_PROVIDERS)}\n"
                    )
                else:
                    target_provider = parts[1]
                    target_model = parts[2] if len(parts) > 2 else None
                    print(f"系统: {agent.set_provider(target_provider, target_model)}\n")
                continue
            reply = agent.handle_text(user_input)
            print(f"机器人:\n{reply}\n")
    finally:
        backend.close()


if __name__ == "__main__":
    main()
