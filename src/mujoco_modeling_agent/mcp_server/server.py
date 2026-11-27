"""MHS/MCP Standard Hardware Server exposing the mobile manipulator."""

from __future__ import annotations

from typing import Optional
from mcp.server.fastmcp import FastMCP

from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend

_controller: Optional[RobotController] = None


def get_controller(use_viewer: bool = False) -> RobotController:
    global _controller
    if _controller is None:
        backend = MujocoBackend(use_viewer=use_viewer)
        _controller = RobotController(backend=backend)
    return _controller


mcp = FastMCP("mujoco-modeling-agent")


@mcp.tool()
def read_device_manifest() -> dict:
    """读取 MHS 设备自描述硬件清单（底盘/机械臂限位、3S 电池与安全规则）。"""
    return get_controller().read_manifest()


@mcp.tool()
def read_robot_state() -> dict:
    """读取机器人实时状态（位姿、4轴关节角/电流、ToF测距、电池SOC/电压/功率、安全标志）。"""
    return get_controller().read_state().model_dump()


@mcp.tool()
def scan_scene() -> list[dict]:
    """扫描周围可抓取物体、目标放置区与障碍物（返回世界坐标与相对底盘距离/方位角）。"""
    return [obj.model_dump() for obj in get_controller().scan_scene()]


@mcp.tool()
def move_base(distance_m: float, speed_m_s: float = 0.22) -> dict:
    """控制底盘前进(正数)或后退(负数)指定距离(米)，移动前自动收臂，遇障碍自动刹停。"""
    return get_controller().move_base(distance_m, speed_m_s).model_dump()


@mcp.tool()
def turn_base(angle_deg: float, angular_speed_deg_s: float = 60.0) -> dict:
    """控制底盘原地左转(正数)或右转(负数)指定角度(度)。"""
    return get_controller().turn_base(angle_deg, angular_speed_deg_s).model_dump()


@mcp.tool()
def set_arm_preset(preset: str = "stow") -> dict:
    """切换 4 轴机械臂预设姿态: home / stow / carry / ready。"""
    return get_controller().set_arm_preset(preset).model_dump()


@mcp.tool()
def move_arm_to(x_m: float, y_m: float, z_m: float, pitch_deg: float = 180.0) -> dict:
    """在底盘坐标系下控制 4 轴机械臂末端移动到指定坐标 (x, y, z) 与俯仰角。"""
    return get_controller().move_arm_to(x_m, y_m, z_m, pitch_deg).model_dump()


@mcp.tool()
def set_gripper(action: str) -> dict:
    """控制二指夹爪张开 (open) 或闭合 (close)。"""
    return get_controller().set_gripper(action).model_dump()


@mcp.tool()
def pick_object(object_name: str) -> dict:
    """自动对准并靠近目标物体，使用 4 轴逆解与夹爪抓起物体（如 red_cube / 红色方块）。"""
    return get_controller().pick_object(object_name).model_dump()


@mcp.tool()
def place_object(target_name: str = "blue_pad") -> dict:
    """将当前夹持的物体运送并放置到指定目标区域（如 blue_pad / 蓝色垫子 / home_pad）。"""
    return get_controller().place_object(target_name).model_dump()


@mcp.tool()
def emergency_stop(reason: str = "MCP 触发急停") -> dict:
    """立即切断底盘与机械臂运动输出（保留状态与电量读取）。"""
    return get_controller().emergency_stop(reason).model_dump()


@mcp.tool()
def reset_fault() -> dict:
    """尝试解除急停或故障状态（若 BMS 仍处于低电量保护则拒绝复位）。"""
    return get_controller().reset_fault().model_dump()


@mcp.tool()
def set_battery_level(soc_pct: float) -> dict:
    """设置仿真 3S 电池剩余电量百分比 (0~100)，用于测试低电量保护。"""
    return get_controller().set_battery_level(soc_pct).model_dump()


@mcp.tool()
def list_modeling_options() -> dict:
    """列出可选的 MuJoCo 建模方式（mesh 精细网格 / primitive 原语 / 场景模板）及当前动态物体。"""
    return get_controller().list_modeling_options()


@mcp.tool()
def add_modeled_object(
    name: str,
    kind: str = "graspable",
    modeling_mode: str = "mesh",
    shape: str = "chamfered_cube",
    x_m: float = 0.45,
    y_m: float = 0.20,
    size_m: float = 0.019,
    color: str = "purple",
    label_cn: str = "",
) -> dict:
    """在 MuJoCo 场景中动态建模并添加物体（可选 mesh 精细网格或 primitive 原语）。"""
    return get_controller().add_modeled_object(
        name=name,
        kind=kind,
        modeling_mode=modeling_mode,
        shape=shape,
        x_m=x_m,
        y_m=y_m,
        size_m=size_m,
        color=color,
        label_cn=label_cn,
    ).model_dump()


@mcp.tool()
def remove_modeled_object(name: str) -> dict:
    """从 MuJoCo 场景移除指定动态建模物体。"""
    return get_controller().remove_modeled_object(name).model_dump()


@mcp.tool()
def apply_scene_template(template_name: str = "default") -> dict:
    """一键切换 MuJoCo 场景模板: default / sorting_station / obstacle_course。"""
    return get_controller().apply_scene_template(template_name).model_dump()


@mcp.tool()
def export_scene_mjcf() -> str:
    """导出当前包含动态建模物体的完整 MJCF XML 字符串。"""
    return get_controller().export_scene_mjcf()
