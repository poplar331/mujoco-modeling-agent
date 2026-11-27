# MuJoCo Modeling Agent

**交互式 MuJoCo 场景建模与机器人控制 Agent（可选原语 / 精细 STL 网格 / 场景模板动态建模 + 自然语言 / Web UI / FastMCP 闭环控制）**

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo%203.2%2B-00599C)](https://mujoco.org/)
[![MCP](https://img.shields.io/badge/Protocol-FastMCP-D97706)](https://modelcontextprotocol.io/)
[![ROS 2](https://img.shields.io/badge/ROS%202-Lyrical%20%2F%20Humble-22314E?logo=ros&logoColor=white)](https://docs.ros.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-15803D.svg)](LICENSE)

基于 [mini-mobile-arm](https://github.com/poplar331/mini-mobile-arm) 轻量化扩展：在保留原有「两轮差速底盘 + 4 轴解析 FK/IK + 3S 虚拟 BMS + SafetyGate 硬安全门卫」闭环控制的基础上，新增 **可选方式的动态 MuJoCo 场景建模引擎（`MuJoCoSceneBuilder`）**，支持通过**中文自然语言、Web 控制台或 FastMCP 工具**实时选择建模方式往 MuJoCo 场景中建模，并直接驱动机器人感知、抓取与避障。

<p align="center">
  <img src="docs/showcase/05_modeling_sorting_station.png" width="49%" alt="Sorting Station Modeling" />
  <img src="docs/showcase/06_modeling_obstacle_course.png" width="49%" alt="Obstacle Course Modeling" />
</p>

---

## 一、三种可选 MuJoCo 建模方式

| 建模方式 | 适用场景 | 核心实现 |
| :--- | :--- | :--- |
| **`mesh`（精细 STL 网格建模）** | 需要工业级外观与倒角细节的测试件、料罐、障碍箱 | 复用 `assets/mjcf/meshes/` 下的倒角方块（`chamfered_cube`）、工业料罐（`canister`）和带框障碍箱（`crate`）；透明碰撞体保留物理接触，视觉层 `contype="0" conaffinity="0" mass="0"` |
| **`primitive`（MJCF 原生原语建模）** | 快速参数化生成基础几何体 | 实时生成标准 `<geom>`（`box` / `cylinder` / `sphere` / `capsule`），可抓物体自动套用 `class="grasp_object"` 与 `freejoint` |
| **`template`（一键场景模板建模）** | 一键切换整套实验场景 | 内置 `default`（标准桌面）、`sorting_station`（多工件分拣工位）、`obstacle_course`（避障测试通道） |

> 所有动态建模物体均通过 `x, y ∈ [-1.0, 1.0]` 与出生点防干涉（`r >= 0.22 m`）边界校验，生成后自动热重载 `MjModel` 并同步到 `scan_scene()`、机械臂抓取与 ToF 避障传感器。

<p align="center">
  <img src="docs/showcase/02_robot_closeup.png" width="49%" alt="Robot Mechanical Detail" />
  <img src="docs/showcase/demo_pick_place.gif" width="49%" alt="End-to-End Pick and Place" />
</p>

---

## 二、快速开始

### 1. 克隆并安装（Python 3.11+）

```bash
git clone https://github.com/poplar331/mujoco-modeling-agent.git
cd mujoco-modeling-agent

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

pip install -e ".[dev]"
```

### 2. 运行全部测试（含动态建模 + 端到端抓放 + Web API）

```bash
pytest -v
```

### 3. 启动 Web 控制台或对话终端

```bash
# 启动 Web 控制面板（内置「MuJoCo 建模」标签页，支持选择 mesh/primitive/模板并实时控制）
python scripts/run_web_ui.py

# 启动交互式中文对话终端（加 --viewer 打开 3D 实时物理视窗）
python scripts/run_cli.py --viewer
```

#### 对话建模与控制示例
- `有哪些建模方式`
- `用原语建模在 (0.45, 0.25) 放一个橙色球`
- `用精细网格在 (0.42, 0.18) 建一个紫色方块`
- `切换成多物体分拣模板`
- `把紫色方块抓起来放到蓝色垫子上`
- `切换成避障通道模板`
- `重置场景模型`

### 4. FastMCP 工具列表（`python scripts/run_mcp.py`）

除原有的 `read_robot_state`、`scan_scene`、`move_base`、`turn_base`、`pick_object`、`place_object` 等控制工具外，新增 5 个建模工具：
- `list_modeling_options()`：查询可用建模模式、形状、颜色、模板与当前动态物体
- `add_modeled_object(...)`：指定 `modeling_mode`（`mesh` / `primitive`）、`kind`、`shape`、坐标、尺寸与颜色往 MuJoCo 添加物体
- `remove_modeled_object(name)`：移除动态建模物体并重载物理场景
- `apply_scene_template(template_name)`：一键切换 `default` / `sorting_station` / `obstacle_course`
- `export_scene_mjcf()`：导出当前完整 MJCF XML

---

## 三、工程边界说明

本项目已完成 MuJoCo 500 Hz 物理仿真、动态 MJCF 建模热重载、ROS 2 节点封装、FastMCP 服务与 14 项 `pytest` 自动化验证；实机串口后端（[esp32_stub.py](src/mujoco_modeling_agent/hal/esp32_stub.py)）与 [ESP32_PROTOCOL.md](docs/ESP32_PROTOCOL.md) 仅完成协议预留，尚未进行实物焊接与实机测试。

## License

本项目采用 [MIT License](LICENSE) 开源。
