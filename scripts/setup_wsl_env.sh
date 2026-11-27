#!/usr/bin/env bash
set -e
PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${MINI_MOBILE_ARM_VENV:-$HOME/mujoco_modeling_agent_venv}"
sed -i 's/\r$//' "$PROJECT_DIR/scripts/run_ros2_node.sh" "$PROJECT_DIR/scripts/verify_ros2_demo.sh"
chmod +x "$PROJECT_DIR/scripts/run_ros2_node.sh" "$PROJECT_DIR/scripts/verify_ros2_demo.sh"
python3 -m venv --system-site-packages "$VENV_DIR"
"$VENV_DIR/bin/pip" install mujoco numpy scipy pydantic pyyaml mcp pytest
"$VENV_DIR/bin/pip" install --no-deps --no-build-isolation -e "$PROJECT_DIR"
source /opt/ros/lyrical/setup.bash
"$VENV_DIR/bin/python" -c "import rclpy, mujoco, mujoco_modeling_agent; print('ROS2+MuJoCo OK')"
