#!/usr/bin/env bash
set -e
source /opt/ros/lyrical/setup.bash
VENV_PY="${MINI_MOBILE_ARM_VENV:-$HOME/mujoco_modeling_agent_venv}/bin/python"
exec "$VENV_PY" -m mujoco_modeling_agent.ros2_node.robot_node
