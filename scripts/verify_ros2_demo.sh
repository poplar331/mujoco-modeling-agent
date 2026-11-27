#!/usr/bin/env bash
set -e
source /opt/ros/lyrical/setup.bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PY="${MINI_MOBILE_ARM_VENV:-$HOME/mujoco_modeling_agent_venv}/bin/python"

echo "=== 1. 启动 ROS 2 节点 (mujoco_modeling_agent_node) ==="
"$VENV_PY" -m mujoco_modeling_agent.ros2_node.robot_node > /tmp/mujoco_modeling_agent_ros2.log 2>&1 &
NODE_PID=$!
trap "kill $NODE_PID 2>/dev/null || true" EXIT

for i in $(seq 1 20); do
  if ros2 node list 2>/dev/null | grep -q "/mujoco_modeling_agent_node"; then
    break
  fi
  sleep 0.5
done

echo "--- ros2 node list ---"
ros2 node list

echo "--- ros2 topic list -t ---"
ros2 topic list -t

echo "--- ros2 service list ---"
ros2 service list

echo "=== 2. 初始遥测状态 (/odom, /battery_state, /front_tof, /joint_states) ==="
echo "[/odom]"
ros2 topic echo /odom --once | head -n 22
echo "[/battery_state]"
ros2 topic echo /battery_state --once | head -n 14
echo "[/front_tof]"
ros2 topic echo /front_tof --once
echo "[/joint_states]"
ros2 topic echo /joint_states --once | head -n 16

echo "=== 3. 发布 /cmd_vel (前进 0.20 m/s 持续约 1.2s) 验证底盘实时响应 ==="
ros2 topic pub -r 10 --times 12 /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.20}, angular: {z: 0.0}}" >/dev/null
sleep 0.3
echo "[/odom after /cmd_vel]"
ros2 topic echo /odom --once | head -n 22

echo "=== 4. 发布 /dialogue_cmd 中文多步任务并监听 /robot_reply ==="
ros2 topic echo /robot_reply --once > /tmp/ros2_reply.txt &
ECHO_PID=$!
sleep 0.5
ros2 topic pub --once /dialogue_cmd std_msgs/msg/String "{data: '看看前面有什么，把红色方块抓起来放到蓝色垫子上，顺便告诉我还有多少电'}" >/dev/null
wait $ECHO_PID || true
echo "[/robot_reply]"
cat /tmp/ros2_reply.txt

echo "[任务后 /battery_state]"
ros2 topic echo /battery_state --once | head -n 14

echo "=== 5. 调用 ROS 2 服务 (/emergency_stop 与 /reset_fault) ==="
ros2 service call /emergency_stop std_srvs/srv/Trigger "{}"
ros2 service call /reset_fault std_srvs/srv/Trigger "{}"

echo "=== ROS 2 全链路验证完成 ==="
