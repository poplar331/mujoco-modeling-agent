"""Standard ROS 2 node exposing /odom, /tf, /joint_states, /battery_state, /front_tof, /cmd_vel, /dialogue_cmd, and services."""

from __future__ import annotations

import math
import threading
import time
from typing import Optional

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import BatteryState, JointState, Range
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import TransformBroadcaster

from mujoco_modeling_agent.agent.dialogue import DialogueAgent
from mujoco_modeling_agent.control.controller import RobotController
from mujoco_modeling_agent.hal.mujoco_backend import MujocoBackend
from mujoco_modeling_agent.kinematics.diff_drive import twist_to_wheel_speeds


class MiniMobileArmNode(Node):
    """ROS 2 wrapper over MujocoBackend + RobotController + DialogueAgent."""

    def __init__(
        self,
        use_viewer: bool = False,
        provider: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        super().__init__("mujoco_modeling_agent_node")
        self._lock = threading.RLock()
        self.backend = MujocoBackend(use_viewer=use_viewer)
        self.controller = RobotController(backend=self.backend)
        self.agent = DialogueAgent(controller=self.controller, provider=provider, model=model)

        # Active /cmd_vel state with 0.5 s watchdog
        self._cmd_v = 0.0
        self._cmd_w = 0.0
        self._last_cmd_time = 0.0

        # Publishers
        self.odom_pub = self.create_publisher(Odometry, "/odom", 10)
        self.tf_broadcaster = TransformBroadcaster(self)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.battery_pub = self.create_publisher(BatteryState, "/battery_state", 10)
        self.tof_pub = self.create_publisher(Range, "/front_tof", 10)
        self.reply_pub = self.create_publisher(String, "/robot_reply", 10)

        # Subscribers
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd_vel, 10)
        self.create_subscription(String, "/dialogue_cmd", self._on_dialogue_cmd, 10)

        # Services
        self.create_service(Trigger, "/emergency_stop", self._srv_estop)
        self.create_service(Trigger, "/reset_fault", self._srv_reset_fault)

        # 50 Hz control & telemetry loop
        self.create_timer(0.02, self._on_timer)
        self.get_logger().info("mujoco_modeling_agent_node started (MuJoCo 100Hz + 3S BMS + SafetyGate).")

    def _on_cmd_vel(self, msg: Twist) -> None:
        with self._lock:
            self._cmd_v = float(msg.linear.x)
            self._cmd_w = float(msg.angular.z)
            self._last_cmd_time = time.monotonic()

    def _on_dialogue_cmd(self, msg: String) -> None:
        text = msg.data.strip()
        if not text:
            return
        self.get_logger().info(f"收到对话指令: {text}")
        with self._lock:
            # Stop any lingering /cmd_vel before running dialogue skill
            self._cmd_v = 0.0
            self._cmd_w = 0.0
            self.backend.set_wheel_velocities(0.0, 0.0)
            reply = self.agent.handle_text(text)
            self._publish_telemetry()

        out = String()
        out.data = reply
        self.reply_pub.publish(out)
        self.get_logger().info(f"机器人回复:\n{reply}")

    def _srv_estop(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        with self._lock:
            self._cmd_v = 0.0
            self._cmd_w = 0.0
            res = self.controller.emergency_stop("ROS 2 /emergency_stop 服务触发急停")
            self._publish_telemetry()
        resp.success = res.ok
        resp.message = res.message
        return resp

    def _srv_reset_fault(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        with self._lock:
            res = self.controller.reset_fault()
            self._publish_telemetry()
        resp.success = res.ok
        resp.message = res.message
        return resp

    def _on_timer(self) -> None:
        with self._lock:
            now = time.monotonic()
            st = self.backend.read_state()
            if now - self._last_cmd_time > 0.5:
                v_cmd, w_cmd = 0.0, 0.0
            else:
                max_v = self.controller.gate.max_linear_speed
                max_w = math.radians(self.controller.gate.max_angular_speed)
                v_cmd = max(-max_v, min(max_v, self._cmd_v))
                w_cmd = max(-max_w, min(max_w, self._cmd_w))
                if st.safety.estop_active or st.safety.bms_cutoff:
                    v_cmd, w_cmd = 0.0, 0.0
                elif v_cmd > 0.0 and st.base.front_tof_m < self.controller.gate.front_tof_stop:
                    v_cmd = 0.0

            wl, wr = twist_to_wheel_speeds(v_cmd, w_cmd)
            self.backend.set_wheel_velocities(wl, wr)
            # 2 steps at 0.01s = 0.02s (50 Hz real-time pacing)
            self.backend.step()
            self.backend.step()
            self._publish_telemetry()

    def _publish_telemetry(self) -> None:
        st = self.backend.read_state()
        stamp = self.get_clock().now().to_msg()
        yaw = math.radians(st.base.yaw_deg)
        qz = math.sin(0.5 * yaw)
        qw = math.cos(0.5 * yaw)

        # 1. /odom
        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = st.base.x_m
        odom.pose.pose.position.y = st.base.y_m
        odom.pose.pose.position.z = 0.035
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = st.base.linear_vel_m_s
        odom.twist.twist.angular.z = math.radians(st.base.angular_vel_deg_s)
        self.odom_pub.publish(odom)

        # 2. /tf (odom -> base_link)
        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = st.base.x_m
        tf_msg.transform.translation.y = st.base.y_m
        tf_msg.transform.translation.z = 0.035
        tf_msg.transform.rotation.z = qz
        tf_msg.transform.rotation.w = qw
        self.tf_broadcaster.sendTransform(tf_msg)

        # 3. /joint_states
        js = JointState()
        js.header.stamp = stamp
        js.name = [
            "left_wheel_joint",
            "right_wheel_joint",
            "arm_yaw_joint",
            "arm_shoulder_joint",
            "arm_elbow_joint",
            "arm_wrist_pitch_joint",
            "left_finger_joint",
            "right_finger_joint",
        ]
        half_grip = 0.5 * st.arm.gripper_opening_m
        arm_rad = [math.radians(a) for a in st.arm.joint_angles_deg]
        js.position = [0.0, 0.0, *arm_rad, half_grip, half_grip]
        self.joint_pub.publish(js)

        # 4. /battery_state
        bat = BatteryState()
        bat.header.stamp = stamp
        bat.voltage = st.energy.voltage_v
        bat.current = -st.energy.current_a
        bat.percentage = st.energy.soc_pct / 100.0
        bat.temperature = st.energy.servo_temp_c
        bat.present = True
        bat.power_supply_technology = BatteryState.POWER_SUPPLY_TECHNOLOGY_LION
        bat.power_supply_health = (
            BatteryState.POWER_SUPPLY_HEALTH_DEAD
            if st.energy.cutoff_triggered
            else BatteryState.POWER_SUPPLY_HEALTH_GOOD
        )
        self.battery_pub.publish(bat)

        # 5. /front_tof
        rng = Range()
        rng.header.stamp = stamp
        rng.header.frame_id = "tof_link"
        rng.radiation_type = Range.INFRARED
        rng.field_of_view = 0.25
        rng.min_range = 0.02
        rng.max_range = 2.50
        rng.range = st.base.front_tof_m
        self.tof_pub.publish(rng)

    def publish_reply(self, reply: str) -> None:
        """Publish a dialogue reply onto /robot_reply."""
        try:
            out = String()
            out.data = reply
            self.reply_pub.publish(out)
        except Exception:
            pass

    def get_ros2_status(self) -> dict:
        """Return live ROS 2 node, topic, and service metadata for the Web UI."""
        try:
            topics = [
                {"name": name, "types": list(types)}
                for name, types in sorted(self.get_topic_names_and_types(), key=lambda x: x[0])
            ]
            services = [
                name
                for name, _ in sorted(self.get_service_names_and_types(), key=lambda x: x[0])
            ]
            return {
                "enabled": True,
                "node_name": f"/{self.get_name()}",
                "topics": topics,
                "services": services,
            }
        except Exception as exc:
            return {"enabled": True, "node_name": "/mujoco_modeling_agent_node", "error": str(exc), "topics": [], "services": []}

    def destroy_node(self) -> bool:
        self.backend.close()
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = MiniMobileArmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
