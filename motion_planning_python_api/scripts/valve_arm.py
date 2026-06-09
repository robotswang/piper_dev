#!/usr/bin/env python3
"""Valve grasping driver running directly against the piper single-arm driver.

Replaces the original MoveItPy implementation. All planning is collapsed into
direct ``/pos_cmd`` end-effector commands and ``/joint_states`` joint commands
as documented in OPERATION.md. Feedback comes from ``/end_pose`` and
``/joint_states_single``.

Trigger by publishing one ``geometry_msgs/PoseStamped`` to ``/red_ball_pose``.
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.logging import get_logger
from scipy.spatial.transform import Rotation as R

from geometry_msgs.msg import Pose, PoseStamped
from sensor_msgs.msg import JointState
from piper_msgs.msg import PosCmd

"""
ros2 topic pub /red_ball_pose geometry_msgs/PoseStamped "header:
  stamp: {sec: 0, nanosec: 0}
  frame_id: 'base_link'
pose:
  position: {x: 0.4, y: 0.0, z: 0.42}
  orientation: {x: 0.5, y: 0.5, z: 0.5, w: 0.5}"
"""

PRE_GRASP_OFFSET_X = 0.15
GRASP_ADVANCE_X = 0.05
RETREAT_X = 0.09
GRIPPER_OPEN = 0.07
GRIPPER_CLOSE = 0.0
WAYPOINT_RADIUS = 0.12
WAYPOINTS = 50
TURN_ANGLE_RAD = math.radians(-90.0)
WAYPOINT_DT = 0.08
SETTLE_S = 1.5
ZERO_JOINTS = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
NUM_CYCLES = 1

JOINT_NAMES = ["joint1", "joint2", "joint3", "joint4",
               "joint5", "joint6", "joint7"]


def quat_to_rpy(qx, qy, qz, qw):
    return tuple(R.from_quat([qx, qy, qz, qw]).as_euler("xyz"))


def rotate_x_in_base(roll, pitch, yaw, theta):
    base_rot = R.from_euler("xyz", [roll, pitch, yaw])
    delta = R.from_rotvec([theta, 0.0, 0.0])
    return tuple((delta * base_rot).as_euler("xyz"))


class GraspNode(Node):
    def __init__(self):
        super().__init__("valve_grasp_node")
        self.logger = get_logger("valve_grasp_node")

        self.pos_pub = self.create_publisher(PosCmd, "/pos_cmd", 10)
        self.joint_pub = self.create_publisher(JointState, "/joint_states", 10)

        self.end_pose = None
        self.joint_state = None
        self.create_subscription(Pose, "/end_pose", self._on_end_pose, 10)
        self.create_subscription(
            JointState, "/joint_states_single", self._on_joint_states, 10
        )

        self.subscription = self.create_subscription(
            PoseStamped, "/red_ball_pose", self._on_target, 1
        )
        self.logger.info("waiting for /red_ball_pose ...")

    def _on_end_pose(self, msg):
        self.end_pose = msg

    def _on_joint_states(self, msg):
        self.joint_state = msg

    def _wait_for_feedback(self, timeout=5.0):
        deadline = time.time() + timeout
        while rclpy.ok() and self.end_pose is None:
            rclpy.spin_once(self, timeout_sec=0.1)
            if time.time() > deadline:
                self.logger.error("timed out waiting for /end_pose")
                return False
        return True

    def _spin_for(self, seconds):
        end = time.time() + seconds
        while rclpy.ok() and time.time() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def _send_pos(self, x, y, z, roll, pitch, yaw, gripper, settle=SETTLE_S):
        cmd = PosCmd()
        cmd.x = float(x)
        cmd.y = float(y)
        cmd.z = float(z)
        cmd.roll = float(roll)
        cmd.pitch = float(pitch)
        cmd.yaw = float(yaw)
        cmd.gripper = float(gripper)
        cmd.mode1 = 0
        cmd.mode2 = 0
        self.pos_pub.publish(cmd)
        self._spin_for(settle)

    def _send_gripper(self, gripper, settle=0.8):
        if self.end_pose is None:
            self.logger.error("no /end_pose received, cannot hold pose")
            return
        ep = self.end_pose
        roll, pitch, yaw = quat_to_rpy(
            ep.orientation.x, ep.orientation.y,
            ep.orientation.z, ep.orientation.w,
        )
        self._send_pos(
            ep.position.x, ep.position.y, ep.position.z,
            roll, pitch, yaw, gripper, settle=settle,
        )

    def _send_joints(self, positions, settle=SETTLE_S):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "piper_single"
        msg.name = list(JOINT_NAMES)
        padded = list(positions) + [0.0] * (7 - len(positions))
        msg.position = padded
        self.joint_pub.publish(msg)
        self._spin_for(settle)

    def _on_target(self, msg: PoseStamped):
        self.subscription.destroy()
        p = msg.pose.position
        self.logger.info(
            f"target pose: pos=({p.x:.3f}, {p.y:.3f}, {p.z:.3f})"
        )

        if not self._wait_for_feedback():
            self._shutdown("no driver feedback on /end_pose")
            return

        roll, pitch, yaw = quat_to_rpy(
            msg.pose.orientation.x, msg.pose.orientation.y,
            msg.pose.orientation.z, msg.pose.orientation.w,
        )

        for cycle in range(NUM_CYCLES):
            self.logger.info(f"--- cycle {cycle + 1}/{NUM_CYCLES} ---")
            if not self._do_cycle(msg.pose, roll, pitch, yaw):
                self._shutdown(f"cycle {cycle + 1} failed")
                return
            self.logger.info(f"--- cycle {cycle + 1} done ---")
            time.sleep(1.0)
        

        # 指定后置位姿为变量
        px = 0.25
        py = -0.1
        pz = 0.42
        proll = 1.57
        ppitch = 0.0
        pyaw = 1.57
        self._send_pos(px, py, pz, proll, ppitch, pyaw, GRIPPER_CLOSE, settle=2.0)
        self.logger.info("ready to ahead")
        self._send_pos(px+0.05, py, pz, proll, ppitch, pyaw, GRIPPER_CLOSE, settle=2.0)
        self._send_pos(px, py, pz, proll, ppitch, pyaw, GRIPPER_CLOSE, settle=2.0)
        
        self.logger.info("returning home and closing gripper")
        self._send_joints(ZERO_JOINTS, settle=2.5)
        self._shutdown("all cycles completed")

    def _do_cycle(self, target: Pose, roll, pitch, yaw) -> bool:
        self.logger.info("[cycle] 1. pre-grasp")
        self._send_pos(
            target.position.x - PRE_GRASP_OFFSET_X,
            target.position.y, target.position.z,
            roll, pitch, yaw, GRIPPER_OPEN, settle=2.0,
        )

        self.logger.info("[cycle] 2. approach")
        gx = target.position.x - PRE_GRASP_OFFSET_X + GRASP_ADVANCE_X
        gy = target.position.y
        gz = target.position.z
        self._send_pos(gx, gy, gz, roll, pitch, yaw, GRIPPER_OPEN, settle=1.5)

        self.logger.info("[cycle] 3. close gripper")
        self._send_pos(gx, gy, gz, roll, pitch, yaw, GRIPPER_CLOSE, settle=1.0)

        self.logger.info("[cycle] 4. turn valve")
        cx = gx
        cy = gy
        cz = gz - WAYPOINT_RADIUS
        last = (gx, gy, gz, roll, pitch, yaw)
        for i in range(WAYPOINTS):
            theta = TURN_ANGLE_RAD * i / max(1, (WAYPOINTS - 1))
            x = cx
            y = cy - WAYPOINT_RADIUS * math.sin(theta)
            z = cz + WAYPOINT_RADIUS * math.cos(theta)
            nr, np_, ny = rotate_x_in_base(roll, pitch, yaw, theta)
            self._send_pos(x, y, z, nr, np_, ny,
                           GRIPPER_CLOSE, settle=WAYPOINT_DT)
            last = (x, y, z, nr, np_, ny)
        self._spin_for(0.5)

        self.logger.info("[cycle] 5. release")
        x, y, z, r, p_, yw = last
        self._send_pos(x, y, z, r, p_, yw, GRIPPER_OPEN, settle=1.0)

        self.logger.info("[cycle] 6. retreat")
        self._send_pos(x - RETREAT_X, y, z, r, p_, yw,
                       GRIPPER_OPEN, settle=1.5)
        return True

    def _shutdown(self, reason: str):
        self.logger.info(f"shutting down: {reason}")
        try:
            self.destroy_node()
        finally:
            if rclpy.ok():
                rclpy.shutdown()


def main():
    rclpy.init()
    node = GraspNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node._shutdown("keyboard interrupt")
    except Exception as exc:
        node.logger.error(f"unexpected error: {exc}")
        node._shutdown("unexpected error")


if __name__ == "__main__":
    main()
