#!/usr/bin/env python3
"""
grasp_node.py
实时订阅 /red_ball_pose，用 MoveItPy 规划并执行一次抓取、拧开门把手，完成后回零并停止程序
(已重构为支持循环执行, 并修复了错误处理和转动逻辑)
"""

import time
import rclpy
import copy
import numpy as np
import ctypes
ctypes.CDLL('libX11.so').XInitThreads()
from rclpy.node import Node
from rclpy.logging import get_logger
from geometry_msgs.msg import PoseStamped
from moveit.planning import MoveItPy
from moveit.core.robot_state import RobotState
from rclpy.action import ActionClient
from sensor_msgs.msg import JointState
from moveit_msgs.srv import GetCartesianPath
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Duration
from tf_transformations import quaternion_multiply, quaternion_from_euler
from moveit_msgs.srv import GetCartesianPath
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from tf_transformations import quaternion_multiply, quaternion_about_axis
import math
from tf_transformations import quaternion_multiply, quaternion_from_euler

# -------------------- 参数 --------------------
GROUP_NAME = "arm"            # SRDF <group name="arm">
EE_LINK   = "link6"           # 末端 link
BASE_FRAME = "base_link"
GRIPPER_GROUP = "gripper"     # SRDF <group name="gripper">
CONTROLLERS = []              # 可根据 moveit_controllers.yaml 设置控制器名称
# --------------------------------------------

"""
ros2 topic pub /red_ball_pose geometry_msgs/PoseStamped "header:
  stamp: {sec: 0, nanosec: 0}
  frame_id: 'base_link'
pose:
  position: {x: 0.4, y: 0.0, z: 0.42}
  orientation: {x: -0.5, y: 0.5, z: -0.5, w: 0.5}"
"""

class GraspNode(Node):
    def __init__(self):
        super().__init__('grasp_node')

        # MoveItPy
        self.moveit = MoveItPy(node_name="moveit_py_grasp")
        self.arm = self.moveit.get_planning_component(GROUP_NAME)
        self.gripper = self.moveit.get_planning_component(GRIPPER_GROUP)
        self.logger = get_logger("grasp_node")

        # 订阅视觉结果（仅处理一次）
        self.subscription = self.create_subscription(
            PoseStamped, '/red_ball_pose', self.pose_cb, 1)

        self.logger.info("GraspNode started, waiting for one /red_ball_pose ...")

    def pose_cb(self, msg: PoseStamped):
        """收到视觉目标后执行一次抓取、拧把手并回零"""
        now = self.get_clock().now()

        # ----------------------------------------------
        # 打印接收到的数据
        self.logger.info("📨 收到视觉数据:")
        self.logger.info(f"  位置: x={msg.pose.position.x:.3f}, y={msg.pose.position.y:.3f}, z={msg.pose.position.z:.3f}")
        self.logger.info(f"  姿态: x={msg.pose.orientation.x:.3f}, y={msg.pose.orientation.y:.3f}, z={msg.pose.orientation.z:.3f}, w={msg.pose.orientation.w:.3f}")

        # 取消订阅以确保只执行一次
        self.subscription.destroy()
        self.logger.info("Unsubscribed from /red_ball_pose to perform grasp")

        # ----------------------------------------------
        # --- 循环执行抓取和转动 ---
        # ----------------------------------------------
        
        NUM_CYCLES = 3  # <--- 在这里自定义循环次数
        self.logger.info(f"将执行 {NUM_CYCLES} 次抓取-转动循环...")

        for j in range(NUM_CYCLES):
            self.logger.info(f"--- 🔄 开始第 {j+1}/{NUM_CYCLES} 次循环 ---")
            
            # 调用封装好的循环函数
            # 注意：这里我们传入原始的 msg，循环函数将基于它重新计算目标
            success = self.perform_grasp_and_turn_cycle(msg, j, NUM_CYCLES) 
            
            if not success:
                # 如果函数返回 False，说明发生错误，停止所有操作
                self.logger.error(f"第 {j+1} 次循环失败。正在中止任务。")
                self.shutdown_node(f"Cycle {j+1} failed")
                return # 停止 pose_cb
            
            self.logger.info(f"--- ✅ 第 {j+1}/{NUM_CYCLES} 次循环成功 ---")
            time.sleep(1.0) # 可以在两次循环之间短暂暂停

        self.logger.info(f"🎉 全部 {NUM_CYCLES} 次循环执行完毕。")


        # ----------------------------------------------
        # --- 所有循环完成后，执行收尾动作 ---
        # ----------------------------------------------

        # ---------- 7. 返回零位姿 ----------
        self.logger.info("🔙 返回初始位置...")
        self.arm.set_start_state_to_current_state()
        try:
            # 使用set_goal_state配置命名状态
            self.arm.set_goal_state(configuration_name="zero")
            
            plan_result = self.arm.plan()
            if plan_result:
                try:
                    self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                    self.logger.info("✅ 已回到零位姿")
                except Exception as e:
                    self.logger.error(f"Return to zero execution failed: {str(e)}")
            else:
                self.logger.error("回零规划失败")

        except Exception as e:
            self.logger.error(f"设置回零目标失败: {str(e)}")
        
        # ---------- 8. 关闭夹爪 ----------
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="close")
        plan_result = self.gripper.plan()
        if plan_result:
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                self.logger.info("✅ 夹爪已关闭")
            except Exception as e:
                self.logger.error(f"Gripper close execution failed: {str(e)}")
                self.shutdown_node("Gripper close execution failed")
                return
        else:
            self.logger.error("Gripper close planning failed")
            self.shutdown_node("Gripper close planning failed")
            return
        
        # ---------- 9. 关闭节点 ----------
        self.shutdown_node("All cycles completed successfully")

    def perform_grasp_and_turn_cycle(self, msg: PoseStamped, j: int, NUM_CYCLES: int) -> bool:
        """
        执行一个完整的“抓取-转动-释放”循环
        返回 True 表示成功, False 表示失败
        """
        
        # ---------- 1. 移动到预抓取位置 ----------
        self.logger.info("[Cycle] 1. 移动到预抓取位置 ...")
        target = PoseStamped()
        target.header.frame_id = BASE_FRAME
        target.pose.position.x = msg.pose.position.x - 0.15 # 目标前方
        target.pose.position.y = msg.pose.position.y 
        target.pose.position.z = msg.pose.position.z
        target.pose.orientation = msg.pose.orientation

        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=target, pose_link=EE_LINK)
        plan_result = self.arm.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 预抓取规划失败")
            return False # <--- 修正：返回 False
        
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
        except Exception as e:
            self.logger.error(f"[Cycle] 预抓取执行失败: {str(e)}")
            return False # <--- 修正：返回 False
        
        # ---------- 2. 打开抓夹 ----------
        self.logger.info("[Cycle] 2. 打开抓夹 ...")
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="open")
        plan_result = self.gripper.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 抓夹打开规划失败")
            return False # <--- 修正：返回 False
        
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
            time.sleep(0.1)
        except Exception as e:
            self.logger.error(f"[Cycle] 抓夹打开执行失败: {str(e)}")
            return False # <--- 修正：返回 False

        # ---------- 3. 移动到抓取位置 ----------
        self.logger.info("[Cycle] 3. 移动到抓取位置 ...")
        # 【重要】target 是一个对象。我们必须在
        # 步骤1的 target 基础上继续修改，而不是重新创建。
        # 您的原始代码在每次循环都基于 msg 重新创建 target，
        # 这里的 target 继承自步骤1
        target.pose.position.x += 0.05

        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=target, pose_link=EE_LINK)
        plan_result = self.arm.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 抓取规划失败")
            return False # <--- 修正：返回 False
        
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
            time.sleep(0.1)
        except Exception as e:
            self.logger.error(f"[Cycle] 抓取执行失败: {str(e)}")
            return False # <--- 修正：返回 False
        
        
        # ---------- 4. 关闭抓夹 ----------
        self.logger.info("[Cycle] 4. 关闭抓夹 ...")
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="close")
        plan_result = self.gripper.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 抓夹关闭规划失败")
            return False # <--- 修正：返回 False
        
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
        except Exception as e:
            self.logger.error(f"[Cycle] 抓夹关闭执行失败: {str(e)}")
            return False # <--- 修正：返回 False

        # ---------- 5. 转动阀门 (已修复逻辑) ----------
        self.logger.info("[Cycle] 5. 🔄 开始执行门把手旋转动作...")
        try:
            cartesian_node = CartesianMotionNode()

            RADIUS = 0.12        # 圆周运动半径
            NUM_POINTS = 50        # 路径点数量
            MAX_STEP = 0.01        # 最大步长 1cm
            JUMP_THRESHOLD = 0.0   # 跳跃阈值（严格限制）

            if j != NUM_CYCLES - 1:
                Max_ANGLE = np.radians(120)
            else:
                Max_ANGLE = np.radians(60)
             
            CIRCLE_CENTER = np.array([target.pose.position.x, target.pose.position.y, target.pose.position.z - RADIUS])

            initial_orientation = target.pose.orientation
            q0 = [
                initial_orientation.x,
                initial_orientation.y,
                initial_orientation.z,
                initial_orientation.w
            ]

            waypoints = []
            for i in range(NUM_POINTS):
                theta = Max_ANGLE * i / (NUM_POINTS - 1)
                x = CIRCLE_CENTER[0]
                y = CIRCLE_CENTER[1] - RADIUS * np.sin(theta)
                z = CIRCLE_CENTER[2] + RADIUS * np.cos(theta)

                # 绕X轴逆时针旋转theta角度的四元数
                q_rot = [np.sin(theta/2), 0, 0, np.cos(theta/2)]
                q_new = quaternion_multiply(q_rot, q0)

                orientation_msg = Quaternion()
                orientation_msg.x = q_new[0]
                orientation_msg.y = q_new[1]
                orientation_msg.z = q_new[2]
                orientation_msg.w = q_new[3]

                wp = PoseStamped()
                wp.header.frame_id = BASE_FRAME
                wp.header.stamp = self.get_clock().now().to_msg()
                wp.pose.position.x = x
                wp.pose.position.y = y
                wp.pose.position.z = z
                wp.pose.orientation = orientation_msg
                waypoints.append(wp)
            
            # (省略了循环内的 logger info 以保持简洁)

            fraction, trajectory_msg = cartesian_node.plan_cartesian_path(
                waypoints=waypoints,
                group_name=GROUP_NAME,
                base_link=BASE_FRAME,
                max_step=MAX_STEP,
                jump_threshold=JUMP_THRESHOLD
            )
            cartesian_node.destroy_node()

            if fraction >= 0.1:
                self.logger.info(f"✅ 笛卡尔路径规划成功！完成度: {fraction:.2f}")
                executor = TrajectoryExecutor()
                # 确保 executor 初始化成功
                if not executor.is_server_ready():
                    self.logger.error("❌ TrajectoryExecutor未能连接到Action Server")
                    return False

                joint_trajectory = JointTrajectory()
                joint_trajectory.joint_names = trajectory_msg.joint_trajectory.joint_names
                joint_trajectory.points = trajectory_msg.joint_trajectory.points
                joint_trajectory.header.frame_id = BASE_FRAME
                joint_trajectory.header.stamp.sec = 0
                joint_trajectory.header.stamp.nanosec = 0

                if not joint_trajectory.points:
                    self.logger.error("❌ 笛卡尔轨迹点为空，无法发送")
                    return False

                last_time = 0.0
                for point in joint_trajectory.points:
                    current_time = (
                        point.time_from_start.sec
                        + point.time_from_start.nanosec * 1e-9
                    )
                    if current_time <= last_time:
                        current_time = last_time + 0.2
                        sec = int(current_time)
                        nanosec = int((current_time - sec) * 1e9)
                        point.time_from_start = Duration(sec=sec, nanosec=nanosec)
                    last_time = current_time

                    if not point.velocities:
                        point.velocities = [0.0] * len(joint_trajectory.joint_names)
                    if not point.accelerations:
                        point.accelerations = [0.0] * len(joint_trajectory.joint_names)

                if executor.send_trajectory(joint_trajectory):
                    self.logger.info("🎉 圆周运动执行完成！")
                    if j != NUM_CYCLES - 1:
                        time.sleep(0.5)
                    else:
                        time.sleep(2.0)

                else:
                    self.logger.error("❌ 轨迹执行失败")
                    executor.destroy_node()
                    return False # <--- 修正：返回 False
                executor.destroy_node()
            else:
                self.logger.error(f"❌ 笛卡尔路径规划失败，覆盖率: {fraction:.2f}")
                return False # <--- 修正：返回 False

        except Exception as e:
            self.logger.error(f"[Cycle] ❌ 拧门把手时出错: {str(e)}")


        # ---------- 6. 打开夹爪 ----------
        self.logger.info("[Cycle] 6. 打开夹爪 (释放)...")
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="open")
        plan_result = self.gripper.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 释放夹爪规划失败")
            return False # <--- 修正：返回 False
            
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
            self.logger.info("✅ 夹爪已打开 (释放)")
        except Exception as e:
            self.logger.error(f"[Cycle] 释放夹爪执行失败: {str(e)}")
            return False # <--- 修正：返回 False

        # ---------- 5.5 回退到安全位置 (基于最后一个waypoint的X轴-0.09) ----------
        self.logger.info("[Cycle] 5.5 回退到安全位置 (X轴-0.09)...")
        
        # 使用最后一个waypoint作为基准
        retreat_target = waypoints[-1]
        
        retreat_target.pose.position.x -= 0.09
        
        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=retreat_target, pose_link=EE_LINK)
        plan_result = self.arm.plan()
        
        if not plan_result:
            self.logger.error("[Cycle] 回退规划失败")
            return False
        
        try:
            self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
            self.logger.info("✅ 回退移动完成")
            time.sleep(0.1)
        except Exception as e:
            self.logger.error(f"[Cycle] 回退执行失败: {str(e)}")
            return False

        # 整个循环成功
        return True

    def shutdown_node(self, reason):
        """关闭节点"""
        self.logger.info(f"Shutting down node: {reason}")
        self.destroy_node()
        rclpy.shutdown()

class CartesianMotionNode(Node):
    def __init__(self):
        super().__init__(f"cartesian_motion_node_{int(time.time() * 1000)}")
        # 订阅 /joint_states
        self.joint_state = None
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )
        self.get_logger().info("CartesianMotionNode 等待 /joint_states...")
        while self.joint_state is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

        # 创建笛卡尔路径服务客户端
        self.client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.get_logger().info("等待 /compute_cartesian_path 服务启动...")
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("等待 /compute_cartesian_path 服务启动...", once=True)

    def joint_state_callback(self, msg):
        self.joint_state = msg

    def get_current_joint_state(self):
        # 在 __init__ 中已经确保 self.joint_state 不是 None
        return self.joint_state

    def plan_cartesian_path(self, waypoints, group_name, base_link, max_step=0.01, jump_threshold=2.0):
        """调用服务计算笛卡尔路径"""
        request = GetCartesianPath.Request()
        request.header.frame_id = base_link
        request.start_state.joint_state = self.get_current_joint_state()
        request.group_name = group_name
        request.link_name = EE_LINK  # 自动推断末端执行器
        request.waypoints = [wp.pose for wp in waypoints]
        request.max_step = max_step
        request.jump_threshold = jump_threshold
        request.avoid_collisions = True

        future = self.client.call_async(request)
        rclpy.spin_until_future_complete(self, future)

        if future.result() is not None:
            response = future.result()
            return response.fraction, response.solution
        else:
            self.get_logger().error("服务调用失败")
            return 0.0, None


class TrajectoryExecutor(Node):
    def __init__(self, action_name="/arm_controller/follow_joint_trajectory", node_name=None):
        if node_name is None:
            node_name = f"trajectory_executor_{int(time.time() * 1000)}"
        super().__init__(node_name)
        self._action_client = ActionClient(self, FollowJointTrajectory, action_name)
        self._server_ready = False
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(f"控制器 action server '{action_name}' 未启动！")
        else:
            self.get_logger().info(f"控制器 action server '{action_name}' 已连接。")
            self._server_ready = True
            
    def is_server_ready(self):
        return self._server_ready

    def send_trajectory(self, joint_trajectory):
        self.get_logger().info("正在发送轨迹到控制器...")

        if not self.is_server_ready():
            self.get_logger().error("Action server 未准备好。")
            return False

        goal_msg = FollowJointTrajectory.Goal()
        goal_msg.trajectory = joint_trajectory
        # 设置容忍时间
        goal_msg.goal_time_tolerance = Duration(sec=1)

        future = self._action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future)

        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().error("目标被拒绝！")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        result = result_future.result()
        if result.status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info("轨迹执行成功！")
            return True

        error_code = result.result.error_code
        self.get_logger().error(f"轨迹执行失败，错误码: {error_code}")
        return False
        
def main():
    rclpy.init()
    node = GraspNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.logger.info("Node interrupted by user")
        node.shutdown_node("User interrupt")
    except Exception as e:
        node.logger.error(f"Unexpected error: {str(e)}")
        node.shutdown_node("Unexpected error")


if __name__ == "__main__":
    main()
