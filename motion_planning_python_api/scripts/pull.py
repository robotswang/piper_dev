#!/usr/bin/env python3
"""
grasp_node.py
实时订阅 /red_ball_pose，用 MoveItPy 规划并执行一次抓取、拧开门把手，完成后回零并停止程序
"""

import time
import rclpy
import numpy as np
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
from builtin_interfaces.msg import Duration
from tf_transformations import quaternion_multiply, quaternion_from_euler
from moveit_msgs.srv import GetCartesianPath
from geometry_msgs.msg import Pose
from geometry_msgs.msg import Quaternion
from tf_transformations import quaternion_multiply, quaternion_about_axis
import math
import copy
from tf_transformations import quaternion_multiply, quaternion_from_euler

# -------------------- 参数 --------------------
GROUP_NAME = "arm"            # SRDF <group name="arm">
EE_LINK   = "link6"           # 末端 link
BASE_FRAME = "base_link"
GRIPPER_GROUP = "gripper"     # SRDF <group name="gripper">
CONTROLLERS = []              # 可根据 moveit_controllers.yaml 设置控制器名称
# --------------------------------------------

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
            PoseStamped, '/red_ball_pose', self.pose_cb, 10)

        # 缓存上一次目标
        self.last_pose = None
        self.last_plan_stamp = self.get_clock().now()

        self.logger.info("GraspNode started, waiting for one /red_ball_pose ...")

    def pose_cb(self, msg: PoseStamped):
        """收到视觉目标后执行一次抓取、拧把手并回零"""
        now = self.get_clock().now()

        # 打印接收到的数据
        self.logger.info("📨 收到视觉数据:")
        self.logger.info(f"  位置: x={msg.pose.position.x:.3f}, y={msg.pose.position.y:.3f}, z={msg.pose.position.z:.3f}")
        self.logger.info(f"  姿态: x={msg.pose.orientation.x:.3f}, y={msg.pose.orientation.y:.3f}, z={msg.pose.orientation.z:.3f}, w={msg.pose.orientation.w:.3f}")
        # 简单防抖：距离变化>1 cm 或 2 秒未更新
        if self.last_pose:
            dx = msg.pose.position.x - self.last_pose.position.x
            dy = msg.pose.position.y - self.last_pose.position.y
            dz = msg.pose.position.z - self.last_pose.position.z
            if np.linalg.norm([dx, dy, dz]) < 0.01 and (now - self.last_plan_stamp).nanoseconds < 2e9:
                return

        self.last_pose = msg.pose
        self.last_plan_stamp = now
        self.logger.info(f"New target: {msg.pose.position}")

        # 取消订阅以确保只执行一次
        self.subscription.destroy()
        self.logger.info("Unsubscribed from /red_ball_pose to perform single grasp")

        # ---------- 1. 移动到预抓取位置 ----------
        pre_grasp = PoseStamped()
        pre_grasp.header.frame_id = BASE_FRAME
        pre_grasp.pose.position.x = msg.pose.position.x - 0.15 # 目标前方15cm
        pre_grasp.pose.position.y = msg.pose.position.y - 0.10
        pre_grasp.pose.position.z = msg.pose.position.z - 0.03 # 目标下方3cm
        pre_grasp.pose.orientation = msg.pose.orientation

        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=pre_grasp, pose_link=EE_LINK)
        plan_result = self.arm.plan()
        if plan_result:
            self.logger.info("Moving to pre-grasp position ...")
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Pre-grasp execution failed: {str(e)}")
                self.shutdown_node("Pre-grasp execution failed")
                return
        else:
            self.logger.error("Pre-grasp planning failed")
            self.shutdown_node("Pre-grasp planning failed")
            return
    
        # ---------- 2. 打开抓夹 ----------
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="open")
        plan_result = self.gripper.plan()
        if plan_result:
            self.logger.info("Opening gripper ...")
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Gripper open execution failed: {str(e)}")
                self.shutdown_node("Gripper open execution failed")
                return
        else:
            self.logger.error("Gripper open planning failed")
            self.shutdown_node("Gripper open planning failed")
            return

        # ---------- 3. 移动到抓取位置 ----------
        target = PoseStamped()
        target.header.frame_id = BASE_FRAME
        target.pose.position.x = pre_grasp.pose.position.x + 0.05
        target.pose.position.y = pre_grasp.pose.position.y
        target.pose.position.z = pre_grasp.pose.position.z
        target.pose.orientation = pre_grasp.pose.orientation

        self.arm.set_start_state_to_current_state()
        self.arm.set_goal_state(pose_stamped_msg=target, pose_link=EE_LINK)
        plan_result = self.arm.plan()
        if plan_result:
            self.logger.info("Moving to grasp position ...")
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Grasp execution failed: {str(e)}")
                self.shutdown_node("Grasp execution failed")
                return
        else:
            self.logger.error("Grasp planning failed")
            self.shutdown_node("Grasp planning failed")
            return
        
        # ---------- 4. 关闭抓夹 ----------
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="close")
        plan_result = self.gripper.plan()
        if plan_result:
            self.logger.info("Closing gripper ...")
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Gripper close execution failed: {str(e)}")
                self.shutdown_node("Gripper close execution failed")
                return
        else:
            self.logger.error("Gripper close planning failed")
            self.shutdown_node("Gripper close planning failed")
            return

        # ---------- 5. 拧开门把手（绕末端X轴旋转） ----------

        self.logger.info("🔄 开始执行门把手旋转动作（YZ平面圆周运动）...")

        try:
            cartesian_node = CartesianMotionNode()

            RADIUS = 0.12        # 圆周运动半径
            NUM_POINTS = 30        # 路径点数量
            MAX_STEP = 0.01        # 最大步长 1cm
            JUMP_THRESHOLD = 0.0   # 跳跃阈值（严格限制）
            Max_ANGLE = np.radians(60)
            CIRCLE_CENTER = np.array([target.pose.position.x, target.pose.position.y + RADIUS, target.pose.position.z])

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
                y = CIRCLE_CENTER[1] - RADIUS * np.cos(theta)
                z = CIRCLE_CENTER[2] - RADIUS * np.sin(theta)

                # 绕X轴顺时针旋转theta角度的四元数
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

                self.logger.info(f"Waypoint {i+1}/{NUM_POINTS}: Position ({x}, {y}, {z}), Orientation ({q_new[0]}, {q_new[1]}, {q_new[2]}, {q_new[3]})")

            fraction, trajectory_msg = cartesian_node.plan_cartesian_path(
                waypoints=waypoints,
                group_name=GROUP_NAME,
                base_link=BASE_FRAME,
                max_step=MAX_STEP,
                jump_threshold=JUMP_THRESHOLD
            )

            if fraction >= 0.1:
                self.logger.info(f"✅ 笛卡尔路径规划成功！完成度: {fraction:.2f}")
                executor = TrajectoryExecutor()
                joint_trajectory = JointTrajectory()
                joint_trajectory.joint_names = trajectory_msg.joint_trajectory.joint_names
                joint_trajectory.points = trajectory_msg.joint_trajectory.points
                joint_trajectory.header.frame_id = BASE_FRAME
                joint_trajectory.header.stamp = self.get_clock().now().to_msg()

                if executor.send_trajectory(joint_trajectory):
                    self.logger.info("🎉 圆周运动执行完成！")
                else:
                    self.logger.error("❌ 轨迹执行失败")
            else:
                self.logger.error(f"❌ 笛卡尔路径规划失败，覆盖率: {fraction:.2f}")

            time.sleep(1.0)

        except Exception as e:
            self.logger.error(f"❌ 拧门把手时出错: {str(e)}")

        # ---------- 5.4 获取末端近似位姿 ----------
        try:
            if len(waypoints) != NUM_POINTS:
                self.logger.warn(f"waypoints 长度 {len(waypoints)} != NUM_POINTS {NUM_POINTS}")
            
            # 根据 fraction 反推当前末端位姿索引
            n = int(fraction * (NUM_POINTS - 1))
            # self.logger.info(f"📊 计算n的值：fraction={fraction:.4f}，NUM_POINTS={NUM_POINTS}，n={n}")            
            executed_pose = waypoints[n]  # PoseStamped
            self.logger.info(f"近似末端位姿（fraction={fraction:.2f}）: "
                            f"位置({executed_pose.pose.position.x:.3f}, "
                            f"{executed_pose.pose.position.y:.3f}, "
                            f"{executed_pose.pose.position.z:.3f}), "
                            f"姿态({executed_pose.pose.orientation.x:.3f}, "
                            f"{executed_pose.pose.orientation.y:.3f}, "
                            f"{executed_pose.pose.orientation.z:.3f}, "
                            f"{executed_pose.pose.orientation.w:.3f})")
        except Exception as e:
            executed_pose = None
            self.logger.warn(f"获取末端位姿失败: {str(e)}")

        # ---------- 5.5 后伸动作 ----------
        if executed_pose:
            forward_pose = PoseStamped()
            forward_pose.header.frame_id = BASE_FRAME
            # 沿 X 方向后退 5cm
            forward_pose.pose.position.x = executed_pose.pose.position.x - 0.02
            forward_pose.pose.position.y = executed_pose.pose.position.y
            forward_pose.pose.position.z = executed_pose.pose.position.z
            forward_pose.pose.orientation = executed_pose.pose.orientation

            try:
                self.arm.set_start_state_to_current_state()
                self.arm.set_goal_state(pose_stamped_msg=forward_pose, pose_link=EE_LINK)
                plan_result = self.arm.plan()
                if plan_result:
                    self.logger.info("执行后伸动作...")
                    self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                    self.logger.info("✅ 后伸完成")
                    time.sleep(1.0)

                else:
                    self.logger.warn("后伸规划失败")
            except Exception as e:
                self.logger.warn(f"后伸执行异常: {str(e)}")
        else:
            self.logger.info("跳过后伸动作，末端位姿不可用")

        # ---------- 5. 归位门把手（绕末端X轴旋转） ---------
        try:
            reversed_waypoints = waypoints[n::-1]  # 倒序
            self.logger.info(f"📊 切片后reversed_waypoints数量：{len(reversed_waypoints)}")
            modified_waypoints = []
            for wp in reversed_waypoints:
                # 复制原始位姿（避免修改原数据）
                new_wp = copy.deepcopy(wp)
                # x坐标减0.02（假设位姿的位置信息在wp.pose.position.x）
                new_wp.pose.position.x -= 0.02
                modified_waypoints.append(new_wp)
    
            fraction, trajectory_msg = cartesian_node.plan_cartesian_path(
                waypoints=modified_waypoints,
                group_name=GROUP_NAME,
                base_link=BASE_FRAME,
                max_step=MAX_STEP,
                jump_threshold=JUMP_THRESHOLD
            )

            if fraction >= 0.1:
                self.logger.info(f"✅ 笛卡尔路径规划成功！完成度: {fraction:.2f}")
                executor = TrajectoryExecutor()
                joint_trajectory = JointTrajectory()
                joint_trajectory.joint_names = trajectory_msg.joint_trajectory.joint_names
                joint_trajectory.points = trajectory_msg.joint_trajectory.points
                joint_trajectory.header.frame_id = BASE_FRAME
                joint_trajectory.header.stamp = self.get_clock().now().to_msg()

                if executor.send_trajectory(joint_trajectory):
                    self.logger.info("🎉 圆周运动执行完成！")
                else:
                    self.logger.error("❌ 轨迹执行失败")
            else:
                self.logger.error(f"❌ 笛卡尔路径规划失败，覆盖率: {fraction:.2f}")

            time.sleep(1.0)

        except Exception as e:
            self.logger.error(f"❌ 拧门把手时出错: {str(e)}")

        # ---------- 6. 打开夹爪 ----------
        self.gripper.set_start_state_to_current_state()
        self.gripper.set_goal_state(configuration_name="open")
        plan_result = self.gripper.plan()
        if plan_result:
            try:
                self.moveit.execute(plan_result.trajectory, controllers=CONTROLLERS)
                self.logger.info("✅ 夹爪已打开")
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Gripper open execution failed: {str(e)}")
                self.shutdown_node("Gripper open execution failed")
                return
        else:
            self.logger.error("Gripper open planning failed")
            self.shutdown_node("Gripper open planning failed")
            return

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
                time.sleep(1.0)
            except Exception as e:
                self.logger.error(f"Gripper close execution failed: {str(e)}")
                self.shutdown_node("Gripper close execution failed")
                return
        else:
            self.logger.error("Gripper close planning failed")
            self.shutdown_node("Gripper close planning failed")
            return
        
        # ---------- 8. 关闭节点 ----------
        self.shutdown_node("Grasp and handle rotation completed successfully")

    def shutdown_node(self, reason):
        """关闭节点"""
        self.logger.info(f"Shutting down node: {reason}")
        self.destroy_node()
        rclpy.shutdown()

class CartesianMotionNode(Node):
    def __init__(self):
        super().__init__("cartesian_motion_node")
        # 订阅 /joint_states
        self.joint_state = None
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            10
        )
        while self.joint_state is None and rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.1)

        # 创建笛卡尔路径服务客户端
        self.client = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        while not self.client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info("等待 /compute_cartesian_path 服务启动...")

    def joint_state_callback(self, msg):
        self.joint_state = msg

    def get_current_joint_state(self):
        return self.joint_state

    def plan_cartesian_path(self, waypoints, group_name, base_link, max_step=0.01, jump_threshold=2.0):
        """调用服务计算笛卡尔路径"""
        request = GetCartesianPath.Request()
        request.header.frame_id = base_link
        request.start_state.joint_state = self.get_current_joint_state()
        request.group_name = group_name
        request.link_name = ""  # 自动推断末端执行器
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
    def __init__(self, action_name="/arm_controller/follow_joint_trajectory"):
        super().__init__("trajectory_executor")
        self._action_client = ActionClient(self, FollowJointTrajectory, action_name)

    def send_trajectory(self, joint_trajectory):
        self.get_logger().info("正在发送轨迹到控制器...")

        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error("控制器 action server 未启动！")
            return False

        goal_msg = FollowJointTrajectory.Goal()
        goal_msg.trajectory = joint_trajectory
        # 设置容忍时间
        goal_msg.goal_time_tolerance = Duration(sec=1)

        future = self._action_client.send_goal_async(goal_msg)
        rclpy.spin_until_future_complete(self, future)

        if not future.result():
            self.get_logger().error("目标被拒绝！")
            return False

        goal_handle = future.result()
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        if result_future.result().status == 4:  # SUCCEEDED
            self.get_logger().info("轨迹执行成功！")
            return True
        else:
            self.get_logger().error(f"轨迹执行失败，状态码: {result_future.result().status}")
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