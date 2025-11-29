#!/usr/bin/env python3
import os
import time
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge
import cv2
import numpy as np
import message_filters
import tf_transformations
import tf2_ros
from geometry_msgs.msg import TransformStamped
from geometry_msgs.msg import PoseStamped
from scipy.spatial.transform import Rotation as R
from ultralytics import YOLO
from pathlib import Path

# 数据集：门把手

class DebugRedBall(Node):
    def __init__(self):
        super().__init__('debug_red_ball')

        # YOLO检测阈值
        self.conf_threshold = 0.1
        self.id = 0

        # --- 保存相关参数（可通过 ros2 参数覆盖） ---
        self.declare_parameter('save_dir', str(Path.home() / 'saved_frames'))
        self.declare_parameter('save_once', True)  # True = 只保存一次
        self.declare_parameter('save_rgb_filename', 'rgb_frame.png')
        self.declare_parameter('save_depth_filename', 'depth_frame.tiff')

        self.save_dir = Path(self.get_parameter('save_dir').get_parameter_value().string_value)
        self.save_once = bool(self.get_parameter('save_once').get_parameter_value().bool_value)
        self.save_rgb_filename = self.get_parameter('save_rgb_filename').get_parameter_value().string_value
        self.save_depth_filename = self.get_parameter('save_depth_filename').get_parameter_value().string_value

        # 标记是否已保存过
        self._has_saved = False

        # 初始化订阅者（请确认 topic 名称和你的系统一致）
        rgb_sub = message_filters.Subscriber(self, Image,
                                            '/ascamera_hp60c/camera_publisher/rgb0/image')
        depth_sub = message_filters.Subscriber(self, Image,
                                              '/ascamera_hp60c/camera_publisher/depth0/image_raw')
        info_sub = message_filters.Subscriber(self, CameraInfo,
                                             '/ascamera_hp60c/camera_publisher/rgb0/camera_info')
        self.target_pub = self.create_publisher(PoseStamped, '/red_ball_pose', 10)

        # 时间同步器
        ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub], queue_size=1, slop=0.1)
        ts.registerCallback(self.cb)

        # 初始化 CvBridge
        self.bridge = CvBridge()
        self.cnt = 0

        # 初始化 TF2 监听器
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # --- 加载 YOLO 模型（请确认路径正确） ---
        model_path = "/home/wjh/piper_ws/src/motion_planning_python_api/scripts/best.pt"
        self.model = YOLO(model_path)

        self.last_process_time = self.get_clock().now()
        self.last_boxes = []  # 保存最近一次检测结果
        self.last_conf = []   # 保存最近一次置信度

        # 创建显示窗口
        cv2.namedWindow("YOLO Detection", cv2.WINDOW_NORMAL)

        # 确保保存目录存在
        try:
            self.save_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self.get_logger().error(f"Failed to create save_dir {self.save_dir}: {e}")

        self.get_logger().info(f"Node started, waiting for synchronized RGB+Depth+Info...")
        self.get_logger().info(f"Save dir: {self.save_dir}  save_once: {self.save_once}")

    def _save_frames(self, rgb, depth):
        """保存 RGB（PNG）和深度（TIFF, 16-bit）到磁盘。"""
        try:
            timestamp = int(time.time() * 1000)
            # 文件路径（如果 save_once 为 True，使用固定文件名，否则附带时间戳）
            if self.save_once:
                rgb_path = self.save_dir / self.save_rgb_filename
                depth_path = self.save_dir / self.save_depth_filename
            else:
                rgb_path = self.save_dir / f"rgb_{timestamp}.png"
                depth_path = self.save_dir / f"depth_{timestamp}.tiff"

            # 保存 RGB（BGR -> PNG）
            # OpenCV expects BGR, rgb is already BGR from CvBridge in your code.
            cv2.imwrite(str(rgb_path), rgb)
            self.get_logger().info(f"Saved RGB image: {rgb_path}")

            # 处理 depth 保存为 16-bit TIFF（保持毫米或转换成毫米）
            depth_to_save = None

            # If it's already uint16, save directly
            if depth.dtype == np.uint16:
                depth_to_save = depth
            else:
                # If float (likely in meters), convert to mm and clip to uint16 range
                if np.issubdtype(depth.dtype, np.floating):
                    # assume meters -> convert to mm
                    depth_mm = (depth * 1000.0)
                    # handle NaNs / infs
                    depth_mm = np.nan_to_num(depth_mm, nan=0.0, posinf=0.0, neginf=0.0)
                    depth_mm = np.clip(depth_mm, 0, 65535)
                    depth_to_save = depth_mm.astype(np.uint16)
                else:
                    # other integer types (e.g., int32): try safe conversion
                    try:
                        depth_clipped = np.clip(depth, 0, 65535)
                        depth_to_save = depth_clipped.astype(np.uint16)
                    except Exception:
                        depth_to_save = (depth.astype(np.float32) * 1000.0).astype(np.uint16)

            # Finally write depth tiff
            # Use OpenCV imwrite which supports uint16 tiff
            if depth_to_save is not None:
                cv2.imwrite(str(depth_path), depth_to_save)
                self.get_logger().info(f"Saved depth image: {depth_path} (uint16 TIFF)")
            else:
                self.get_logger().error("Depth conversion failed, not saved.")

            # mark saved
            self._has_saved = True

        except Exception as e:
            self.get_logger().error(f"Failed to save frames: {e}")

    def cb(self, rgb_msg, depth_msg, info_msg):
        now = self.get_clock().now()
        
        # 转换图像消息
        try:
            rgb = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        except Exception as e:
            self.get_logger().error(f"Failed to convert rgb msg: {e}")
            return

        try:
            # keep raw depth as provided
            depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')
        except Exception as e:
            self.get_logger().error(f"Failed to convert depth msg: {e}")
            return

        # 限制频率：2Hz (0.5秒)
        if (now - self.last_process_time).nanoseconds < 5e8:
            return
        self.last_process_time = now

        self.get_logger().info("----------------------------")
        self.cnt += 1
        self.get_logger().info(f"Synced frame #{self.cnt}")

        # YOLO检测
        try:
            results = self.model(rgb, conf=self.conf_threshold, verbose=False)
        except Exception as e:
            self.get_logger().error(f"YOLO inference failed: {e}")
            return

        # 绘制检测框
        yolo_img = rgb.copy()
        for cls, xyxy, conf in zip(results[0].boxes.cls, results[0].boxes.xyxy, results[0].boxes.conf):
            x_min, y_min, x_max, y_max = xyxy.cpu().numpy()
            cls_id = int(cls)
            conf_score = float(conf.cpu().numpy())
            if cls_id == self.id:
                color = (0, 255, 0) if cls_id == 0 else (0, 0, 255)
                cv2.rectangle(yolo_img, (int(x_min), int(y_min)), (int(x_max), int(y_max)), color, 2)
                cv2.putText(yolo_img, f"ID:{cls_id} Conf:{conf_score:.2f}", (int(x_min), int(y_min)-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # --- 显示图像，不管有没有检测到目标 ---
        cv2.imshow("YOLO Detection", yolo_img)
        cv2.waitKey(1)

        # 如果还没有保存过，且检测到目标，保存一张 RGB 和一张 depth tiff
        # （按照你的要求只保存一张）
        if (not self._has_saved) and (len(results[0].boxes) > 0):
            # 这里直接保存当前 rgb 和 depth（原始深度数组）
            self._save_frames(rgb, depth)

            if self.save_once:
                self.get_logger().info("Saved frames once as requested; further saves disabled.")
            else:
                self.get_logger().info("Saved frames (will continue saving new frames with unique names).")

        # 获取第一个目标类为 self.id 的框
        box = next((xyxy.cpu().numpy() for cls, xyxy in zip(results[0].boxes.cls, results[0].boxes.xyxy) if int(cls) == self.id), None)
        if box is None:
            self.get_logger().info("Target class not detected.")
            return

        # --- 计算像素中心点 ---
        x_min, y_min, x_max, y_max = box
        u = int(x_min * 1/2 + x_max * 1/2)
        v = int(y_min * 1/2 + y_max * 1/2)
        self.get_logger().info(f"Pixel center (u,v) = ({u}, {v})")

        # 在图像上绘制一个较大的圆点
        cv2.circle(yolo_img, (u, v), 5, (0, 255, 0), -1)  # 半径为5的绿色圆点

        # 显示图像
        cv2.imshow("YOLO Detection", yolo_img)
        cv2.waitKey(1)

        # --- 获取深度 ---
        if v < 0 or v >= depth.shape[0] or u < 0 or u >= depth.shape[1]:
            self.get_logger().warn("Pixel out of depth image bounds.")
            return

        # 深度检查（你之前使用 depth * 0.001，把毫米转为米）
        # 这里我们保留原 depth 数组（以便保存时保留原值）。
        # 如果需要米单位，使用下面这行：
        # z = float(depth[v, u]) * 0.001
        try:
            z_raw = depth[v, u]
            # Convert to float meters for processing if numeric
            if np.issubdtype(type(z_raw), np.floating) or np.issubdtype(depth.dtype, np.floating):
                # assume depth already in meters
                z = float(depth[v, u])
            else:
                # assume integer (e.g., uint16 in mm)
                z = float(depth[v, u]) * 0.001
        except Exception as e:
            self.get_logger().error(f"Failed to read depth at pixel: {e}")
            return

        self.get_logger().info(f"Depth at (u,v) = {z:.3f} m")
        if np.isnan(z) or z <= 0:
            self.get_logger().info("Depth invalid.")
            return
        self.get_logger().info(f"Depth z = {z:.3f} m")

        # 反投影到相机坐标系
        K = np.array(info_msg.k).reshape(3, 3)
        x = (u - K[0, 2]) * z / K[0, 0]
        y = (v - K[1, 2]) * z / K[1, 1]
        self.get_logger().info(f"[camera]  x={x:.3f}  y={y:.3f}  z={z:.3f}")

        # 手眼变换：camera → end_link
        # 标定外参：平移
        t = np.array([-0.07195341675102315,
                      0.025817036108230516,
                      0.03369722080740524])

        # 标定外参：四元数 (x, y, z, w)
        q = np.array([-0.132084952642717,
                      0.12499996987395434,
                      -0.6703003877451323,
                      0.7194622735109929])

        # 构造 4×4 齐次变换矩阵（相机到末端）
        T_cam2end = tf_transformations.quaternion_matrix(q)  # 旋转部分
        T_cam2end[:3, 3] = t                                # 平移部分

        # 相机系点齐次化并变换到末端坐标系
        p_cam = np.array([x, y, z, 1.0])
        p_end = T_cam2end @ p_cam

        self.get_logger().info(f"[end_link]  x={p_end[0]:.3f}  "
                               f"y={p_end[1]:.3f}  z={p_end[2]:.3f}")

        # 转换到 base_link
        try:
            # 获取 end_link 到 base_link 的变换
            trans = self.tf_buffer.lookup_transform('base_link', 'link6', rclpy.time.Time())
            t_end2base = np.array([trans.transform.translation.x,
                                   trans.transform.translation.y,
                                   trans.transform.translation.z])
            q_end2base = np.array([trans.transform.rotation.x,
                                   trans.transform.rotation.y,
                                   trans.transform.rotation.z,
                                   trans.transform.rotation.w])

            # 构造 T_end2base
            T_end2base = tf_transformations.quaternion_matrix(q_end2base)
            T_end2base[:3, 3] = t_end2base

            # 转换到 base_link
            p_base = T_end2base @ p_end
            self.get_logger().info(f"[base_link]  x={p_base[0]:.3f}  "
                                   f"y={p_base[1]:.3f}  z={p_base[2]:.3f}")

        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().error(f"Failed to get TF transform from end_link to base_link: {e}")
            return
        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "base_link"
        pose_msg.pose.position.x = float(p_base[0])
        pose_msg.pose.position.y = float(p_base[1])
        pose_msg.pose.position.z = float(p_base[2])
        # 默认姿态：末端垂直向下，可换成实际抓取姿态
        pose_msg.pose.orientation.x = 0.5
        pose_msg.pose.orientation.y = 0.5
        pose_msg.pose.orientation.z = 0.5
        pose_msg.pose.orientation.w = 0.5
        self.target_pub.publish(pose_msg)

def main():
    rclpy.init()
    node = DebugRedBall()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
