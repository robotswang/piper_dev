#!/usr/bin/env python3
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
class DebugRedBall(Node):
    def __init__(self):
        super().__init__('debug_red_ball')

        # 初始化订阅者
        rgb_sub = message_filters.Subscriber(self, Image,
                                            '/ascamera_hp60c/camera_publisher/rgb0/image')
        depth_sub = message_filters.Subscriber(self, Image,
                                              '/ascamera_hp60c/camera_publisher/depth0/image_raw')
        info_sub = message_filters.Subscriber(self, CameraInfo,
                                             '/ascamera_hp60c/camera_publisher/rgb0/camera_info')
        self.target_pub = self.create_publisher(PoseStamped, '/red_ball_pose', 10)
        # 时间同步器
        ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub, info_sub], queue_size=10, slop=0.05)
        ts.registerCallback(self.cb)

        # 初始化 CvBridge
        self.bridge = CvBridge()
        self.cnt = 0

        # 运行参数（可长期运行更稳、代码更简洁）
        self.debug = True                  # 直接输出显示窗口
        self.log_every = 30               # 日志节流：每 N 帧打印一次
        self.grasp_ratio = 0.6            # 抓取半径比例（相对射线最大有效半径）
        self.bin_count = 180              # 角度直方图桶数
        self.min_sep_rad = np.deg2rad(40) # 三轴峰间最小分离角
        self.hole_ahead = 3               # 射线允许前探跳过的小空洞像素
        self.edge_low, self.edge_high = 50, 150

        # 预置核与结构元素
        self.kernel_open = np.ones((5, 5), np.uint8)
        self.kernel_close = np.ones((7, 7), np.uint8)
        self._ui_inited = False

        # 调整后的红色 HSV 阈值（更精确范围）
        self.hsv_lower1 = np.array([0, 100, 100], dtype=np.uint8)      # 红色区域1下限
        self.hsv_upper1 = np.array([10, 255, 255], dtype=np.uint8)     # 红色区域1上限
        self.hsv_lower2 = np.array([170, 100, 100], dtype=np.uint8)    # 红色区域2下限  
        self.hsv_upper2 = np.array([180, 255, 255], dtype=np.uint8)    # 红色区域2上限

        # 末端姿态：仅绕 x 轴滚转角（单位：度）
        self.ee_roll_deg = 0.0

        # 初始化 TF2 监听器
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.get_logger().info("Node started, waiting for synchronized RGB+Depth+Info...")

    def cb(self, rgb_msg, depth_msg, info_msg):
        self.cnt += 1
        if self.debug or (self.cnt % self.log_every == 0):
            self.get_logger().info(f"Synced frame #{self.cnt}")

        # 转换图像消息
        rgb = self.bridge.imgmsg_to_cv2(rgb_msg, 'bgr8')
        depth = self.bridge.imgmsg_to_cv2(depth_msg, 'passthrough')

        # 红色阈值（HSV 双阈值拼接）
        hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.hsv_lower1, self.hsv_upper1)
        mask2 = cv2.inRange(hsv, self.hsv_lower2, self.hsv_upper2)
        mask = cv2.bitwise_or(mask1, mask2)
        mask = cv2.medianBlur(mask, 5)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel_close)

        # 统计红色像素
        if self.debug and (self.cnt % self.log_every == 0):
            n = cv2.countNonZero(mask)
            self.get_logger().info(f"Red pixels: {n}")

        # 显示 rgb/mask（即使后续检测失败也要显示）
        if self.debug:
            self._show_images(rgb=rgb, mask=mask, dbg=None)

        # 基于最大轮廓近似圆，获取圆心和半径
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            self.get_logger().info("No contour found.")
            if self.debug:
                dbg0 = self._draw_debug(rgb.copy(), u=None, v=None, r_px=None, angles=None, gu=None, gv=None)
                self._show_images(rgb=rgb, mask=mask, dbg=dbg0)
            return
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if self.debug and (self.cnt % self.log_every == 0):
            self.get_logger().info(f"Largest contour area: {area}")
        if area < 500:
            self.get_logger().info("Area too small → skip.")
            if self.debug:
                dbg1 = self._draw_debug(rgb.copy(), u=None, v=None, r_px=None, angles=None, gu=None, gv=None)
                self._show_images(rgb=rgb, mask=mask, dbg=dbg1)
            return

        # 1. 创建一个只包含最大轮廓 c 的新掩码
        mask_c = np.zeros(mask.shape, dtype=np.uint8)
        cv2.drawContours(mask_c, [c], -1, 255, thickness=cv2.FILLED)

        # 2. 计算距离变换
        dist_transform = cv2.distanceTransform(mask_c, cv2.DIST_L2, 5)

        # 3. 找到最大距离值（半径）和其位置（圆心）
        _, radius, _, center_xy = cv2.minMaxLoc(dist_transform)

        # 4. 提取结果
        u, v = center_xy
        r_px = int(round(radius))

        if self.debug or (self.cnt % self.log_every == 0):
            self.get_logger().info(f"Circle center (u,v)=({u},{v}), r={r_px} px")

        # 2) 在 0.5R 的环上识别三个放射轴方向（取红掩膜最小的三个角），再量化为严格 120°
        angles = self._estimate_spokes_on_ring(mask, u, v, int(0.5 * r_px))
        if len(angles) < 3:
            self.get_logger().info("Less than 3 spokes from ring → skip.")
            if self.debug:
                dbg2 = self._draw_debug(rgb.copy(), u=u, v=v, r_px=r_px, angles=angles, gu=None, gv=None)
                self._show_images(rgb=rgb, mask=mask, dbg=dbg2)
            return

        # 3) 绘制三条中心线：从圆心出发，长度为半径
        # 4) 抓取点：设置为圆心水平右侧，半径取 0.9R
        angles = np.array(angles)
        
        # 设置抓取角度为 0 弧度，即圆心水平右侧
        grasp_theta = -np.pi / 2  

        grasp_r_px = int(round(0.9 * r_px))
        gu = int(round(u + grasp_r_px * np.cos(grasp_theta)))
        gv = int(round(v + grasp_r_px * np.sin(grasp_theta)))
        
        # (可选) 同时更新日志，使其与新逻辑匹配
        if self.debug or (self.cnt % self.log_every == 0):
            self.get_logger().info(f"Grasp pixel (u,v)=({gu},{gv}) at 0 degrees (Horizontal Right)")

        # 深度检查：优先使用抓取点深度，若无效则退回圆心
        def sample_depth(img_depth, px, py):
            h, w = img_depth.shape[:2]
            if px < 0 or py < 0 or px >= w or py >= h:
                return np.nan
            win = img_depth[max(py-2,0):min(py+3,h), max(px-2,0):min(px+3,w)]
            vals = win.astype(np.float32).flatten()
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size == 0:
                return np.nan
            return float(np.median(vals))

        depth_mm = sample_depth(depth, gu, gv)
        if not np.isfinite(depth_mm):
            self.get_logger().info("Grasp depth invalid, fallback to center depth.")
            depth_mm = sample_depth(depth, u, v)
        if not np.isfinite(depth_mm):
            self.get_logger().info("Depth invalid at both grasp and center.")
            if self.debug:
                dbg3 = self._draw_debug(rgb.copy(), u=u, v=v, r_px=r_px, angles=angles, gu=gu, gv=gv)
                self._show_images(rgb=rgb, mask=mask, dbg=dbg3)
            return
        z = depth_mm * 0.001
        if self.debug or (self.cnt % self.log_every == 0):
            self.get_logger().info(f"Depth grasp={z:.3f} m")

        # 反投影到相机坐标系
        K = np.array(info_msg.k).reshape(3, 3)
        x = (gu - K[0, 2]) * z / K[0, 0]
        y = (gv - K[1, 2]) * z / K[1, 1]
        if self.debug and (self.cnt % self.log_every == 0):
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

        if self.debug and (self.cnt % self.log_every == 0):
            self.get_logger().info(f"[end_link]  x={p_end[0]:.3f}  y={p_end[1]:.3f}  z={p_end[2]:.3f}")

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
            if self.debug and (self.cnt % self.log_every == 0):
                self.get_logger().info(f"[base_link]  x={p_base[0]:.3f}  y={p_base[1]:.3f}  z={p_base[2]:.3f}")

        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as e:
            self.get_logger().error(f"Failed to get TF transform from end_link to base_link: {e}")
            return
        # 绘制调试图形并直接输出（包含圆、三轴、圆心、抓取点）
        if self.debug:
            dbg = self._draw_debug(rgb.copy(), u=u, v=v, r_px=r_px, angles=angles, gu=gu, gv=gv)
            self._show_images(rgb=rgb, mask=mask, dbg=dbg)

        pose_msg = PoseStamped()
        pose_msg.header.stamp = self.get_clock().now().to_msg()
        pose_msg.header.frame_id = "base_link"
        pose_msg.pose.position.x = float(p_base[0])
        pose_msg.pose.position.y = float(p_base[1])
        pose_msg.pose.position.z = float(p_base[2])
        # 默认姿态：末端垂直向下，可换成实际抓取姿态
            # 2. 姿态：角度 → 弧度，再转四元数


        # rx = np.radians(self.ee_roll_deg)
        # quat = R.from_euler('xyz', [90.0, 90.0, 0.0],degrees=True).as_quat()
        pose_msg.pose.orientation.x = 0.5
        pose_msg.pose.orientation.y = 0.5
        pose_msg.pose.orientation.z = 0.5
        pose_msg.pose.orientation.w = 0.5
        self.target_pub.publish(pose_msg)

    def _estimate_spoke_angles(self, mask, cx, cy):
        # 从掩膜边缘采样点，统计相对圆心的角度直方图
        edges = cv2.Canny(mask, self.edge_low, self.edge_high)
        ys, xs = np.nonzero(edges)
        if xs.size < 50:
            return []
        dx = xs.astype(np.float32) - float(cx)
        dy = ys.astype(np.float32) - float(cy)
        thetas = np.arctan2(dy, dx)  # [-pi, pi]
        thetas = (thetas + 2*np.pi) % (2*np.pi)
        bins = self.bin_count
        hist, bin_edges = np.histogram(thetas, bins=bins, range=(0, 2*np.pi))
        # 平滑
        kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        kernel = kernel / kernel.sum()
        hist_s = np.convolve(np.r_[hist[-2:], hist, hist[:2]], kernel, mode='same')[2:-2]
        # 寻找峰值（非极大抑制）
        peaks = []
        thresh = 0.2 * (hist_s.max() + 1e-6)
        for i in range(bins):
            prev_i = (i - 1) % bins
            next_i = (i + 1) % bins
            if hist_s[i] > hist_s[prev_i] and hist_s[i] > hist_s[next_i] and hist_s[i] >= thresh:
                theta = 0.5 * (bin_edges[i] + bin_edges[i+1])
                peaks.append((hist_s[i], theta, i))
        if not peaks:
            return []
        # 以最强峰为基准，强制 120° 间隔，分别在±窗口内寻找局部峰，若缺失则用理论角
        peaks.sort(key=lambda x: -x[0])
        base_theta = peaks[0][1]
        desired = np.array([(base_theta + k * 2*np.pi/3) % (2*np.pi) for k in range(3)])
        win = int(max(2, round(0.12 * bins)))  # ≈±22° 窗口（bins=180 时）
        sel = []
        for th in desired:
            idx_target = int(round((th / (2*np.pi)) * bins)) % bins
            cand = []
            for d in range(-win, win+1):
                ii = (idx_target + d) % bins
                # 直方图中心角
                theta_i = (ii + 0.5) * (2*np.pi / bins)
                cand.append((hist_s[ii], theta_i, ii))
            cand.sort(key=lambda x: -x[0])
            best = cand[0]
            # 若峰值太弱，退回理论角
            if best[0] < 0.1 * (hist_s.max() + 1e-6):
                sel.append(th)
            else:
                sel.append(best[1])
        sel = np.array(sel)
        # 针对每个目标角进行局部细化：在环带上扫描角度，取非红色（或边界）投票的峰的中心作为中心线
        refined = []
        for th in sel.tolist():
            refined.append(self._refine_spoke_center(mask, cx, cy, th, int(0.9 * min(mask.shape[:2]))))
        refined = np.array(refined)
        refined = np.mod(refined, 2*np.pi)
        refined.sort()
        return refined.tolist()

    def _mid_of_largest_gap(self, angles):
        if len(angles) < 2:
            return 0.0
        ang = np.array(sorted(angles))
        diffs = np.diff(np.r_[ang, ang[0] + 2*np.pi])
        idx = int(np.argmax(diffs))
        start = ang[idx]
        gap = diffs[idx]
        return (start + gap / 2.0) % (2*np.pi)

    def _ray_max_radius_in_mask(self, mask, cx, cy, theta, r_max):
        # 沿给定角度从圆心向外，找到连续在掩膜内的最大半径
        h, w = mask.shape[:2]
        max_r = 0
        step = 1.0
        r = 0.0
        while r <= r_max:
            x = int(round(cx + r * np.cos(theta)))
            y = int(round(cy + r * np.sin(theta)))
            if x < 0 or y < 0 or x >= w or y >= h:
                break
            if mask[y, x] > 0:
                max_r = int(r)
                r += step
            else:
                # 允许小范围空洞：向前再探 3 像素，若仍不在掩膜内则停止
                hole_ok = False
                for k in range(1, self.hole_ahead + 1):
                    rk = r + k
                    xk = int(round(cx + rk * np.cos(theta)))
                    yk = int(round(cy + rk * np.sin(theta)))
                    if 0 <= xk < w and 0 <= yk < h and mask[yk, xk] > 0:
                        hole_ok = True
                        r = rk
                        max_r = int(r)
                        break
                if not hole_ok:
                    break
        return max_r

    def _estimate_spokes_on_ring(self, mask, cx, cy, r_ring):
        # 在固定半径 r_ring 的圆周上采样角度...
        h, w = mask.shape[:2]
        if r_ring <= 2:
            return []
        bins = 720  # 0.5° 分辨率
        angs = np.linspace(0, 2*np.pi, bins, endpoint=False)
        # 为稳健，取一个小带宽（±2 像素）三条半径求平均
        offsets = [-2, 0, 2]
        vals = np.zeros(bins, dtype=np.float32)
        for off in offsets:
            rr = max(1, r_ring + off)
            xs = (cx + rr * np.cos(angs)).round().astype(np.int32)
            ys = (cy + rr * np.sin(angs)).round().astype(np.int32)
            valid = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
            v = np.zeros(bins, dtype=np.float32)
            v[valid] = (mask[ys[valid], xs[valid]] > 0).astype(np.float32)
            vals += v
        vals /= float(len(offsets))  # 0..1 红色比例
        # 平滑
        k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        k = k / k.sum()
        pad = 2
        sm = np.convolve(np.r_[vals[-pad:], vals, vals[:pad]], k, mode='same')[pad:-pad]

        # --- 算法改进：折叠直方图到 120° 空间 ---
        
        step = bins // 3  # 240
        if step == 0:
            return []

        # 1. 将 0-360° (720 bins) 折叠为 0-120° (240 bins)
        # folded_hist[i] = sm[i] + sm[i+240] + sm[i+480]
        h1 = sm[0 : step]
        h2 = sm[step : 2 * step]
        h3 = sm[2 * step : 3 * step]
        folded_hist = h1 + h2 + h3  # 叠加后的直方图，shape (240,)
        
        # 2. 在折叠后的直方图上找到最强峰
        peak_idx = int(np.argmax(folded_hist))
        peak_val = folded_hist[peak_idx]

        base_theta = 0.0 # 0-120° 范围内的基准角
        
        if peak_val <= 0:
            # 如果峰值为0，无法FWHM，直接使用最大索引
            self.get_logger().warn("Folded histogram peak is zero, using unrefined peak.")
            base_theta = (peak_idx * (2*np.pi)) / bins # (bins=720 保持单位一致)
        else:
            # 3. 应用半高宽 (FWHM) 分析来精炼基准角
            half = 0.5 * peak_val
            # 120° 空间对应的角度数组 (0 to 2*pi/3)
            angs_folded = np.linspace(0, 2*np.pi/3, step, endpoint=False)
            onethird_pi = np.pi / 3.0
            twothird_pi = 2 * np.pi / 3.0

            # 向左找半高交点
            li = peak_idx
            prev = folded_hist[li]
            left_ang = angs_folded[peak_idx] # 默认
            while True:
                li = (li - 1 + step) % step  # 在 240-bin 空间内环绕
                cur = folded_hist[li]
                if (prev >= half and cur < half) or (prev <= half and cur > half):
                    # 线性插值
                    a1 = angs_folded[(li + 1) % step]
                    a0 = angs_folded[li]
                    denom = (cur - prev)
                    diff = ((a1 - a0 + onethird_pi) % twothird_pi) - onethird_pi
                    t = 0.0 if denom == 0 else (half - cur) / (prev - cur)
                    left_ang = (a0 + t * diff) % twothird_pi
                    break
                prev = cur
                if li == peak_idx: # 搜索满一圈
                    break

            # 向右找半高交点
            ri = peak_idx
            prev = folded_hist[ri]
            right_ang = angs_folded[peak_idx] # 默认
            while True:
                ri = (ri + 1) % step # 在 240-bin 空间内环绕
                cur = folded_hist[ri]
                if (prev >= half and cur < half) or (prev <= half and cur > half):
                    a0 = angs_folded[(ri - 1 + step) % step]
                    a1 = angs_folded[ri]
                    denom = (cur - prev)
                    diff = ((a1 - a0 + onethird_pi) % twothird_pi) - onethird_pi
                    t = 0.0 if denom == 0 else (half - prev) / (cur - prev)
                    right_ang = (a0 + t * diff) % twothird_pi
                    break
                prev = cur
                if ri == peak_idx: # 搜索满一圈
                    break

            # 4. 角平分线（在 0-120° 空间内）
            a = (left_ang + twothird_pi) % twothird_pi
            b = (right_ang + twothird_pi) % twothird_pi
            diff = ((b - a + onethird_pi) % twothird_pi) - onethird_pi # diff in [-pi/3, pi/3]
            base_theta = (a + 0.5 * diff) % twothird_pi

        # 5. 生成严格的 120° 三元组
        twopi_3 = 2 * np.pi / 3.0
        final_angles = [
            (base_theta) % (2*np.pi),
            (base_theta + twopi_3) % (2*np.pi),
            (base_theta + 2 * twopi_3) % (2*np.pi)
        ]
        final_angles.sort()
        return final_angles

    def _refine_spoke_center(self, mask, cx, cy, theta_guess, r_limit_px):
        # 在半径环带（0.5r ~ 0.85r）上，围绕 theta_guess ± 25° 扫描，
        # 计算“红色比例”曲线，取其最低点两侧跨越 0.5 的阈值交点为边界，中心为两边界角平分线
        h, w = mask.shape[:2]
        r = min(r_limit_px, int(0.9 * min(h, w) / 2))
        if r <= 0:
            return np.mod(theta_guess, 2*np.pi)
        r1 = int(0.5 * r)
        r2 = int(0.85 * r)
        if r2 <= r1:
            return np.mod(theta_guess, 2*np.pi)
        ang_win = np.deg2rad(25.0)
        num_ang = 361  # ≈0.14° 分辨率
        angs = np.linspace(theta_guess - ang_win, theta_guess + ang_win, num_ang)
        # 计算每个角度的红色比例（跨多个半径平均）
        radii = np.linspace(r1, r2, 7).astype(np.int32)
        red_ratio = np.zeros_like(angs, dtype=np.float32)
        counts = np.zeros_like(angs, dtype=np.float32)
        for ri in radii:
            xs = (cx + ri * np.cos(angs)).round().astype(np.int32)
            ys = (cy + ri * np.sin(angs)).round().astype(np.int32)
            valid = (xs >= 0) & (ys >= 0) & (xs < w) & (ys < h)
            vals = np.zeros_like(angs, dtype=np.uint8)
            vals[valid] = mask[ys[valid], xs[valid]]
            red = (vals > 0).astype(np.float32)
            red_ratio += red
            counts += valid.astype(np.float32)
        counts[counts == 0] = 1.0
        red_ratio = red_ratio / counts  # 0..1
        # 平滑红色比例曲线
        k = np.array([1, 2, 3, 2, 1], dtype=np.float32)
        k = k / k.sum()
        pad = 2
        rr = np.convolve(np.r_[red_ratio[:pad], red_ratio, red_ratio[-pad:]], k, mode='same')[pad:-pad]
        # 找到非红中心（红色比例最小处）
        mid_idx = int(np.argmin(rr))
        # 从该点向两侧寻找红色比例上升穿越 0.5 的位置（边界）
        def find_cross(start, step):
            i = start
            prev = rr[i]
            i += step
            while 0 <= i < len(rr):
                if (prev < 0.5 and rr[i] >= 0.5) or (prev > 0.5 and rr[i] <= 0.5):
                    # 线性插值求交点角度
                    t = 0.0 if rr[i] == prev else (0.5 - prev) / (rr[i] - prev)
                    ang = angs[i-step] + t * (angs[i] - angs[i-step])
                    return ang
                prev = rr[i]
                i += step
            return None
        left_ang = find_cross(mid_idx, -1)
        right_ang = find_cross(mid_idx, +1)
        if left_ang is None or right_ang is None:
            # 回退到梯度半高宽方法
            g = np.gradient(1.0 - rr)
            peak_idx = int(np.argmax(g**2))
            thr = 0.5 * (1.0 - rr[peak_idx])
            l = peak_idx
            while l > 0 and (1.0 - rr[l]) >= thr:
                l -= 1
            rgt = peak_idx
            nmax = len(rr) - 1
            while rgt < nmax and (1.0 - rr[rgt]) >= thr:
                rgt += 1
            mid = 0.5 * (angs[max(l,0)] + angs[min(rgt, nmax)])
            return np.mod(mid, 2*np.pi)
        # 取两边界的角平分线
        # 注意环绕情况，使用极角平均
        a = np.mod(left_ang, 2*np.pi)
        b = np.mod(right_ang, 2*np.pi)
        # 将差值映射到 [-pi, pi]
        diff = ((b - a + np.pi) % (2*np.pi)) - np.pi
        mid = a + 0.5 * diff
        return np.mod(mid, 2*np.pi)

    def _snap_to_triplet120(self, angles):
        # 将任意 3 个角对齐到严格等间隔的 120° 三元组，
        # 选择基准角使得与原角集合的角距总和最小
        if len(angles) < 3:
            return angles
        ang = np.mod(np.array(sorted(angles), dtype=np.float64), 2*np.pi)
        twopi = 2 * np.pi
        step = 2 * np.pi / 3.0
        # 候选基准角：来自原集合的三种等价偏移
        candidates = []
        for a in ang:
            candidates += [np.mod(a, twopi), np.mod(a - step, twopi), np.mod(a - 2*step, twopi)]
        def cost(delta):
            target = np.array([np.mod(delta + k*step, twopi) for k in range(3)])
            # 计算两集合的最小匹配代价（排序后逐一匹配）
            t_sorted = np.sort(target)
            a_sorted = np.sort(ang)
            d = 0.0
            for i in range(3):
                diff = np.abs(((a_sorted[i] - t_sorted[i] + np.pi) % twopi) - np.pi)
                d += diff
            return d
        best_delta = min(candidates, key=cost)
        snapped = np.array([np.mod(best_delta + k*step, twopi) for k in range(3)])
        snapped.sort()
        return snapped.tolist()

    def _draw_debug(self, img, u=None, v=None, r_px=None, angles=None, gu=None, gv=None):
        # 可用则画圆心与圆
        if u is not None and v is not None:
            cv2.circle(img, (int(u), int(v)), 4, (0, 255, 255), -1)
        if r_px is not None and u is not None and v is not None:
            cv2.circle(img, (int(u), int(v)), int(r_px), (0, 255, 255), 2)
        # 可用则画放射轴
        if angles is not None and u is not None and v is not None and r_px is not None:
            for th in angles:
                xu = int(round(u + r_px * np.cos(th)))
                yv = int(round(v + r_px * np.sin(th)))
                cv2.line(img, (int(u), int(v)), (xu, yv), (255, 0, 0), 2)
        # 可用则画抓取点
        if gu is not None and gv is not None:
            cv2.circle(img, (int(gu), int(gv)), 6, (0, 255, 0), -1)
        return img

    def _show_images(self, rgb, mask, dbg=None):
        # 统一窗口创建与单次刷新，确保每帧显示
        if not self.debug:
            return
        if not self._ui_inited:
            try:
                cv2.namedWindow("rgb", cv2.WINDOW_NORMAL)
                cv2.namedWindow("mask", cv2.WINDOW_NORMAL)
                cv2.namedWindow("debug", cv2.WINDOW_NORMAL)
                self._ui_inited = True
            except Exception as e:
                self.get_logger().warn(f"OpenCV UI init failed: {e}")
                self.debug = False
                return
        cv2.imshow("rgb", rgb)
        cv2.imshow("mask", mask)
        cv2.imshow("debug", dbg if dbg is not None else rgb)
        cv2.waitKey(1)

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