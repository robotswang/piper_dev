# Piper ROS 2 操作

## 启动
```bash
bash ~/piper_ws/src/piper_ros/can_activate.sh can0 1000000
ros2 launch piper start_single_piper.launch.py
```

## 读取
```bash
ros2 topic echo /joint_states_single   # 关节角度
ros2 topic echo /end_pose              # 末端位姿
```

## 控制
```bash
# 关节角度
ros2 topic pub --once /joint_states sensor_msgs/msg/JointState "{header: {stamp: {sec: 0, nanosec: 0}, frame_id: 'piper_single'}, name: ['joint1','joint2','joint3','joint4','joint5','joint6','joint7'], position: [0.5,0,0,0,0,0,0]}"

# 末端位姿
ros2 topic pub --once /pos_cmd piper_msgs/msg/PosCmd "{x: 0.049259, y: 0.026904, z: 0.413266, roll: 0.0, pitch: 1.4835, yaw: 0.4994, gripper: 0.0, mode1: 0, mode2: 0}"
```

ros2 launch motion_planning_python_api motion_planning_python_api_tutorial.launch.py