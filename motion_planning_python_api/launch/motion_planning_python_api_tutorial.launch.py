"""
A launch file for running the motion planning python api tutorial
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from moveit_configs_utils import MoveItConfigsBuilder


def generate_launch_description():
    moveit_config = (
        MoveItConfigsBuilder(
            robot_name="piper", package_name="piper_with_gripper_moveit" #revise package name, robot name,
        )
        .robot_description(file_path="config/piper.urdf.xacro")   #probot_anno.urdf.xacro, jetarm_6dof.urdf.xacro #!!!
        .trajectory_execution(file_path="config/moveit_controllers.yaml")
        .moveit_cpp(
            file_path=get_package_share_directory("motion_planning_python_api")
            + "/config/motion_planning_python_api_tutorial.yaml"
        )
        .to_moveit_configs()
    )
    moveit_config = MoveItConfigsBuilder("piper", package_name="piper_with_gripper_moveit").to_moveit_configs()


    example_file = DeclareLaunchArgument(
        "example_file",
        #default_value="pull.py",
        default_value="push.py",
        #default_value="valve_arm.py",
        #default_value="circle_demo.py",
        description="Python API tutorial file name",
    )

    moveit_py_node = Node(
        name="moveit_py_grasp",
        package="motion_planning_python_api",
        executable=LaunchConfiguration("example_file"),
        output="both",
        # Ensure simulated-time is used when running with Gazebo
        parameters=[moveit_config.to_dict(), {"use_sim_time": True}],
        # Preload small lib to initialize Xlib threading inside this process only
        additional_env={
            "LD_PRELOAD": "/home/wjh/piper_ws/src/motion_planning_python_api/scripts/libxinitthreads.so"
        },
    )

    return LaunchDescription(
        [
            example_file,
            moveit_py_node,
        ]
    )
