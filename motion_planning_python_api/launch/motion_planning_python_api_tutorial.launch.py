"""Launch the valve-tightening grasp node against the live piper driver.

The node talks to the running ``start_single_piper.launch.py`` driver via the
topics documented in ``OPERATION.md``:

* publishes ``/pos_cmd`` (``piper_msgs/PosCmd``) to command the end-effector pose
  and gripper opening, and ``/joint_states`` (``sensor_msgs/JointState``) for
  joint-space targets;
* subscribes to ``/end_pose`` (``geometry_msgs/Pose``) and
  ``/joint_states_single`` (``sensor_msgs/JointState``) for feedback.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    example_file = DeclareLaunchArgument(
        "example_file",
        default_value="valve_arm.py",
        description="Script under scripts/ to launch (valve_arm.py or valve_arm_cw.py).",
    )

    grasp_node = Node(
        name="valve_grasp_node",
        package="motion_planning_python_api",
        executable=LaunchConfiguration("example_file"),
        output="both",
    )

    return LaunchDescription([example_file, grasp_node])
