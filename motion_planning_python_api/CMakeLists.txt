cmake_minimum_required(VERSION 3.22)
project(motion_planning_python_api)

find_package(ament_cmake REQUIRED)

ament_package()


install(PROGRAMS
  scripts/push.py
  scripts/pull.py
  scripts/valve_arm.py
  scripts/valve_arm_cw.py
  scripts/valve_arm_pipe.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch
	DESTINATION share/${PROJECT_NAME}
	)
