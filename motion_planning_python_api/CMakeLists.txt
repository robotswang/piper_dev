cmake_minimum_required(VERSION 3.16)
project(motion_planning_python_api)

find_package(ament_cmake REQUIRED)

ament_package()


install(PROGRAMS
  scripts/valve_arm.py
  scripts/valve_arm_cw.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY launch
	DESTINATION share/${PROJECT_NAME}
	)
