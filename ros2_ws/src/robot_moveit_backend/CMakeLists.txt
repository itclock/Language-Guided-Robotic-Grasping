cmake_minimum_required(VERSION 3.8)
project(robot_moveit_backend)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)
find_package(moveit_core REQUIRED)
find_package(moveit_msgs REQUIRED)
find_package(moveit_ros_planning_interface REQUIRED)
find_package(robot_control_interfaces REQUIRED)

add_executable(moveit_plan_server src/moveit_plan_server.cpp)
ament_target_dependencies(moveit_plan_server
  rclcpp geometry_msgs trajectory_msgs moveit_core moveit_msgs moveit_ros_planning_interface robot_control_interfaces
)
target_compile_features(moveit_plan_server PUBLIC cxx_std_17)

install(TARGETS moveit_plan_server DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY config launch DESTINATION share/${PROJECT_NAME})
ament_package()
