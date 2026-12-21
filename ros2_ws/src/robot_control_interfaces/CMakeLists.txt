cmake_minimum_required(VERSION 3.8)
project(robot_control_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(trajectory_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/PlanMotion.srv"
  "srv/SetCommandedState.srv"
  "srv/GetCommandedState.srv"
  "srv/InvalidateCommandedState.srv"
  "srv/RobotHome.srv"
  "srv/RobotPlatformCall.srv"
  "action/ExecuteTrajectory.action"
  "action/MoveToPose.action"
  "action/PrepareGrasp.action"
  "action/PreflightPreparedGrasp.action"
  "action/InspectTool0Calibration.action"
  "action/ExecutePreparedGrasp.action"
  DEPENDENCIES geometry_msgs trajectory_msgs
)

ament_export_dependencies(rosidl_default_runtime)
ament_package()
