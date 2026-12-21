/*
 * RobotPlatform 的 MoveIt 2 “只规划”后端。
 *
 * 本节点接收 /robot_plan_motion：起点必须由上游明确传入，不读取一个可能
 * 过期或不存在的 /joint_states 作为起点。它只返回 JointTrajectory，绝不
 * 调用 MoveIt 的 move()/execute()；真正向 Unity 发送命令的唯一入口是
 * robot_openloop_executor。
 *
 * 支持两种模式：OMPL 用于预抓取等避障运动；Cartesian 用于短距离下降和
 * 抬升。位姿目标先以明确起点为种子求 IK，再选择离起点最近的 ±2π 等价解，
 * 防止机械臂为了同一个末端姿态绕远路。
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include <rclcpp/rclcpp.hpp>

#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>

#include <robot_control_interfaces/srv/plan_motion.hpp>


namespace
{
// 连续旋转关节的多个角度可能描述同一物理姿态。这里在关节限位允许的
// 范围内选取最靠近 start_position 的 target + k*2π。
double closest_equivalent_revolute_position(
    const moveit::core::RobotModelConstPtr & robot_model,
    const std::string & variable_name,
    const double target_position,
    const double start_position)
{
  const auto * joint_model =
      robot_model->getJointOfVariable(variable_name);

  if (
      !joint_model ||
      joint_model->getType() != moveit::core::JointModel::REVOLUTE ||
      joint_model->getVariableCount() != 1)
  {
    return target_position;
  }

  const double two_pi = 2.0 * std::acos(-1.0);
  long nearest_turn =
      std::lround((start_position - target_position) / two_pi);

  const auto & bounds =
      robot_model->getVariableBounds(variable_name);

  if (bounds.position_bounded_) {
    const long minimum_turn = static_cast<long>(std::ceil(
        (bounds.min_position_ - target_position) / two_pi - 1.0e-12));
    const long maximum_turn = static_cast<long>(std::floor(
        (bounds.max_position_ - target_position) / two_pi + 1.0e-12));

    if (minimum_turn > maximum_turn) {
      return target_position;
    }

    nearest_turn = std::max(
        minimum_turn,
        std::min(maximum_turn, nearest_turn));
  }

  return target_position +
      static_cast<double>(nearest_turn) * two_pi;
}

const char * moveit_error_name(const int code)
{
  switch (code) {
    case 1: return "SUCCESS";
    case 99999: return "FAILURE";
    case -1: return "PLANNING_FAILED";
    case -2: return "INVALID_MOTION_PLAN";
    case -3: return "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE";
    case -4: return "CONTROL_FAILED";
    case -5: return "UNABLE_TO_ACQUIRE_SENSOR_DATA";
    case -6: return "TIMED_OUT";
    case -7: return "PREEMPTED";
    case -10: return "START_STATE_IN_COLLISION";
    case -11: return "START_STATE_VIOLATES_PATH_CONSTRAINTS";
    case -12: return "GOAL_IN_COLLISION";
    case -13: return "GOAL_VIOLATES_PATH_CONSTRAINTS";
    case -14: return "GOAL_CONSTRAINTS_VIOLATED";
    case -15: return "INVALID_GROUP_NAME";
    case -16: return "INVALID_GOAL_CONSTRAINTS";
    case -17: return "INVALID_ROBOT_STATE";
    case -18: return "INVALID_LINK_NAME";
    case -19: return "INVALID_OBJECT_NAME";
    case -21: return "FRAME_TRANSFORM_FAILURE";
    case -22: return "COLLISION_CHECKING_UNAVAILABLE";
    case -23: return "ROBOT_STATE_STALE";
    case -24: return "SENSOR_INFO_STALE";
    case -31: return "NO_IK_SOLUTION";
    default: return "UNKNOWN";
  }
}
}  // namespace


class MoveItPlanServer : public rclcpp::Node
{
public:
  using PlanMotion =
      robot_control_interfaces::srv::PlanMotion;

  using MoveGroupInterface =
      moveit::planning_interface::MoveGroupInterface;

  explicit MoveItPlanServer(
      const rclcpp::NodeOptions & options)
  : Node("robot_moveit_backend", options)
  {
    /*
     * planner.yaml / launch 参数可能已经由于
     * automatically_declare_parameters_from_overrides(true)
     * 被自动声明。
     *
     * 因此这里不能无条件再次 declare_parameter()。
     */

    service_name_ =
        get_or_declare_parameter<std::string>(
            "service_name",
            "/robot_plan_motion");

    planning_group_ =
        get_or_declare_parameter<std::string>(
            "planning_group",
            "ur_manipulator");

    end_effector_link_ =
        get_or_declare_parameter<std::string>(
            "end_effector_link",
            "");

    planning_pipeline_ =
        get_or_declare_parameter<std::string>(
            "planning_pipeline",
            "ompl");

    planner_id_ =
        get_or_declare_parameter<std::string>(
            "planner_id",
            "");

    default_planning_time_ =
        get_or_declare_parameter<double>(
            "default_planning_time",
            5.0);

    default_velocity_scaling_ =
        get_or_declare_parameter<double>(
            "default_velocity_scaling",
            0.15);

    default_acceleration_scaling_ =
        get_or_declare_parameter<double>(
            "default_acceleration_scaling",
            0.15);

    max_pose_ik_joint_delta_ =
        get_or_declare_parameter<double>(
            "max_pose_ik_joint_delta",
            1.0);

    if (
        !std::isfinite(max_pose_ik_joint_delta_) ||
        max_pose_ik_joint_delta_ <= 0.0)
    {
      RCLCPP_WARN(
          get_logger(),
          "Invalid max_pose_ik_joint_delta; using 1.0 rad");

      max_pose_ik_joint_delta_ = 1.0;
    }

    RCLCPP_INFO(
        get_logger(),
        "MoveItPlanServer parameters loaded");

    RCLCPP_INFO(
        get_logger(),
        "  service_name = %s",
        service_name_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "  planning_group = %s",
        planning_group_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "  end_effector_link = %s",
        end_effector_link_.empty()
            ? "<MoveIt default>"
            : end_effector_link_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "  planning_pipeline = %s",
        planning_pipeline_.empty()
            ? "<MoveIt default>"
            : planning_pipeline_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "  planner_id = %s",
        planner_id_.empty()
            ? "<MoveIt default>"
            : planner_id_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "  max_pose_ik_joint_delta = %.6f rad",
        max_pose_ik_joint_delta_);
  }


  void initialize()
  {
    // shared_from_this() 只有对象已由 shared_ptr 托管后才安全，所以不能在
    // 构造函数里建立 MoveGroupInterface，而由 main() 在 spin 线程启动后调用。
    RCLCPP_INFO(
        get_logger(),
        "Initializing MoveGroupInterface...");

    move_group_ =
        std::make_unique<MoveGroupInterface>(
            shared_from_this(),
            planning_group_);

    if (!move_group_) {
      throw std::runtime_error(
          "failed to create MoveGroupInterface");
    }

    /*
     * V0.1 backend 只规划，不执行。
     */
    move_group_->allowReplanning(false);

    if (!planning_pipeline_.empty()) {
      move_group_->setPlanningPipelineId(
          planning_pipeline_);
    }

    if (!planner_id_.empty()) {
      move_group_->setPlannerId(
          planner_id_);
    }

    if (!end_effector_link_.empty()) {
      const bool success =
          move_group_->setEndEffectorLink(
              end_effector_link_);

      if (!success) {
        RCLCPP_WARN(
            get_logger(),
            "Unable to set end_effector_link='%s'; "
            "using MoveIt default",
            end_effector_link_.c_str());
      }
    }

    /*
     * PlanMotion 的 callback 独立 callback group。
     *
     * 因为 move_group_->plan() 是阻塞调用，
     * MoveGroupInterface 本身的 action/service 回调
     * 还需要 MultiThreadedExecutor 处理。
     */
    service_callback_group_ =
        create_callback_group(
            rclcpp::CallbackGroupType::Reentrant);

    plan_service_ =
        create_service<PlanMotion>(
            service_name_,
            std::bind(
                &MoveItPlanServer::handle_plan_motion,
                this,
                std::placeholders::_1,
                std::placeholders::_2),
            rclcpp::ServicesQoS(),
            service_callback_group_);

    RCLCPP_INFO(
        get_logger(),
        "======================================");

    RCLCPP_INFO(
        get_logger(),
        "MoveIt plan-only backend READY");

    RCLCPP_INFO(
        get_logger(),
        "Service: %s",
        service_name_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "Planning group: %s",
        planning_group_.c_str());

    RCLCPP_INFO(
        get_logger(),
        "Planning frame: %s",
        move_group_->getPlanningFrame().c_str());

    const std::string eef =
        move_group_->getEndEffectorLink();

    RCLCPP_INFO(
        get_logger(),
        "End effector: %s",
        eef.empty()
            ? "<none>"
            : eef.c_str());

    RCLCPP_INFO(
        get_logger(),
        "======================================");
  }


private:
  template<typename T>
  T get_or_declare_parameter(
      const std::string & name,
      const T & default_value)
  {
    /*
     * 修复：
     *
     * ParameterAlreadyDeclaredException:
     * parameter 'service_name' has already been declared
     */

    if (has_parameter(name)) {
      T value = default_value;

      if (!get_parameter(name, value)) {
        throw std::runtime_error(
            "failed to read parameter: " + name);
      }

      return value;
    }

    return declare_parameter<T>(
        name,
        default_value);
  }


  static bool valid_scaling(
      const double value)
  {
    return
        std::isfinite(value) &&
        value > 0.0 &&
        value <= 1.0;
  }


  static bool finite_pose(
      const geometry_msgs::msg::PoseStamped & pose)
  {
    const auto & p =
        pose.pose.position;

    const auto & q =
        pose.pose.orientation;

    return
        std::isfinite(p.x) &&
        std::isfinite(p.y) &&
        std::isfinite(p.z) &&
        std::isfinite(q.x) &&
        std::isfinite(q.y) &&
        std::isfinite(q.z) &&
        std::isfinite(q.w);
  }


  static bool normalize_quaternion(
      geometry_msgs::msg::PoseStamped & pose)
  {
    auto & q =
        pose.pose.orientation;

    const double norm =
        std::sqrt(
            q.x * q.x +
            q.y * q.y +
            q.z * q.z +
            q.w * q.w);

    if (
        !std::isfinite(norm) ||
        norm < 1e-12)
    {
      return false;
    }

    q.x /= norm;
    q.y /= norm;
    q.z /= norm;
    q.w /= norm;

    return true;
  }


  void fail(
      const std::shared_ptr<PlanMotion::Response> & response,
      const int error_code,
      const std::string & message,
      const double planning_time = 0.0)
  {
    response->success = false;
    response->moveit_error_code = error_code;
    response->planning_time = planning_time;
    response->message = message + " [moveit_error_code=" +
        std::to_string(error_code) + ", moveit_error_name=" +
        moveit_error_name(error_code) + "]";

    response->trajectory =
        trajectory_msgs::msg::JointTrajectory();

    RCLCPP_ERROR(
        get_logger(),
        "%s",
        response->message.c_str());
  }


  void plan_cartesian(
      const std::shared_ptr<PlanMotion::Request> & request,
      const moveit::core::RobotState & start_state,
      const moveit::core::RobotModelConstPtr & robot_model,
      const double velocity_scaling,
      const double acceleration_scaling,
      std::shared_ptr<PlanMotion::Response> response)
  {
    /*
     * computeCartesianPath() 只生成几何路径，返回 fraction 表示成功覆盖的
     * 路径比例；不足阈值时宁可失败也不执行残缺下降。通过后再用 TOTG 补上
     * time_from_start、速度和加速度，使统一轨迹执行器可以按时间采样。
     */
    geometry_msgs::msg::PoseStamped target_pose = request->target_pose;
    if (!normalize_quaternion(target_pose)) {
      fail(response, -1, "invalid Cartesian target quaternion");
      return;
    }

    double eef_step = request->cartesian_eef_step;
    if (!std::isfinite(eef_step) || eef_step <= 0.0) {
      eef_step = 0.005;
    }
    eef_step = std::clamp(eef_step, 0.001, 0.05);

    double min_fraction = request->cartesian_min_fraction;
    if (!std::isfinite(min_fraction) || min_fraction <= 0.0) {
      min_fraction = 0.98;
    }
    min_fraction = std::clamp(min_fraction, 0.01, 1.0);

    if (std::abs(request->cartesian_jump_threshold) > 1e-12) {
      RCLCPP_WARN(
          get_logger(),
          "MoveIt Jazzy removed Cartesian jump_threshold; the request value is ignored");
    }

    move_group_->setPoseReferenceFrame(target_pose.header.frame_id);
    std::vector<geometry_msgs::msg::Pose> waypoints{target_pose.pose};
    moveit_msgs::msg::RobotTrajectory trajectory_message;
    moveit_msgs::msg::MoveItErrorCodes cartesian_error;
    const auto begin = std::chrono::steady_clock::now();

    double fraction = -1.0;
    try {
      fraction = move_group_->computeCartesianPath(
          waypoints,
          eef_step,
          trajectory_message,
          request->cartesian_avoid_collisions,
          &cartesian_error);
    }
    catch (const std::exception & ex) {
      const double elapsed = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - begin).count();
      fail(response, -1, std::string("Cartesian planning exception: ") + ex.what(), elapsed);
      return;
    }

    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - begin).count();
    response->cartesian_fraction = fraction;
    response->planning_time = elapsed;
    response->moveit_error_code = cartesian_error.val;

    if (!std::isfinite(fraction) || fraction < min_fraction) {
      fail(
          response,
          cartesian_error.val,
          "Cartesian path fraction " + std::to_string(fraction) +
              " is below required " + std::to_string(min_fraction),
          elapsed);
      response->cartesian_fraction = fraction;
      return;
    }

    robot_trajectory::RobotTrajectory robot_trajectory(robot_model, planning_group_);
    robot_trajectory.setRobotTrajectoryMsg(start_state, trajectory_message);
    if (robot_trajectory.empty()) {
      fail(response, -1, "Cartesian planner returned an empty trajectory", elapsed);
      response->cartesian_fraction = fraction;
      return;
    }

    trajectory_processing::TimeOptimalTrajectoryGeneration time_parameterization;
    if (!time_parameterization.computeTimeStamps(
            robot_trajectory, velocity_scaling, acceleration_scaling))
    {
      fail(response, -1, "Cartesian trajectory time parameterization failed", elapsed);
      response->cartesian_fraction = fraction;
      return;
    }

    robot_trajectory.getRobotTrajectoryMsg(trajectory_message);
    response->trajectory = trajectory_message.joint_trajectory;
    if (response->trajectory.joint_names.empty() || response->trajectory.points.empty()) {
      fail(response, -1, "Cartesian trajectory contains no joint points", elapsed);
      response->cartesian_fraction = fraction;
      return;
    }

    response->success = true;
    response->moveit_error_code = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    response->message = "Cartesian planning succeeded";
    RCLCPP_INFO(
        get_logger(),
        "Cartesian planning SUCCESS: fraction=%.4f, points=%zu, time=%.6f s",
        fraction,
        response->trajectory.points.size(),
        elapsed);
  }


  bool build_start_state(
      const std::shared_ptr<PlanMotion::Request> & request,
      moveit::core::RobotState & start_state,
      std::string & error_message)
  {
    if (request->start_joint_names.empty()) {
      error_message =
          "start_joint_names is empty";

      return false;
    }

    if (request->start_joint_positions.empty()) {
      error_message =
          "start_joint_positions is empty";

      return false;
    }

    if (
        request->start_joint_names.size() !=
        request->start_joint_positions.size())
    {
      error_message =
          "start_joint_names and "
          "start_joint_positions size mismatch";

      return false;
    }

    /*
     * 检查重复关节名。
     */
    std::unordered_set<std::string>
        supplied_names;

    for (
        std::size_t i = 0;
        i < request->start_joint_names.size();
        ++i)
    {
      const std::string & name =
          request->start_joint_names[i];

      const double position =
          request->start_joint_positions[i];

      if (name.empty()) {
        error_message =
            "empty joint name";

        return false;
      }

      if (!std::isfinite(position)) {
        error_message =
            "non-finite joint position: " +
            name;

        return false;
      }

      if (!supplied_names.insert(name).second) {
        error_message =
            "duplicate joint name: " +
            name;

        return false;
      }
    }

    /*
     * 检查 MoveIt planning group 所有 active joint
     * 是否都包含在 CommandedState 中。
     */
    const std::vector<std::string> active_joints =
        move_group_->getActiveJoints();

    for (const auto & active_joint : active_joints)
    {
      if (
          supplied_names.find(active_joint) ==
          supplied_names.end())
      {
        error_message =
            "start state missing active joint: " +
            active_joint;

        return false;
      }
    }

    /*
     * Jazzy RobotState 没有 hasVariable()。
     *
     * 使用 getVariableNames() 检查。
     */
    const std::vector<std::string> &
        model_variable_names =
            start_state.getVariableNames();

    start_state.setToDefaultValues();

    for (
        std::size_t i = 0;
        i < request->start_joint_names.size();
        ++i)
    {
      const std::string & name =
          request->start_joint_names[i];

      const double position =
          request->start_joint_positions[i];

      const auto found =
          std::find(
              model_variable_names.begin(),
              model_variable_names.end(),
              name);

      if (found == model_variable_names.end()) {
        error_message =
            "joint does not exist in robot model: " +
            name;

        return false;
      }

      /*
       * setVariablePosition() 是 Jazzy 可用 API。
       */
      start_state.setVariablePosition(
          name,
          position);
    }

    start_state.update();

    return true;
  }


  void handle_plan_motion(
      const std::shared_ptr<PlanMotion::Request> request,
      std::shared_ptr<PlanMotion::Response> response)
  {
    /*
     * MoveGroupInterface 不同时处理多个 plan()。
     */
    std::lock_guard<std::mutex>
        lock(planning_mutex_);

    RCLCPP_INFO(
        get_logger(),
        "--------------------------------------");

    RCLCPP_INFO(
        get_logger(),
        "Received /robot_plan_motion request");

    if (!move_group_) {
      fail(
          response,
          -1,
          "MoveGroupInterface not initialized");

      return;
    }

    /*
     * --------------------------------------------------
     * 检查目标
     * --------------------------------------------------
     *
     * use_joint_target=false: 原有末端 Pose 规划。
     * use_joint_target=true : 关节目标规划（RobotHome 使用）。
     */

    if (!request->use_joint_target) {
      if (
          request->target_pose.header.frame_id.empty())
      {
        fail(
            response,
            -1,
            "target_pose frame_id is empty");

        return;
      }

      if (!finite_pose(request->target_pose)) {
        fail(
            response,
            -1,
            "target pose contains non-finite value");

        return;
      }
    }

    /*
     * --------------------------------------------------
     * 构造明确的 CommandedState
     * --------------------------------------------------
     */

    const auto robot_model =
        move_group_->getRobotModel();

    if (!robot_model) {
      fail(
          response,
          -1,
          "MoveIt robot model unavailable");

      return;
    }

    moveit::core::RobotState
        start_state(robot_model);

    std::string start_state_error;

    if (
        !build_start_state(
            request,
            start_state,
            start_state_error))
    {
      fail(
          response,
          -1,
          "invalid explicit start state: " +
          start_state_error);

      return;
    }

    /*
     * V0.1 最关键的一点：
     *
     * 不允许：
     *
     * setStartStateToCurrentState()
     *
     * 因为目前没有真实位置闭环。
     *
     * Linux 端使用 CommandedState 作为规划起点。
     */
    move_group_->setStartState(
        start_state);

    RCLCPP_INFO(
        get_logger(),
        "Explicit commanded start state:");

    for (
        std::size_t i = 0;
        i < request->start_joint_names.size();
        ++i)
    {
      RCLCPP_INFO(
          get_logger(),
          "  %s = %.6f rad",
          request->start_joint_names[i].c_str(),
          request->start_joint_positions[i]);
    }

    /*
     * --------------------------------------------------
     * Planning 参数
     * --------------------------------------------------
     */

    double planning_time =
        request->planning_time;

    if (
        !std::isfinite(planning_time) ||
        planning_time <= 0.0)
    {
      planning_time =
          default_planning_time_;
    }

    planning_time =
        std::max(
            planning_time,
            0.1);

    double velocity_scaling =
        request->velocity_scaling;

    if (!valid_scaling(velocity_scaling)) {
      velocity_scaling =
          default_velocity_scaling_;
    }

    velocity_scaling =
        std::clamp(
            velocity_scaling,
            0.001,
            1.0);

    double acceleration_scaling =
        request->acceleration_scaling;

    if (!valid_scaling(acceleration_scaling)) {
      acceleration_scaling =
          default_acceleration_scaling_;
    }

    acceleration_scaling =
        std::clamp(
            acceleration_scaling,
            0.001,
            1.0);

    move_group_->setPlanningTime(
        planning_time);

    move_group_->setMaxVelocityScalingFactor(
        velocity_scaling);

    move_group_->setMaxAccelerationScalingFactor(
        acceleration_scaling);

    if (!planning_pipeline_.empty()) {
      move_group_->setPlanningPipelineId(
          planning_pipeline_);
    }

    if (!planner_id_.empty()) {
      move_group_->setPlannerId(
          planner_id_);
    }

    if (request->planning_mode == PlanMotion::Request::PLANNING_MODE_CARTESIAN) {
      if (request->use_joint_target) {
        fail(response, -1, "Cartesian mode requires a pose target");
        return;
      }
      plan_cartesian(
          request,
          start_state,
          robot_model,
          velocity_scaling,
          acceleration_scaling,
          response);
      return;
    }

    if (request->planning_mode != PlanMotion::Request::PLANNING_MODE_OMPL) {
      fail(response, -1, "unsupported planning_mode=" + std::to_string(request->planning_mode));
      return;
    }

    /*
     * --------------------------------------------------
     * Target: Pose 或 Joint
     * --------------------------------------------------
     */

    move_group_->clearPoseTargets();

    if (request->use_joint_target) {
      if (request->target_joint_names.empty()) {
        fail(response, -1, "target_joint_names is empty");
        return;
      }

      if (request->target_joint_names.size() !=
          request->target_joint_positions.size())
      {
        fail(
            response,
            -1,
            "target_joint_names and target_joint_positions size mismatch");
        return;
      }

      std::map<std::string, double> joint_target;
      for (std::size_t i = 0; i < request->target_joint_names.size(); ++i) {
        const auto & name = request->target_joint_names[i];
        const double position = request->target_joint_positions[i];
        if (name.empty()) {
          fail(response, -1, "empty target joint name");
          return;
        }
        if (!std::isfinite(position)) {
          fail(response, -1, "non-finite target joint position: " + name);
          return;
        }
        if (!joint_target.emplace(name, position).second) {
          fail(response, -1, "duplicate target joint name: " + name);
          return;
        }
      }

      const std::vector<std::string> active_joints =
          move_group_->getActiveJoints();
      if (joint_target.size() != active_joints.size()) {
        fail(
            response,
            -1,
            "joint target must contain exactly all active planning-group joints");
        return;
      }
      for (const auto & active_joint : active_joints) {
        if (joint_target.find(active_joint) == joint_target.end()) {
          fail(
              response,
              -1,
              "joint target missing active joint: " + active_joint);
          return;
        }
      }

      if (!move_group_->setJointValueTarget(joint_target)) {
        fail(response, -1, "MoveIt rejected joint target");
        return;
      }

      RCLCPP_INFO(get_logger(), "Joint target:");
      for (const auto & item : joint_target) {
        RCLCPP_INFO(
            get_logger(),
            "  %s = %.6f rad",
            item.first.c_str(),
            item.second);
      }
    }
    else {
      geometry_msgs::msg::PoseStamped target_pose =
          request->target_pose;

      if (!normalize_quaternion(target_pose)) {
        fail(
            response,
            -1,
            "invalid target quaternion");

        return;
      }

      /*
       * 先把末端位姿解析成一个明确的关节目标，再交给 OMPL。上面的显式起点
       * 会成为这次 IK 的种子；如果直接 setPoseTarget()，规划器可能在目标
       * 采样时选中另一条很远但末端姿态等价的 IK 分支。
       */
      bool pose_target_ok = false;

      if (end_effector_link_.empty()) {
        pose_target_ok =
            move_group_->setJointValueTarget(
                target_pose);
      }
      else {
        pose_target_ok =
            move_group_->setJointValueTarget(
                target_pose,
                end_effector_link_);
      }

      if (!pose_target_ok) {
        move_group_->clearPoseTargets();

        fail(
            response,
            -1,
            "seeded IK failed for target pose");

        return;
      }

      const auto * joint_model_group =
          robot_model->getJointModelGroup(
              planning_group_);

      if (!joint_model_group) {
        fail(
            response,
            -1,
            "planning joint model group unavailable");

        return;
      }

      std::vector<double> resolved_target;

      move_group_->getJointValueTarget(
          resolved_target);

      const std::vector<std::string> & variable_names =
          joint_model_group->getVariableNames();

      if (resolved_target.size() != variable_names.size()) {
        fail(
            response,
            -1,
            "seeded IK target size mismatch");

        return;
      }

      RCLCPP_INFO(
          get_logger(),
          "Seeded IK joint target:");

      std::map<std::string, double>
          nearest_equivalent_target;

      for (std::size_t i = 0; i < variable_names.size(); ++i) {
        const std::string & variable_name =
            variable_names[i];

        const double raw_target_position =
            resolved_target[i];

        const double start_position =
            start_state.getVariablePosition(
                variable_name);

        const double target_position =
            closest_equivalent_revolute_position(
                robot_model,
                variable_name,
                raw_target_position,
                start_position);

        const double joint_delta =
            target_position - start_position;

        if (
            !std::isfinite(target_position) ||
            !std::isfinite(joint_delta))
        {
          fail(
              response,
              -1,
              "seeded IK returned a non-finite joint value: " +
              variable_name);

          return;
        }

        nearest_equivalent_target[variable_name] =
            target_position;

        RCLCPP_INFO(
            get_logger(),
            "  %s = %.6f rad (raw IK = %.6f rad, delta = %.6f rad)",
            variable_name.c_str(),
            target_position,
            raw_target_position,
            joint_delta);

        if (
            std::abs(joint_delta) >
            max_pose_ik_joint_delta_)
        {
          fail(
              response,
              -1,
              "seeded IK joint jump exceeds safety limit for " +
              variable_name +
              ": delta=" +
              std::to_string(joint_delta) +
              " rad, limit=" +
              std::to_string(max_pose_ik_joint_delta_) +
              " rad");

          return;
        }
      }

      /*
       * UR 旋转关节可用 ±2π 的不同数值表达同一姿态。把最接近起点且在限位内
       * 的等价角重新设置给 MoveIt，保证 OMPL 规划的就是安全检查过的短分支。
       */
      if (!move_group_->setJointValueTarget(nearest_equivalent_target)) {
        fail(
            response,
            -1,
            "MoveIt rejected nearest equivalent seeded IK target");

        return;
      }

      RCLCPP_INFO(
          get_logger(),
          "Pose target:");

      RCLCPP_INFO(
          get_logger(),
          "  frame = %s",
          target_pose.header.frame_id.c_str());

      RCLCPP_INFO(
          get_logger(),
          "  xyz = [%.6f, %.6f, %.6f]",
          target_pose.pose.position.x,
          target_pose.pose.position.y,
          target_pose.pose.position.z);

      RCLCPP_INFO(
          get_logger(),
          "  quaternion = "
          "[%.6f, %.6f, %.6f, %.6f]",
          target_pose.pose.orientation.x,
          target_pose.pose.orientation.y,
          target_pose.pose.orientation.z,
          target_pose.pose.orientation.w);
    }

    /*
     * --------------------------------------------------
     * PLAN ONLY
     * --------------------------------------------------
     */

    MoveGroupInterface::Plan plan;

    const auto begin =
        std::chrono::steady_clock::now();

    moveit::core::MoveItErrorCode
        moveit_result;

    try {
      /*
       * 这里只调用 plan()。
       *
       * 不调用：
       *   move()
       *   execute()
       *   asyncExecute()
       *
       * 所以不会执行 TCP 运动。
       */
      moveit_result =
          move_group_->plan(plan);
    }
    catch (const std::exception & ex) {
      move_group_->clearPoseTargets();

      const auto end =
          std::chrono::steady_clock::now();

      const double elapsed =
          std::chrono::duration<double>(
              end - begin).count();

      fail(
          response,
          -1,
          std::string(
              "MoveIt plan exception: ") +
              ex.what(),
          elapsed);

      return;
    }
    catch (...) {
      move_group_->clearPoseTargets();

      const auto end =
          std::chrono::steady_clock::now();

      const double elapsed =
          std::chrono::duration<double>(
              end - begin).count();

      fail(
          response,
          -1,
          "MoveIt plan unknown exception",
          elapsed);

      return;
    }

    const auto end =
        std::chrono::steady_clock::now();

    const double wall_time =
        std::chrono::duration<double>(
            end - begin).count();

    move_group_->clearPoseTargets();

    /*
     * Jazzy:
     *
     * plan.planning_time
     * plan.trajectory
     *
     * 不再是：
     *
     * plan.planning_time_
     * plan.trajectory_
     */
    response->moveit_error_code =
        moveit_result.val;

    if (
        std::isfinite(plan.planning_time) &&
        plan.planning_time >= 0.0)
    {
      response->planning_time =
          plan.planning_time;
    }
    else {
      response->planning_time =
          wall_time;
    }

    const bool success =
        static_cast<bool>(moveit_result);

    response->success =
        success;

    if (!success) {
      response->trajectory =
          trajectory_msgs::msg::JointTrajectory();

      response->message =
          "MoveIt planning failed, error_code=" +
          std::to_string(
              moveit_result.val) +
          ", error_name=" + moveit_error_name(moveit_result.val) +
          ", planning_time_sec=" + std::to_string(response->planning_time);

      RCLCPP_ERROR(
          get_logger(),
          "%s",
          response->message.c_str());

      return;
    }

    /*
     * Jazzy API：
     *
     * Plan::trajectory
     */
    response->trajectory =
        plan.trajectory.joint_trajectory;

    if (
        response->trajectory.joint_names.empty())
    {
      response->success = false;

      response->message =
          "MoveIt returned success but "
          "joint_names is empty";

      RCLCPP_ERROR(
          get_logger(),
          "%s",
          response->message.c_str());

      return;
    }

    if (
        response->trajectory.points.empty())
    {
      response->success = false;

      response->message =
          "MoveIt returned success but "
          "trajectory has no points";

      RCLCPP_ERROR(
          get_logger(),
          "%s",
          response->message.c_str());

      return;
    }

    response->message =
        "planning succeeded";

    RCLCPP_INFO(
        get_logger(),
        "Planning SUCCESS");

    RCLCPP_INFO(
        get_logger(),
        "MoveIt error code = %d",
        moveit_result.val);

    RCLCPP_INFO(
        get_logger(),
        "Planning time = %.6f s",
        response->planning_time);

    RCLCPP_INFO(
        get_logger(),
        "Trajectory points = %zu",
        response->trajectory.points.size());

    RCLCPP_INFO(
        get_logger(),
        "PLAN ONLY: no trajectory execution");

    RCLCPP_INFO(
        get_logger(),
        "--------------------------------------");
  }


private:
  std::string service_name_;
  std::string planning_group_;
  std::string end_effector_link_;
  std::string planning_pipeline_;
  std::string planner_id_;

  double default_planning_time_{5.0};
  double default_velocity_scaling_{0.15};
  double default_acceleration_scaling_{0.15};
  double max_pose_ik_joint_delta_{1.0};

  std::unique_ptr<MoveGroupInterface>
      move_group_;

  rclcpp::CallbackGroup::SharedPtr
      service_callback_group_;

  rclcpp::Service<PlanMotion>::SharedPtr
      plan_service_;

  std::mutex planning_mutex_;
};


int main(
    int argc,
    char ** argv)
{
  rclcpp::init(
      argc,
      argv);

  /*
   * launch 会传入：
   *
   * planner.yaml
   * robot_description
   * robot_description_semantic
   * robot_description_kinematics
   * MoveIt 相关参数
   *
   * 允许这些参数从 overrides 自动声明。
   */
  rclcpp::NodeOptions options;

  options
      .automatically_declare_parameters_from_overrides(
          true);

  auto node =
      std::make_shared<MoveItPlanServer>(
          options);

  /*
   * MoveGroupInterface::plan() 本身是阻塞的，
   * 同时需要 ROS callbacks。
   *
   * 所以使用 MultiThreadedExecutor。
   */
  rclcpp::executors::MultiThreadedExecutor
      executor(
          rclcpp::ExecutorOptions(),
          4);

  executor.add_node(node);

  std::thread spin_thread(
      [&executor]()
      {
        executor.spin();
      });

  try {
    node->initialize();
  }
  catch (const std::exception & ex) {
    RCLCPP_FATAL(
        node->get_logger(),
        "MoveItPlanServer initialization "
        "failed: %s",
        ex.what());

    executor.cancel();

    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }

    if (spin_thread.joinable()) {
      spin_thread.join();
    }

    return 1;
  }
  catch (...) {
    RCLCPP_FATAL(
        node->get_logger(),
        "MoveItPlanServer initialization "
        "failed: unknown exception");

    executor.cancel();

    if (rclcpp::ok()) {
      rclcpp::shutdown();
    }

    if (spin_thread.joinable()) {
      spin_thread.join();
    }

    return 1;
  }

  if (spin_thread.joinable()) {
    spin_thread.join();
  }

  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }

  return 0;
}
