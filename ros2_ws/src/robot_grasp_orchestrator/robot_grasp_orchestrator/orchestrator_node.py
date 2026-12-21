# Showcase copy: local network defaults replaced by loopback.
'''Unity、CROG/VL-Grasp 和 MoveIt 的端到端抓取编排器。

Prepare 按 Goal 选择后端：CROG 保持 RGB→rank-1→同帧投影，VLG 使用独立 RGB-D→
Top-k 6-DoF，并都先生成三段 MoveIt 计划。Execute 接受仍新鲜、明确标记为可执行的
CROG 一次性 plan_id；VLG 只在 execution-scene contract、运行时 tool0 标定、官方确认
口令和 Unity-only 门禁全部通过后受控执行。任何运动阶段失败都会 stop，并按安全状态处理
CommandedState 与 sticky scene monitor。
'''

import base64
import copy
import json
import math
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import rclpy
from geometry_msgs.msg import PoseStamped, TransformStamped
from moveit_msgs.msg import MoveItErrorCodes, PlanningSceneComponents, RobotState
from moveit_msgs.srv import GetPositionFK, GetPlanningScene, GetStateValidity
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rcl_interfaces.msg import ParameterType
from rcl_interfaces.srv import GetParameters
from .wsg_model_geometry import (bind_description as bind_wsg_description,
                                 bind_trajectory_sweep as bind_wsg_trajectory_sweep)
from robot_control_server.wsg_joint_state import planning_joint_state as wsg_planning_joint_state
from .gripper_contact import (
    command_complete as wsg_command_complete,
    grasp_attempt_result as wsg_grasp_attempt_result,
    position_wait_timeout as wsg_position_wait_timeout,
)
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import JointState, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from std_srvs.srv import Empty
from tf2_ros import TransformBroadcaster

from robot_control_interfaces.action import (
    ExecutePreparedGrasp,
    ExecuteTrajectory,
    InspectTool0Calibration,
    PreflightPreparedGrasp,
    PrepareGrasp,
)
from robot_control_interfaces.srv import (
    InvalidateCommandedState,
    PlanMotion,
    RobotPlatformCall,
    SetCommandedState,
)

from .crog_client import CrogTcpClient
from .crog_environment import predicted_target_mask as crog_predicted_target_mask
from .wsg_tool_geometry import (require_width as require_wsg_width,
                                validate_planning_status, require_contact_execution)
from .gripper_contact import contact_configuration, require_contact_configuration, contact_wait_timeout
from .environment_cloud import (
    EnvironmentObservation,
    build_environment_observation,
    build_transport_batches,
)
from .environment_receipt import (
    EnvironmentReceipt,
    FilteredCloudAck,
    aggregate_filtered_cloud_acks,
    environment_receipt,
    filtered_cloud_ack,
)
from .execution_scene_contract import (
    ASSOCIATION_GEOMETRY_SOURCE,
    ASSOCIATION_POLICY,
    ATTACHED_MOTION_POLICY,
    EXECUTION_OCCUPANCY_TARGET_POLICY,
    ExecutionSceneContractError,
    ExecutionSceneGuard,
    MAXIMUM_ALLOWED_MONITOR_GAP_SEC,
    MONITOR_TRACKING_SCOPE,
    MONITOR_TTL_SEC,
    SceneMonitorCheckpoint,
    SceneMonitorCompletion,
    build_execution_scene_contract,
    require_robot_start_match as require_execution_robot_start_match,
    require_runtime_binding as require_execution_runtime_binding,
    validate_execution_scene_contract,
)
from .execution_scene_exchange import (
    as_environment_observation as execution_occupancy_observation,
    bind_execution_occupancy,
    make_associate_frozen_grasp_request,
    make_begin_monitor_request,
    validate_association_exchange,
    validate_begin_monitor_exchange,
)
from .diagnostics import format_prepare_failure
from .geometry import (
    quaternion_from_rotation_columns,
    require_point_in_workspace,
    shifted,
    tool_origin_for_contact,
    top_down_quaternion_from_grasp_axis,
    vlg_pad_center_for_grasp,
    vlg_grasp_in_base,
)
from .planning_scene_snapshot import OctomapSnapshot, octomap_snapshot
from .wsg_planning_status import wait_for_planning_status
from .predicted_target_exclusion import (
    PredictedTargetExclusion,
    derive_predicted_target_exclusion,
)
from .preflight_policy import (
    max_named_joint_error,
    plan_lease_status,
    require_environment_replay_match,
    require_fresh_preflight_authorization,
)
from .selection_policy import (
    VLG_EXECUTION_BLOCK_REASON,
    execution_policy,
    handles_match,
    ordered_vlg_candidates,
    require_anonymous_handle,
    resolve_perception_backend,
    select_primary_model_candidate,
)
from .scene_lease import (
    SceneObservationLease,
    make_begin_request as make_scene_lease_begin_request,
    make_validate_request as make_scene_lease_validate_request,
    validate_begin_exchange as validate_scene_lease_begin_exchange,
    validate_lease_exchange as validate_scene_lease_exchange,
)
from .scene_occupancy import (
    SceneOccupancySnapshot,
    make_capture_request as make_scene_occupancy_request,
    validate_capture_exchange as validate_scene_occupancy_exchange,
)
from .tool0_calibration import (
    Tool0CalibrationSession,
    pose_error as tool0_pose_error,
    validate_observation as validate_tool0_observation,
)
from .trajectory_sweep import TrajectorySweep, build_trajectory_sweep
from .vlg_client import (
    VlgTcpClient,
    validate_frame_exchange,
    validate_info_infer_association,
    validate_unity_handoff,
)
from .vlg_execution_policy import authorize_vlg_unity_execution


class OperationCanceled(RuntimeError):
    # 用专门异常把用户取消与普通执行错误分开，Action 最终状态才能正确设为 canceled。
    pass


class CandidatePlanInfeasible(RuntimeError):
    '''MoveIt 正常返回“该目标无可行规划”，允许检查等价姿态或下一 rank。'''


class PlanningContractError(RuntimeError):
    '''MoveIt 服务没有返回符合成功契约的响应，必须终止整个 Prepare。'''


class VlgCandidateRejected(RuntimeError):
    '''候选违反宽度/工作区/轨迹门限，或两个对称姿态均明确不可规划。'''


@dataclass
class PreparedPlan:
    # prepare 阶段冻结的完整证据：感知帧、候选、起点、场景、三个位姿和三条轨迹。
    # consumed 确保 plan_id 一次性使用，created_monotonic 用于不受系统时钟影响的 TTL。
    plan_id: str
    created_monotonic: float
    backend: str
    execution_ready: bool
    execution_block_reason: str
    prompt: str
    frame_id: str
    scene_revision: int
    candidate_id: str
    gripper_width_m: float
    has_image_plane_candidate: bool
    projection_request: dict
    candidate: dict
    # 句柄由 Unity 在本次 Play 会话随机生成，只绑定“CROG 首选像素实际命中的物体”。
    # 它不携带物体名称、Tag 或类别，执行阶段只能用它复核同一个物理对象。
    object_handle: str
    # 评分器仅封存初始 Ground Truth，prepare 得不到任何位姿真值。
    evaluation_trial_id: str
    start_joint_names: List[str]
    start_joint_positions: List[float]
    contact_pose: PoseStamped
    pregrasp_pose: PoseStamped
    lift_pose: PoseStamped
    pregrasp_trajectory: object
    descend_trajectory: object
    lift_trajectory: object
    max_joint_delta: float
    debug_image_path: str
    environment_id: str = ''
    environment_cloud_sha256: str = ''
    environment_voxel_count: int = 0
    environment_observation_applied: bool = False
    environment_filtered_cloud_sha256: str = ''
    environment_filtered_content_sha256: str = ''
    environment_filtered_point_count: int = 0
    environment_filtered_serialized_bytes: int = 0
    environment_receipt_sha256: str = ''
    environment_receipt_verified: bool = False
    environment_octomap_sha256: str = ''
    environment_octomap_serialized_bytes: int = 0
    environment_snapshot_verified: bool = False
    scene_lease_id: str = ''
    scene_lease_receipt_sha256: str = ''
    scene_fingerprint_sha256: str = ''
    scene_tracked_collision_geometry_count: int = 0
    scene_change_tracking_scope: str = ''
    scene_occupancy_scope: str = ''
    scene_observation_lease_verified: bool = False
    full_scene_change_tracking_ok: bool = False
    full_scene_occupancy_coverage_ok: bool = False
    scene_occupancy_snapshot_id: str = ''
    scene_occupancy_receipt_sha256: str = ''
    scene_occupancy_data_sha256: str = ''
    scene_occupancy_profile_id: str = ''
    scene_occupancy_occupied_voxel_count: int = 0
    scene_occupancy_total_voxel_count: int = 0
    scene_occupancy_snapshot_verified: bool = False
    scene_occupancy_declared_volume_complete: bool = False
    predicted_target_exclusion_id: str = ''
    predicted_target_exclusion_profile_id: str = ''
    predicted_target_surface_sha256: str = ''
    predicted_target_exclusion_receipt_sha256: str = ''
    predicted_target_excluded_data_sha256: str = ''
    predicted_target_retained_data_sha256: str = ''
    predicted_target_surface_point_count: int = 0
    predicted_target_seed_voxel_count: int = 0
    predicted_target_excluded_voxel_count: int = 0
    predicted_target_retained_voxel_count: int = 0
    predicted_target_exclusion_verified: bool = False
    full_object_exclusion_coverage_ok: bool = False
    planning_occupancy_environment_id: str = ''
    planning_occupancy_receipt_sha256: str = ''
    planning_occupancy_octomap_sha256: str = ''
    planning_occupancy_octomap_serialized_bytes: int = 0
    planning_occupancy_applied: bool = False
    frozen_trajectory_sweep_sha256: str = ''
    frozen_trajectory_sweep_sample_count: int = 0
    frozen_trajectory_sweep_max_joint_step_rad: float = 0.0
    frozen_trajectory_sweep_verified: bool = False
    execution_scene_coverage_ok: bool = False
    scene_collision_sync_ok: bool = False
    tool_axis_calibration_id: str = ''
    tool0_calibration_ok: bool = False
    execution_scene_contract_sha256: str = ''
    execution_monitor_id: str = ''
    tool0_runtime_calibration_id: str = ''
    runtime_session_id: str = ''
    # Immutable, anonymous replay material is retained in memory only for the
    # plan TTL. It contains depth-derived XYZ points and hashes, never Unity
    # names, handles, semantic masks, object transforms, or Ground Truth.
    environment_observation: EnvironmentObservation = None
    environment_receipt: EnvironmentReceipt = None
    scene_observation_lease: SceneObservationLease = None
    scene_occupancy_snapshot: SceneOccupancySnapshot = None
    predicted_target_exclusion: PredictedTargetExclusion = None
    planning_occupancy_observation: EnvironmentObservation = None
    planning_occupancy_receipt: EnvironmentReceipt = None
    planning_occupancy_snapshot: OctomapSnapshot = None
    frozen_trajectory_sweep: TrajectorySweep = None
    # v1.14 execution evidence is created only after the model candidate is
    # frozen. These opaque, anonymous objects never flow back into ranking.
    execution_grasp_association: object = None
    execution_occupancy_snapshot: object = None
    execution_scene_monitor_lease: object = None
    execution_scene_contract: object = None
    execution_scene_guard: object = None
    preflight_authorized_contract_sha256: str = ''
    preflight_authorized_monotonic: float = 0.0
    consumed: bool = False


@dataclass(frozen=True)
class VlgExecutionArtifacts:
    '''Post-freeze evidence used by the Unity-only VLG execution path.

    Keeping this bundle separate from ``PreparedPlan`` makes the trust
    boundary visible: no member exists until model rank, symmetry and IK branch
    are frozen.  A failure while creating any member aborts the whole Prepare;
    the candidate loop is never resumed.
    '''

    plan_id: str
    branch: tuple
    association: object
    monitor_lease: object
    target_excluded_occupancy: object
    planning_observation: EnvironmentObservation
    planning_receipt: EnvironmentReceipt
    planning_snapshot: OctomapSnapshot
    trajectory_sweep: TrajectorySweep
    contract: object
    guard: ExecutionSceneGuard


class RobotGraspOrchestrator(Node):
    # 高层节点不直接连接 Unity 5005；所有 Unity 调用必须通过 executor 白名单桥。
    def __init__(self) -> None:
        super().__init__('robot_grasp_orchestrator')
        self.declare_parameter('default_backend', 'crog')
        self.declare_parameter('crog_host', '127.0.0.1')
        self.declare_parameter('crog_port', 5007)
        self.declare_parameter('crog_timeout_sec', 60.0)
        self.declare_parameter('vlg_host', '127.0.0.1')
        self.declare_parameter('vlg_port', 5009)
        self.declare_parameter('vlg_timeout_sec', 120.0)
        self.declare_parameter('vlg_profile_id', 'default-v1')
        self.declare_parameter('vlg_top_k', 5)
        self.declare_parameter('vlg_request_seed', 42)
        self.declare_parameter('vlg_environment_cloud_topic', '/robotplatform/vlg_environment_cloud')
        self.declare_parameter(
            'vlg_environment_filtered_cloud_topic',
            '/robotplatform/vlg_environment_cloud_filtered',
        )
        self.declare_parameter('vlg_environment_voxel_size_m', 0.01)
        self.declare_parameter('vlg_environment_min_depth_m', 0.05)
        self.declare_parameter('vlg_environment_max_depth_m', 3.0)
        self.declare_parameter('vlg_environment_target_padding_px', 2)
        self.declare_parameter('vlg_environment_min_voxels', 20)
        self.declare_parameter('vlg_environment_max_points_per_cloud', 24000)
        self.declare_parameter('vlg_environment_inter_batch_delay_sec', 0.55)
        self.declare_parameter('vlg_environment_sync_timeout_sec', 5.0)
        self.declare_parameter('vlg_trajectory_sweep_group_name', 'ur_manipulator')
        self.declare_parameter('vlg_trajectory_sweep_max_joint_step_rad', 0.05)
        self.declare_parameter('vlg_trajectory_sweep_max_samples', 4096)
        self.declare_parameter('vlg_trajectory_sweep_timeout_sec', 10.0)
        self.declare_parameter('moveit_model_parameters_service', '/move_group/get_parameters')
        self.declare_parameter('quality_threshold', 0.4)
        self.declare_parameter('top_k', 5)
        self.declare_parameter('plan_ttl_sec', 120.0)
        # Code defaults remain fail-closed. The delivered Unity simulation
        # profile must explicitly opt in and Execute still checks every runtime
        # contract/confirmation before its first side effect.
        self.declare_parameter('vlg_unity_execution_enabled', False)
        self.declare_parameter('vlg_execution_plan_ttl_sec', 45.0)
        self.declare_parameter('vlg_preflight_authorization_ttl_sec', 90.0)
        self.declare_parameter('pregrasp_clearance_m', 0.10)
        self.declare_parameter('lift_distance_m', 0.08)
        self.declare_parameter('min_verified_lift_m', 0.05)
        self.declare_parameter('joint_start_tolerance_rad', 0.01)
        self.declare_parameter('joint_finish_tolerance_rad', 0.03)
        self.declare_parameter('max_plan_joint_delta_rad', 1.0)
        self.declare_parameter('max_grasp_width_m', 0.115)
        self.declare_parameter('vlg_workspace_min_xyz_m', [-0.8, -0.8, -0.05])
        self.declare_parameter('vlg_workspace_max_xyz_m', [0.8, 0.8, 0.8])
        self.declare_parameter('planning_time_sec', 5.0)
        self.declare_parameter('velocity_scaling', 0.05)
        self.declare_parameter('acceleration_scaling', 0.05)
        self.declare_parameter('cartesian_eef_step_m', 0.005)
        self.declare_parameter('cartesian_min_fraction', 0.98)
        self.declare_parameter('hold_after_lift_sec', 2.0)
        self.declare_parameter('service_timeout_sec', 15.0)
        self.declare_parameter('debug_directory', '~/robot_ws/grasp_debug')
        # Runtime tool0 calibration is an observation-only Action.  It compares
        # independent Unity articulation and MoveIt FK results but never moves.
        self.declare_parameter('tool0_position_tolerance_m', 0.01)
        self.declare_parameter('tool0_orientation_tolerance_deg', 2.0)
        self.declare_parameter('tool0_calibration_min_samples', 4)
        self.declare_parameter('tool0_calibration_min_joint_span_rad', 0.04)
        self.declare_parameter(
            'tool0_calibration_coverage_joints',
            ['wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint'],
        )

        self.crog = CrogTcpClient(
            str(self.get_parameter('crog_host').value),
            int(self.get_parameter('crog_port').value),
        )
        self.default_backend = resolve_perception_backend(
            '', str(self.get_parameter('default_backend').value)
        )
        self.vlg = VlgTcpClient(
            str(self.get_parameter('vlg_host').value),
            int(self.get_parameter('vlg_port').value),
        )
        self._cb_group = ReentrantCallbackGroup()
        self._bridge = self.create_client(
            RobotPlatformCall, '/robotplatform/call', callback_group=self._cb_group
        )
        self._planner = self.create_client(
            PlanMotion, '/robot_plan_motion', callback_group=self._cb_group
        )
        self._clear_octomap = self.create_client(
            Empty, '/clear_octomap', callback_group=self._cb_group
        )
        self._get_planning_scene = self.create_client(
            GetPlanningScene, '/get_planning_scene', callback_group=self._cb_group
        )
        self._get_wsg_model_parameters = self.create_client(
            GetParameters, str(self.get_parameter('moveit_model_parameters_service').value), callback_group=self._cb_group
        )
        self._get_state_validity = self.create_client(
            GetStateValidity, '/check_state_validity', callback_group=self._cb_group
        )
        self._compute_fk = self.create_client(
            GetPositionFK, '/compute_fk', callback_group=self._cb_group
        )
        self._set_state = self.create_client(
            SetCommandedState, '/robot_set_commanded_state', callback_group=self._cb_group
        )
        self._invalidate_state = self.create_client(
            InvalidateCommandedState,
            '/robot_invalidate_commanded_state',
            callback_group=self._cb_group,
        )
        self._executor = ActionClient(
            self,
            ExecuteTrajectory,
            '/robot_execute_trajectory',
            callback_group=self._cb_group,
        )
        environment_qos = QoSProfile(depth=1)
        environment_qos.reliability = ReliabilityPolicy.RELIABLE
        self._environment_cloud = self.create_publisher(
            PointCloud2,
            str(self.get_parameter('vlg_environment_cloud_topic').value),
            environment_qos,
        )
        # MoveIt publishes this topic only after applying its URDF-based robot
        # self-filter. Matching the exact source stamp prevents an old or
        # unrelated filtered cloud from acknowledging the current request.
        filtered_qos = QoSProfile(depth=1)
        filtered_qos.reliability = ReliabilityPolicy.BEST_EFFORT
        self._filtered_cloud_lock = threading.Lock()
        self._filtered_cloud_event = threading.Event()
        self._expected_filtered_stamp_ns = None
        self._filtered_cloud_ack = None
        self._environment_filtered_cloud = self.create_subscription(
            PointCloud2,
            str(self.get_parameter('vlg_environment_filtered_cloud_topic').value),
            self._on_filtered_environment_cloud,
            filtered_qos,
            callback_group=self._cb_group,
        )
        self._environment_tf = TransformBroadcaster(self)

        self._plans: Dict[str, PreparedPlan] = {}
        # 准备计划、operation 互斥和夹爪 command_id 分别用独立锁，避免扩大锁范围。
        self._plans_lock = threading.Lock()
        self._operation_lock = threading.Lock()
        self._operation_busy = False
        self._vlg_environment_active = False
        self._vlg_environment_id = ''
        self._vlg_octomap_snapshot = None
        self._vlg_environment_receipt = None
        self._gripper_command_lock = threading.Lock()
        self._gripper_command_id = 1
        self._tool0_calibration_session = self._new_tool0_calibration_session()
        self._tool0_runtime_calibration_id = ''
        self._tool0_runtime_session_id = ''

        self._prepare_server = ActionServer(
            self,
            PrepareGrasp,
            '/robot_prepare_grasp',
            execute_callback=self.prepare_grasp,
            goal_callback=self.prepare_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        self._execute_server = ActionServer(
            self,
            ExecutePreparedGrasp,
            '/robot_execute_prepared_grasp',
            execute_callback=self.execute_prepared_grasp,
            goal_callback=self.execute_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        self._preflight_server = ActionServer(
            self,
            PreflightPreparedGrasp,
            '/robot_preflight_prepared_grasp',
            execute_callback=self.preflight_prepared_grasp,
            goal_callback=self.preflight_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        self._tool0_calibration_server = ActionServer(
            self,
            InspectTool0Calibration,
            '/robot_inspect_tool0_calibration',
            execute_callback=self.inspect_tool0_calibration,
            goal_callback=self.tool0_calibration_goal_callback,
            cancel_callback=self.cancel_callback,
            callback_group=self._cb_group,
        )
        self.get_logger().info('Grasp prepare action ready: /robot_prepare_grasp')
        self.get_logger().info(
            'Read-only VLG preflight action ready: /robot_preflight_prepared_grasp'
        )
        self.get_logger().info(
            'Read-only tool0 calibration action ready: /robot_inspect_tool0_calibration'
        )
        self.get_logger().info('Prepared-grasp execution action ready: /robot_execute_prepared_grasp')

    def prepare_goal_callback(self, request: PrepareGrasp.Goal) -> GoalResponse:
        if not request.prompt.strip():
            return GoalResponse.REJECT
        try:
            resolve_perception_backend(request.backend, self.default_backend)
        except ValueError as exc:
            self.get_logger().warning(f'Reject prepare goal: {exc}')
            return GoalResponse.REJECT
        return self._claim_operation()

    def execute_goal_callback(self, request: ExecutePreparedGrasp.Goal) -> GoalResponse:
        if not request.plan_id.strip():
            return GoalResponse.REJECT
        return self._claim_operation()

    def preflight_goal_callback(self, request: PreflightPreparedGrasp.Goal) -> GoalResponse:
        if not request.plan_id.strip():
            return GoalResponse.REJECT
        return self._claim_operation()

    def tool0_calibration_goal_callback(
        self, _request: InspectTool0Calibration.Goal
    ) -> GoalResponse:
        return self._claim_operation()

    def _claim_operation(self) -> GoalResponse:
        # prepare、只读 preflight 与 execute 共享高层互斥锁，防止临时场景交叉污染。
        with self._operation_lock:
            if self._operation_busy:
                return GoalResponse.REJECT
            self._operation_busy = True
        return GoalResponse.ACCEPT

    def _release_operation(self) -> None:
        with self._operation_lock:
            self._operation_busy = False

    def _new_tool0_calibration_session(self) -> Tool0CalibrationSession:
        return Tool0CalibrationSession(
            position_tolerance_m=float(
                self.get_parameter('tool0_position_tolerance_m').value
            ),
            orientation_tolerance_deg=float(
                self.get_parameter('tool0_orientation_tolerance_deg').value
            ),
            minimum_samples=int(
                self.get_parameter('tool0_calibration_min_samples').value
            ),
            minimum_joint_span_rad=float(
                self.get_parameter('tool0_calibration_min_joint_span_rad').value
            ),
            coverage_joint_names=list(
                self.get_parameter('tool0_calibration_coverage_joints').value
            ),
        )

    def _store_prepared_plan(self, prepared: PreparedPlan) -> None:
        '''Cache a plan and release expired replay clouds from older plans.'''

        now = time.monotonic()
        ttl = float(self.get_parameter('plan_ttl_sec').value)
        with self._plans_lock:
            expired = [
                plan_id
                for plan_id, plan in self._plans.items()
                if plan.consumed or now - plan.created_monotonic > ttl
            ]
            for plan_id in expired:
                del self._plans[plan_id]
            self._plans[prepared.plan_id] = prepared

    @staticmethod
    def cancel_callback(_goal_handle) -> CancelResponse:
        return CancelResponse.ACCEPT

    @staticmethod
    def _wait_future(future, timeout: float):
        event = threading.Event()
        future.add_done_callback(lambda _future: event.set())
        if not event.wait(float(timeout)):
            raise TimeoutError('ROS asynchronous operation timed out')
        return future.result()

    def _wait_client(self, client, description: str, timeout: float = None) -> None:
        timeout = float(timeout or self.get_parameter('service_timeout_sec').value)
        if not client.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f'{description} is unavailable')

    def _robot_call(self, service: str, payload: dict, timeout: float = None) -> dict:
        # 统一经过 /robotplatform/call，确保整个 ROS 图只有 executor 持有 Unity Socket。
        timeout = float(timeout or self.get_parameter('service_timeout_sec').value)
        self._wait_client(self._bridge, '/robotplatform/call', timeout)
        request = RobotPlatformCall.Request()
        request.service = service
        request.payload_json = json.dumps(payload, separators=(',', ':'), ensure_ascii=False)
        request.timeout_sec = timeout
        response = self._wait_future(self._bridge.call_async(request), timeout + 1.0)
        if response is None or not response.success:
            raise RuntimeError(response.error if response else f'{service} returned no response')
        decoded = json.loads(response.payload_json or '{}')
        if not isinstance(decoded, dict):
            raise RuntimeError(f'{service} returned a non-object JSON payload')
        return decoded

    def _begin_scene_observation_lease(self, handoff) -> SceneObservationLease:
        '''Bind the exact RGB-D frame to Unity's non-robot scene change tracker.'''

        contract = handoff.frame_contract
        request = make_scene_lease_begin_request(
            frame_id=contract.frame_id,
            scene_revision=contract.scene_revision,
            rgb_sha256=contract.rgb_sha256,
            depth_sha256=contract.depth_sha256,
        )
        response = self._robot_call('perception/begin_scene_lease', request)
        lease = validate_scene_lease_begin_exchange(request, response)
        # A single registered camera cannot prove occluded/full-volume occupancy.
        # The pure validator rejects any Unity response that overclaims this bit.
        if lease.full_scene_occupancy_coverage_ok or lease.execution_scene_coverage_ok:
            raise PlanningContractError(
                'Single-view scene lease overclaims execution collision coverage'
            )
        return lease

    def _validate_scene_observation_lease(
        self, lease: SceneObservationLease
    ):
        '''Recheck an existing lease; never acquire a replacement for a plan.'''

        request = make_scene_lease_validate_request(lease)
        response = self._robot_call('perception/validate_scene_lease', request)
        return validate_scene_lease_exchange(request, response, lease)

    def _capture_scene_occupancy(
        self, lease: SceneObservationLease
    ) -> SceneOccupancySnapshot:
        '''Capture and validate Unity's anonymous grid for the original lease.'''

        request = make_scene_occupancy_request(lease)
        response = self._robot_call('perception/capture_scene_occupancy', request)
        return validate_scene_occupancy_exchange(request, response, lease)

    @staticmethod
    def _stamp_ns(stamp) -> int:
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _on_filtered_environment_cloud(self, message: PointCloud2) -> None:
        '''Accept only the self-filter output belonging to the armed source stamp.'''

        stamp_ns = self._stamp_ns(message.header.stamp)
        with self._filtered_cloud_lock:
            expected_stamp_ns = self._expected_filtered_stamp_ns
        if expected_stamp_ns is None or stamp_ns != expected_stamp_ns:
            return

        try:
            ack = filtered_cloud_ack(
                stamp_sec=message.header.stamp.sec,
                stamp_nanosec=message.header.stamp.nanosec,
                frame_id=message.header.frame_id,
                fields=(
                    (field.name, field.offset, field.datatype, field.count)
                    for field in message.fields
                ),
                height=message.height,
                width=message.width,
                is_bigendian=message.is_bigendian,
                point_step=message.point_step,
                row_step=message.row_step,
                is_dense=message.is_dense,
                data=message.data,
            )
        except ValueError as exc:
            self.get_logger().warning(
                f'Ignoring malformed matching VLG filtered cloud: {exc}'
            )
            return

        # Recheck the armed stamp under the lock: cleanup or a later request may
        # have reset the waiter while this message was being hashed.
        with self._filtered_cloud_lock:
            if self._expected_filtered_stamp_ns != ack.stamp_ns:
                return
            self._filtered_cloud_ack = ack
            self._filtered_cloud_event.set()

    def _arm_filtered_cloud_ack(self, stamp_ns: int) -> None:
        with self._filtered_cloud_lock:
            self._expected_filtered_stamp_ns = int(stamp_ns)
            self._filtered_cloud_ack = None
            self._filtered_cloud_event.clear()

    def _reset_filtered_cloud_ack(self) -> None:
        with self._filtered_cloud_lock:
            self._expected_filtered_stamp_ns = None
            self._filtered_cloud_ack = None
            self._filtered_cloud_event.clear()

    def _wait_for_filtered_cloud_ack(
        self, stamp_ns: int, timeout: float
    ) -> FilteredCloudAck:
        if not self._filtered_cloud_event.wait(float(timeout)):
            raise TimeoutError(
                'MoveIt self-filter did not acknowledge the VLG cloud timestamp'
            )
        with self._filtered_cloud_lock:
            ack = self._filtered_cloud_ack
        if ack is None or ack.stamp_ns != int(stamp_ns):
            raise PlanningContractError(
                'MoveIt self-filter acknowledgement changed while being consumed'
            )
        return ack

    def _query_octomap_snapshot(self, timeout: float) -> OctomapSnapshot:
        '''读取 MoveIt 当前真正用于规划的 OctoMap，并生成稳定几何摘要。'''
        self._wait_client(self._get_planning_scene, '/get_planning_scene', timeout)
        request = GetPlanningScene.Request()
        request.components.components = PlanningSceneComponents.OCTOMAP
        response = self._wait_future(
            self._get_planning_scene.call_async(request),
            timeout,
        )
        if response is None:
            raise RuntimeError('/get_planning_scene returned no response')
        octomap_with_pose = response.scene.world.octomap
        origin = octomap_with_pose.origin
        tree = octomap_with_pose.octomap
        return octomap_snapshot(
            frame_id=tree.header.frame_id,
            origin_position_xyz=(origin.position.x, origin.position.y, origin.position.z),
            origin_orientation_xyzw=(
                origin.orientation.x,
                origin.orientation.y,
                origin.orientation.z,
                origin.orientation.w,
            ),
            tree_id=tree.id,
            binary=tree.binary,
            resolution=tree.resolution,
            data=tree.data,
        )

    def _wait_for_octomap_state(
        self, expected_nonempty: bool, timeout: float
    ) -> OctomapSnapshot:
        deadline = time.monotonic() + timeout
        last_error = None
        while time.monotonic() < deadline:
            try:
                snapshot = self._query_octomap_snapshot(
                    max(0.1, min(1.0, deadline - time.monotonic()))
                )
                if snapshot.nonempty == expected_nonempty:
                    return snapshot
            except Exception as exc:
                last_error = exc
            time.sleep(0.05)
        state = 'non-empty' if expected_nonempty else 'empty'
        suffix = f': {last_error}' if last_error is not None else ''
        raise TimeoutError(f'MoveIt OctoMap did not become {state}{suffix}')

    def _wait_for_octomap_update(
        self,
        previous: OctomapSnapshot,
        timeout: float,
    ) -> OctomapSnapshot:
        '''Wait until acknowledged cloud data yields the expected non-empty map.

        ``previous`` is optional in practice.  A batch transaction passes
        ``None`` after every exact filtered-cloud acknowledgement has arrived,
        so the complete OctoMap is serialized only once at the transaction
        boundary instead of once per transport chunk.
        '''

        deadline = time.monotonic() + float(timeout)
        last_error = None
        while time.monotonic() < deadline:
            try:
                snapshot = self._query_octomap_snapshot(
                    max(0.1, min(1.0, deadline - time.monotonic()))
                )
                if snapshot.nonempty and (
                    previous is None or snapshot.sha256 != previous.sha256
                ):
                    return snapshot
            except Exception as exc:
                last_error = exc
            time.sleep(0.05)
        suffix = f': {last_error}' if last_error is not None else ''
        raise TimeoutError(
            'Acknowledged VLG cloud did not change the MoveIt OctoMap'
            + suffix
        )

    def _clear_vlg_environment(self, timeout: float = None) -> None:
        timeout = float(
            timeout or self.get_parameter('vlg_environment_sync_timeout_sec').value
        )
        self._wait_client(self._clear_octomap, '/clear_octomap', timeout)
        response = self._wait_future(self._clear_octomap.call_async(Empty.Request()), timeout)
        if response is None:
            raise RuntimeError('/clear_octomap returned no response')
        self._wait_for_octomap_state(False, timeout)
        self._vlg_environment_id = ''
        self._vlg_octomap_snapshot = None
        self._vlg_environment_receipt = None
        self._reset_filtered_cloud_ack()

    def _require_vlg_octomap_snapshot(self, expected: OctomapSnapshot) -> None:
        '''确认候选规划前后 MoveIt 仍使用发布后确认过的同一份碰撞几何。'''
        timeout = float(self.get_parameter('vlg_environment_sync_timeout_sec').value)
        actual = self._query_octomap_snapshot(timeout)
        if not actual.nonempty:
            raise PlanningContractError('VLG OctoMap became empty during planning')
        if actual.sha256 != expected.sha256:
            raise PlanningContractError(
                'VLG OctoMap changed during planning: '
                f'expected={expected.sha256}, actual={actual.sha256}'
            )

    def _ensure_no_stale_vlg_environment(self) -> None:
        '''Clear a VLG OctoMap left behind by an interrupted/failed request.

        The dirty flag is cleared only after MoveIt confirms an empty map.  A
        later CROG Prepare must therefore fail closed instead of silently
        planning against a stale VLG observation when cleanup was unavailable.
        '''
        if not self._vlg_environment_active:
            return
        self._clear_vlg_environment()
        self._vlg_environment_active = False

    def _publish_vlg_environment(self, handoff, inference):
        '''Build and synchronously apply one anonymous target-removed RGB-D cloud.'''

        observation = build_environment_observation(
            handoff.frame,
            handoff.base_from_optical,
            inference['target_mask'],
            voxel_size_m=float(
                self.get_parameter('vlg_environment_voxel_size_m').value
            ),
            min_depth_m=float(
                self.get_parameter('vlg_environment_min_depth_m').value
            ),
            max_depth_m=float(
                self.get_parameter('vlg_environment_max_depth_m').value
            ),
            target_padding_px=int(
                self.get_parameter('vlg_environment_target_padding_px').value
            ),
        )
        self._apply_vlg_environment_observation(observation)
        return observation

    def _publish_crog_environment(self, handoff, inference):
        '''Reuse the real cloud transaction, not an earlier backend's map.'''
        camera = handoff.frame['camera']
        mask = crog_predicted_target_mask(inference, camera['width'], camera['height'])
        self._vlg_environment_active = True
        observation = self._publish_vlg_environment(handoff, {'target_mask': mask})
        snapshot, receipt = self._vlg_octomap_snapshot, self._vlg_environment_receipt
        if (snapshot is None or receipt is None or
                receipt.environment_id != observation.environment_id or
                receipt.source_cloud_sha256 != observation.cloud_sha256 or
                receipt.octomap_sha256 != snapshot.sha256):
            raise PlanningContractError('CROG environment transaction did not produce a bound map')
        return observation, snapshot, receipt

    def _apply_vlg_environment_observation(
        self, observation: EnvironmentObservation
    ):
        '''Place a prebuilt anonymous observation in MoveIt and return its receipt.

        clear 后按受限批次发布；每批必须取得同时间戳 self-filter 回执，全部批次完成后
        只序列化并回读一次最终 OctoMap。最终摘要在规划前后必须保持一致。这建立了
        Plan-only 的 environment_id -> OctoMap snapshot 关联，但单目可见区域仍不是完整
        场景，因此不能单独据此开放 VLG Execute。
        '''
        minimum_voxels = int(self.get_parameter('vlg_environment_min_voxels').value)
        if observation.occupied_voxel_count < minimum_voxels:
            raise RuntimeError(
                'VLG environment observation has only '
                f'{observation.occupied_voxel_count} occupied voxels; '
                f'at least {minimum_voxels} are required'
            )
        timeout = float(self.get_parameter('vlg_environment_sync_timeout_sec').value)
        if timeout <= 0.0:
            raise RuntimeError('vlg_environment_sync_timeout_sec must be positive')
        self._clear_vlg_environment(timeout)

        deadline = time.monotonic() + timeout
        while self._environment_cloud.get_subscription_count() < 1:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    'MoveIt PointCloudOctomapUpdater did not subscribe to the VLG cloud topic'
                )
            time.sleep(0.05)

        filtered_topic = str(
            self.get_parameter('vlg_environment_filtered_cloud_topic').value
        )
        while self.count_publishers(filtered_topic) < 1:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    'MoveIt PointCloudOctomapUpdater did not advertise its '
                    'filtered VLG cloud topic'
                )
            time.sleep(0.05)

        matrix = observation.base_from_optical
        if observation.optical_frame_id == observation.base_frame_id:
            identity = (
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )
            if tuple(matrix) != identity:
                raise PlanningContractError(
                    'same-frame environment observation must use identity transform'
                )
            quaternion = None
        else:
            quaternion = quaternion_from_rotation_columns(
                (matrix[0], matrix[4], matrix[8]),
                (matrix[1], matrix[5], matrix[9]),
                (matrix[2], matrix[6], matrix[10]),
            )

        maximum_points = int(
            self.get_parameter('vlg_environment_max_points_per_cloud').value
        )
        if not 1000 <= maximum_points <= 100000:
            raise PlanningContractError(
                'vlg_environment_max_points_per_cloud must be in [1000,100000]'
            )
        batches = build_transport_batches(
            observation.points_optical_xyz_m,
            maximum_points,
        )
        inter_batch_delay = float(
            self.get_parameter('vlg_environment_inter_batch_delay_sec').value
        )
        if not math.isfinite(inter_batch_delay) or not 0.5 <= inter_batch_delay <= 5.0:
            raise PlanningContractError(
                'vlg_environment_inter_batch_delay_sec must be in [0.5,5.0]'
            )
        acknowledgements = []
        transaction_started = time.monotonic()
        for batch_index, batch in enumerate(batches):
            if batch_index:
                # sensors_3d.yaml limits PointCloudOctomapUpdater to 2 Hz.
                # Publishing sooner is silently rate-limited and would leave
                # the aggregate receipt incomplete.
                time.sleep(inter_batch_delay)
            stamp = self.get_clock().now().to_msg()
            if quaternion is not None:
                transform = TransformStamped()
                transform.header.stamp = stamp
                transform.header.frame_id = observation.base_frame_id
                transform.child_frame_id = observation.optical_frame_id
                transform.transform.translation.x = matrix[3]
                transform.transform.translation.y = matrix[7]
                transform.transform.translation.z = matrix[11]
                (
                    transform.transform.rotation.x,
                    transform.transform.rotation.y,
                    transform.transform.rotation.z,
                    transform.transform.rotation.w,
                ) = quaternion
                self._environment_tf.sendTransform(transform)

            header = Header()
            header.stamp = stamp
            header.frame_id = observation.optical_frame_id
            cloud = point_cloud2.create_cloud_xyz32(header, batch)
            stamp_ns = self._stamp_ns(stamp)
            self._arm_filtered_cloud_ack(stamp_ns)
            acknowledgement_started = time.monotonic()
            self._environment_cloud.publish(cloud)
            acknowledgement = self._wait_for_filtered_cloud_ack(stamp_ns, timeout)
            acknowledgement_elapsed = time.monotonic() - acknowledgement_started
            acknowledgements.append(acknowledgement)
            self.get_logger().info(
                'Acknowledged VLG environment transport batch '
                f'{batch_index + 1}/{len(batches)} points={len(batch)} '
                f'stamp_ns={stamp_ns} '
                f'filtered_points={acknowledgement.point_count} '
                f'ack_elapsed_sec={acknowledgement_elapsed:.6f}'
            )

        # MoveIt's filtered-cloud publication is the completion fence for each
        # updater callback: self-filtering and insertion into the occupancy map
        # have already finished before that acknowledgement is emitted.  Once
        # all exact acknowledgements are present, one final planning-scene
        # query is sufficient to bind the whole ordered transfer to OctoMap.
        final_readback_started = time.monotonic()
        snapshot = self._wait_for_octomap_update(None, timeout)
        final_readback_elapsed = time.monotonic() - final_readback_started
        transaction_elapsed = time.monotonic() - transaction_started
        filtered_ack = aggregate_filtered_cloud_acks(acknowledgements)
        source_stamp_ns = filtered_ack.stamp_ns
        receipt = environment_receipt(
            environment_id=observation.environment_id,
            source_cloud_sha256=observation.cloud_sha256,
            source_stamp_ns=source_stamp_ns,
            filtered_cloud=filtered_ack,
            octomap_sha256=snapshot.sha256,
            octomap_serialized_tree_bytes=snapshot.serialized_tree_bytes,
        )
        self._vlg_environment_id = observation.environment_id
        self._vlg_octomap_snapshot = snapshot
        self._vlg_environment_receipt = receipt
        self.get_logger().info(
            'Applied anonymous VLG planning observation '
            f'environment_id={observation.environment_id} '
            f'voxels={observation.occupied_voxel_count} '
            f'transport_batches={len(batches)} '
            f'target_mask_sha256={observation.target_mask_sha256} '
            f'filtered_points={filtered_ack.point_count} '
            f'filtered_cloud_sha256={filtered_ack.cloud_sha256} '
            f'octomap_sha256={snapshot.sha256} '
            f'octomap_bytes={snapshot.serialized_tree_bytes} '
            f'final_readback_elapsed_sec={final_readback_elapsed:.6f} '
            f'transaction_elapsed_sec={transaction_elapsed:.6f} '
            f'environment_receipt_sha256={receipt.sha256}'
        )
        return snapshot, receipt

    def _read_wsg_model_description(self, deadline):
        remaining = deadline-time.monotonic()
        if remaining <= 0.:
            raise TimeoutError('WSG model read exceeded the existing sweep deadline')
        self._wait_client(self._get_wsg_model_parameters, 'MoveIt robot_description', remaining)
        request = GetParameters.Request()
        request.names = ['robot_description']
        response = self._wait_future(self._get_wsg_model_parameters.call_async(request),
                                     max(0., deadline-time.monotonic()))
        if (response is None or len(response.values) != 1
                or response.values[0].type != ParameterType.PARAMETER_STRING):
            raise PlanningContractError('MoveIt did not return its current robot_description')
        return response.values[0].string_value

    def _validate_frozen_trajectory_sweep(
        self, goal_handle, start_joint_names, start_joint_positions, trajectories, expected_snapshot,
    ):
        """Check the frozen arm path with both jaws open.

        Closing at the destination is observed by Unity's runtime contact and
        structural-collision guards, not an offline full-stroke jaw sweep.
        Read-only, same OctoMap and the existing deadline; no motion is sent.
        """
        if expected_snapshot is None or not expected_snapshot.nonempty:
            raise PlanningContractError('trajectory sweep requires a non-empty OctoMap')
        sweep = build_trajectory_sweep(start_joint_names, start_joint_positions, trajectories,
            maximum_joint_step_rad=float(self.get_parameter('vlg_trajectory_sweep_max_joint_step_rad').value),
            maximum_samples=int(self.get_parameter('vlg_trajectory_sweep_max_samples').value))
        if len(trajectories) != 3:
            raise PlanningContractError('WSG arm sweep requires the three frozen arm segments')
        timeout = float(self.get_parameter('vlg_trajectory_sweep_timeout_sec').value)
        if not math.isfinite(timeout) or timeout <= 0.:
            raise PlanningContractError('trajectory sweep timeout must be positive')
        deadline = time.monotonic()+timeout
        self._check_cancel(goal_handle)
        self._wait_client(self._get_state_validity, '/check_state_validity', timeout)
        self._require_vlg_octomap_snapshot(expected_snapshot)
        model_xml = self._read_wsg_model_description(deadline)
        model = bind_wsg_description(model_xml)
        status = wait_for_planning_status(
            lambda remaining: self._robot_call('gripper/get_status', {}, timeout=remaining),
            deadline=deadline, check_cancel=lambda: self._check_cancel(goal_handle),
            logger=self.get_logger())
        gripper_identity = (status['runtime_session_id'], status['last_command_id'])
        def check_state(names, positions, *, group_name, is_diff, timeout_sec):
            request = GetStateValidity.Request()
            request.group_name = group_name
            request.robot_state = RobotState()
            request.robot_state.is_diff = is_diff
            request.robot_state.joint_state = JointState()
            request.robot_state.joint_state.name = list(names)
            request.robot_state.joint_state.position = list(positions)
            response = self._wait_future(self._get_state_validity.call_async(request), timeout_sec)
            return response.valid if response is not None else None
        for index, positions in enumerate(sweep.states):
            self._check_cancel(goal_handle)
            remaining = deadline-time.monotonic()
            if remaining <= 0.:
                raise TimeoutError('WSG arm sweep exceeded the existing deadline')
            state = wsg_planning_joint_state(sweep.joint_names, positions, left_m=.055, right_m=.055)
            if check_state(state['joint_names'], state['positions'], group_name='', is_diff=False,
                           timeout_sec=remaining) is not True:
                raise CandidatePlanInfeasible(f'Whole-robot WSG arm collision or no response at sample {index}')
        # Keep the model, actual open-state and scene binding. There are no
        # hypothetical closing states or per-jaw service calls here.
        current_xml = self._read_wsg_model_description(deadline)
        if bind_wsg_description(current_xml).model_sha256 != model.model_sha256:
            raise PlanningContractError('MoveIt model changed during WSG trajectory/closure validation')
        wait_for_planning_status(
            lambda remaining: self._robot_call('gripper/get_status', {}, timeout=remaining),
            deadline=deadline, check_cancel=lambda: self._check_cancel(goal_handle),
            logger=self.get_logger(), expected_identity=gripper_identity)
        self._require_vlg_octomap_snapshot(expected_snapshot)
        if time.monotonic() > deadline:
            raise TimeoutError('WSG final checks exceeded the existing sweep deadline')
        result = bind_wsg_trajectory_sweep(sweep, model)
        self.get_logger().info('Verified WSG frozen open-jaw arm trajectory '
            f'arm_samples={sweep.sample_count} closure_precheck=disabled_runtime_contact_guard '
            f'model_sha256={model.model_sha256} '
            f'sha256={result.sha256} octomap_sha256={expected_snapshot.sha256}')
        return result

    def _replay_planning_occupancy_and_sweep(
        self, goal_handle, prepared: PreparedPlan
    ):
        '''Replay the final target-excluded map and validate the frozen path.'''

        observation = prepared.planning_occupancy_observation
        original_receipt = prepared.planning_occupancy_receipt
        original_snapshot = prepared.planning_occupancy_snapshot
        original_sweep = prepared.frozen_trajectory_sweep
        if any(
            value is None
            for value in (
                observation,
                original_receipt,
                original_snapshot,
                original_sweep,
            )
        ):
            raise PlanningContractError(
                'Prepared VLG plan has no target-excluded planning evidence'
            )
        self._ensure_no_stale_vlg_environment()
        self._vlg_environment_active = True
        try:
            snapshot, receipt = self._apply_vlg_environment_observation(observation)
            require_environment_replay_match(original_receipt, receipt)
            sweep = self._validate_frozen_trajectory_sweep(
                goal_handle,
                prepared.start_joint_names,
                prepared.start_joint_positions,
                (
                    prepared.pregrasp_trajectory,
                    prepared.descend_trajectory,
                    prepared.lift_trajectory,
                ),
                snapshot,
            )
            if sweep != original_sweep:
                raise PlanningContractError(
                    'Frozen trajectory sweep changed after Prepare'
                )
            return snapshot, receipt, sweep
        finally:
            if self._vlg_environment_active:
                self._clear_vlg_environment()
                self._vlg_environment_active = False

    def _replay_vlg_environment(self, prepared: PreparedPlan):
        '''Replay a cached observation once, verify it, and always clear MoveIt.

        This helper publishes perception geometry only. It never calls the arm
        executor, gripper services, evaluation services, or Unity motion APIs.
        The dirty flag remains set if cleanup cannot be confirmed, so all later
        high-level operations fail closed through ``_ensure_no_stale...``.
        '''

        observation = prepared.environment_observation
        original_receipt = prepared.environment_receipt
        if observation is None or original_receipt is None:
            raise PlanningContractError('Prepared VLG plan has no replay material')
        self._ensure_no_stale_vlg_environment()
        self._vlg_environment_active = True
        try:
            snapshot, replay_receipt = self._apply_vlg_environment_observation(
                observation
            )
            require_environment_replay_match(original_receipt, replay_receipt)
            return snapshot, replay_receipt
        finally:
            if self._vlg_environment_active:
                self._clear_vlg_environment()
                self._vlg_environment_active = False

    def _set_commanded_state(self, joint_names: Sequence[str], positions: Sequence[float], source: str) -> None:
        # 只有 Unity 同步或 executor 验收后的状态才应写入；source 用于故障追溯。
        self._wait_client(self._set_state, '/robot_set_commanded_state')
        request = SetCommandedState.Request()
        request.joint_names = list(joint_names)
        request.positions = [float(value) for value in positions]
        request.source = source
        response = self._wait_future(
            self._set_state.call_async(request),
            float(self.get_parameter('service_timeout_sec').value),
        )
        if response is None or not response.success:
            raise RuntimeError(response.message if response else 'CommandedState update returned no response')

    def _invalidate_commanded_state(self, source: str) -> None:
        # 这是 best-effort 清理函数，失败只记录；不能用失效服务的二次错误覆盖主故障。
        try:
            self._wait_client(self._invalidate_state, '/robot_invalidate_commanded_state', 2.0)
            request = InvalidateCommandedState.Request()
            request.source = source
            self._wait_future(self._invalidate_state.call_async(request), 3.0)
        except Exception as exc:
            self.get_logger().error(f'Could not invalidate CommandedState: {exc}')

    @staticmethod
    def _validate_robot_status(status: dict) -> None:
        if status.get('ready') is not True:
            raise RuntimeError('Unity robot is not ready')
        if status.get('moving') is True:
            raise RuntimeError('Unity robot is moving')
        if status.get('error') is True:
            raise RuntimeError(
                'Unity robot error: ' + str(status.get('error_message') or status.get('error_code'))
            )

    @staticmethod
    def _validate_vlg_unity_execution_runtime(info: dict) -> None:
        '''Reject hardware and older Unity servers before VLG side effects.'''

        expected = {
            'protocol_version': '1.0',
            'robot_type': 'UR3_Unity',
            'command_unit': 'rad',
            'runtime_environment': 'unity_editor_simulation',
            'frozen_grasp_association_service': 'execution/associate_frozen_grasp',
            'frozen_grasp_association_geometry_source': ASSOCIATION_GEOMETRY_SOURCE,
            'frozen_grasp_association_policy': ASSOCIATION_POLICY,
            'execution_scene_monitor_begin_service': 'execution/begin_scene_monitor',
            'execution_scene_monitor_check_service': 'execution/check_scene_monitor',
            'execution_scene_monitor_end_service': 'execution/end_scene_monitor',
            'execution_scene_monitor_trigger': (
                'unity_main_thread_update_every_rendered_frame_sticky'
            ),
            'execution_scene_monitor_tracking_scope': MONITOR_TRACKING_SCOPE,
            'execution_scene_monitor_attached_motion_policy': ATTACHED_MOTION_POLICY,
            'execution_target_excluded_occupancy_policy': (
                EXECUTION_OCCUPANCY_TARGET_POLICY
            ),
        }
        if not isinstance(info, dict):
            raise RuntimeError('Unity robot/get_info returned a non-object payload')
        for field, value in expected.items():
            if info.get(field) != value:
                raise RuntimeError(
                    f'VLG execution runtime mismatch for {field}: expected {value!r}'
                )
        if (
            info.get('frozen_grasp_association_available') is not True
            or info.get('execution_scene_monitor_available') is not True
            or info.get('execution_scene_monitor_continuous_sticky') is not True
            or info.get('execution_scene_motion_interlock_available') is not True
        ):
            raise RuntimeError(
                'Unity VLG association/continuous scene monitor interlock is not available'
            )
        try:
            monitor_ttl = float(info['execution_scene_monitor_ttl_sec'])
            maximum_gap = float(
                info['execution_scene_monitor_max_internal_audit_gap_sec']
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError('Unity execution monitor timing profile is invalid') from exc
        if (
            not math.isfinite(monitor_ttl)
            or abs(monitor_ttl - MONITOR_TTL_SEC) > 1.0e-6
            or not math.isfinite(maximum_gap)
            or abs(maximum_gap - MAXIMUM_ALLOWED_MONITOR_GAP_SEC) > 1.0e-9
        ):
            raise RuntimeError('Unity execution monitor timing profile changed')

    @staticmethod
    def _validate_joint_state(state: dict) -> tuple:
        names = list(state.get('joint_names', []))
        positions = [float(value) for value in state.get('position_rad', [])]
        if not names or len(names) != len(positions) or len(set(names)) != len(names):
            raise RuntimeError('Unity returned an invalid joint state')
        if not all(math.isfinite(value) for value in positions):
            raise RuntimeError('Unity joint state contains a non-finite value')
        return names, positions

    @staticmethod
    def _validate_vlg_tool_contract(status: dict) -> str:
        # Static axes are distinct from the retained session calibration.
        try:
            return validate_planning_status(status)
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc

    def _feedback_prepare(self, goal_handle, stage: str, progress: float) -> None:
        self._active_prepare_stage = str(stage)
        feedback = PrepareGrasp.Feedback()
        feedback.stage = stage
        feedback.progress = float(max(0.0, min(1.0, progress)))
        goal_handle.publish_feedback(feedback)

    def _feedback_execute(self, goal_handle, stage: str, progress: float) -> None:
        feedback = ExecutePreparedGrasp.Feedback()
        feedback.stage = stage
        feedback.progress = float(max(0.0, min(1.0, progress)))
        goal_handle.publish_feedback(feedback)

    def _feedback_preflight(self, goal_handle, stage: str, progress: float) -> None:
        feedback = PreflightPreparedGrasp.Feedback()
        feedback.stage = stage
        feedback.progress = float(max(0.0, min(1.0, progress)))
        goal_handle.publish_feedback(feedback)

    def _feedback_tool0_calibration(
        self, goal_handle, stage: str, progress: float
    ) -> None:
        feedback = InspectTool0Calibration.Feedback()
        feedback.stage = stage
        feedback.progress = float(max(0.0, min(1.0, progress)))
        goal_handle.publish_feedback(feedback)

    def _query_tool0_fk(self, observation) -> tuple:
        '''Return MoveIt FK pose for one exact Unity-measured joint state.'''

        timeout = float(self.get_parameter('service_timeout_sec').value)
        self._wait_client(self._compute_fk, '/compute_fk', timeout)
        request = GetPositionFK.Request()
        request.header.frame_id = 'base_link'
        request.header.stamp = self.get_clock().now().to_msg()
        request.fk_link_names = ['tool0']
        request.robot_state.joint_state.header = request.header
        request.robot_state.joint_state.name = list(observation.joint_names)
        request.robot_state.joint_state.position = list(observation.joint_positions)
        response = self._wait_future(self._compute_fk.call_async(request), timeout)
        if response is None or response.error_code.val != MoveItErrorCodes.SUCCESS:
            code = response.error_code.val if response is not None else 'no-response'
            raise RuntimeError(f'MoveIt /compute_fk failed: {code}')
        if len(response.fk_link_names) != 1 or len(response.pose_stamped) != 1:
            raise RuntimeError('MoveIt /compute_fk returned an invalid result count')
        if response.fk_link_names[0] != 'tool0':
            raise RuntimeError('MoveIt /compute_fk returned the wrong link')
        pose = response.pose_stamped[0]
        if pose.header.frame_id not in ('', 'base_link'):
            raise RuntimeError('MoveIt /compute_fk returned the wrong reference frame')
        return (
            (pose.pose.position.x, pose.pose.position.y, pose.pose.position.z),
            (
                pose.pose.orientation.x,
                pose.pose.orientation.y,
                pose.pose.orientation.z,
                pose.pose.orientation.w,
            ),
        )

    def _capture_tool0_fk_pair(self) -> tuple:
        payload = self._robot_call(
            'calibration/sample_tool0', {'schema_version': 1}
        )
        observation = validate_tool0_observation(payload)
        fk_position, fk_quaternion = self._query_tool0_fk(observation)
        return observation, fk_position, fk_quaternion

    def _runtime_tool0_calibration_is_live(self) -> bool:
        '''Recheck a finalized calibration against this Unity Play session.'''

        if not self._tool0_runtime_calibration_id:
            return False
        observation, fk_position, fk_quaternion = self._capture_tool0_fk_pair()
        if observation.runtime_session_id != self._tool0_runtime_session_id:
            self._tool0_runtime_calibration_id = ''
            self._tool0_runtime_session_id = ''
            raise RuntimeError(
                'Unity Play session changed; runtime tool0 calibration is invalid'
            )
        position_error, orientation_error = tool0_pose_error(
            observation.tool_position,
            observation.tool_rotation,
            fk_position,
            fk_quaternion,
        )
        if (
            position_error
            > float(self.get_parameter('tool0_position_tolerance_m').value)
            or orientation_error
            > float(self.get_parameter('tool0_orientation_tolerance_deg').value)
        ):
            self._tool0_runtime_calibration_id = ''
            self._tool0_runtime_session_id = ''
            raise RuntimeError(
                'Runtime tool0 calibration no longer matches current MoveIt FK'
            )
        return True

    @staticmethod
    def _check_cancel(goal_handle) -> None:
        if goal_handle.is_cancel_requested:
            raise OperationCanceled('Operation canceled by the caller')

    def _make_pose(self, position: Sequence[float], quaternion: Sequence[float]) -> PoseStamped:
        pose = PoseStamped()
        pose.header.frame_id = 'base_link'
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = (
            float(position[0]), float(position[1]), float(position[2])
        )
        (
            pose.pose.orientation.x,
            pose.pose.orientation.y,
            pose.pose.orientation.z,
            pose.pose.orientation.w,
        ) = (float(value) for value in quaternion)
        return pose

    def _plan(
        self,
        target_pose: PoseStamped,
        start_names: Sequence[str],
        start_positions: Sequence[float],
        cartesian: bool,
    ):
        # 每一段都显式传起点。预抓取用 OMPL；下降/抬升用 Cartesian，并要求配置的
        # eef_step、minimum fraction 和碰撞检查。
        timeout = float(self.get_parameter('planning_time_sec').value)
        self._wait_client(self._planner, '/robot_plan_motion')
        request = PlanMotion.Request()
        request.target_pose = target_pose
        request.use_joint_target = False
        request.start_joint_names = list(start_names)
        request.start_joint_positions = [float(value) for value in start_positions]
        request.planning_time = timeout
        request.velocity_scaling = float(self.get_parameter('velocity_scaling').value)
        request.acceleration_scaling = float(self.get_parameter('acceleration_scaling').value)
        request.planning_mode = (
            PlanMotion.Request.PLANNING_MODE_CARTESIAN
            if cartesian else PlanMotion.Request.PLANNING_MODE_OMPL
        )
        request.cartesian_eef_step = float(self.get_parameter('cartesian_eef_step_m').value)
        request.cartesian_jump_threshold = 0.0
        request.cartesian_min_fraction = float(self.get_parameter('cartesian_min_fraction').value)
        request.cartesian_avoid_collisions = True
        return self._submit_plan_request(request, timeout)

    def _plan_joint_target(
        self,
        target_names: Sequence[str],
        target_positions: Sequence[float],
        start_names: Sequence[str],
        start_positions: Sequence[float],
    ):
        '''Plan to one previously frozen IK endpoint without solving IK again.'''

        timeout = float(self.get_parameter('planning_time_sec').value)
        self._wait_client(self._planner, '/robot_plan_motion')
        request = PlanMotion.Request()
        request.use_joint_target = True
        request.target_joint_names = list(target_names)
        request.target_joint_positions = [float(value) for value in target_positions]
        request.start_joint_names = list(start_names)
        request.start_joint_positions = [float(value) for value in start_positions]
        request.planning_time = timeout
        request.velocity_scaling = float(self.get_parameter('velocity_scaling').value)
        request.acceleration_scaling = float(
            self.get_parameter('acceleration_scaling').value
        )
        request.planning_mode = PlanMotion.Request.PLANNING_MODE_OMPL
        request.cartesian_eef_step = float(
            self.get_parameter('cartesian_eef_step_m').value
        )
        request.cartesian_jump_threshold = 0.0
        request.cartesian_min_fraction = float(
            self.get_parameter('cartesian_min_fraction').value
        )
        request.cartesian_avoid_collisions = True
        return self._submit_plan_request(request, timeout)

    def _submit_plan_request(self, request, timeout: float):
        '''Submit one PlanMotion request while proving the VLG map is unchanged.'''

        expected_snapshot = (
            self._vlg_octomap_snapshot
            if getattr(self, '_vlg_environment_active', False)
            else None
        )
        if expected_snapshot is not None:
            self._require_vlg_octomap_snapshot(expected_snapshot)
        response = self._wait_future(self._planner.call_async(request), timeout + 10.0)
        if expected_snapshot is not None:
            # 失败响应也先核对场景；串帧不能被误当成候选不可行后继续降 rank。
            self._require_vlg_octomap_snapshot(expected_snapshot)
        if response is None:
            raise PlanningContractError('MoveIt returned no response')
        if not response.success:
            # MoveIt 正常完成请求后对某个目标给出的不可行结论可以用于候选筛选；
            # 连接、等待和 Future 异常不会在这里被吞掉，会终止整个 Prepare。
            raise CandidatePlanInfeasible(
                f'{response.message} (moveit_error_code={response.moveit_error_code})'
            )
        if not response.trajectory.points:
            raise PlanningContractError('MoveIt reported success with an empty trajectory')
        return response

    @staticmethod
    def _trajectory_endpoint(trajectory) -> tuple:
        if not trajectory.joint_names or not trajectory.points:
            raise RuntimeError('Trajectory has no endpoint')
        return list(trajectory.joint_names), list(trajectory.points[-1].positions)

    @staticmethod
    def _trajectory_duration(trajectory) -> float:
        if not trajectory.points:
            return 0.0
        stamp = trajectory.points[-1].time_from_start
        return float(stamp.sec) + float(stamp.nanosec) * 1.0e-9

    @staticmethod
    def _maximum_plan_delta(start_names, start_positions, trajectories) -> float:
        # 同时限制“相对最初 Unity 起点的总偏移”和跨三段连续轨迹的相邻点跳变。
        # 取两者最大值既保留 v1.3 的总运动边界，也不会漏掉从起点两侧瞬间跳转。
        reference = dict(zip(start_names, (float(value) for value in start_positions)))
        if not reference or len(reference) != len(start_names):
            raise RuntimeError('Planning start joint names must be non-empty and unique')
        previous = dict(reference)
        maximum = 0.0
        for trajectory in trajectories:
            if set(trajectory.joint_names) != set(reference):
                raise RuntimeError('MoveIt trajectory joint set does not match the planning start')
            for point in trajectory.points:
                if len(point.positions) != len(trajectory.joint_names):
                    raise RuntimeError('MoveIt trajectory point size mismatch')
                current = {
                    name: float(value)
                    for name, value in zip(trajectory.joint_names, point.positions)
                }
                if not all(math.isfinite(value) for value in current.values()):
                    raise RuntimeError('MoveIt trajectory contains a non-finite joint value')
                maximum = max(
                    maximum,
                    *(abs(current[name] - reference[name]) for name in reference),
                    *(abs(current[name] - previous[name]) for name in reference),
                )
                previous = current
        return maximum

    def _save_debug_image(self, infer_result: dict, plan_id: str) -> str:
        # overlay 只落盘供人工确认，不参与后续计算；文件名绑定 plan_id。
        encoded = infer_result.get('overlay_jpeg_base64', '')
        if not encoded:
            return ''
        directory = Path(str(self.get_parameter('debug_directory').value)).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f'{plan_id}.jpg'
        path.write_bytes(base64.b64decode(encoded, validate=True))
        return str(path)

    def _populate_prepare_result(self, result, prepared: PreparedPlan) -> None:
        result.success = True
        result.message = (
            'Plan prepared only; no motion command was sent to Unity'
            if prepared.execution_ready
            else prepared.execution_block_reason
        )
        result.plan_id = prepared.plan_id
        result.perception_backend = prepared.backend
        result.execution_ready = prepared.execution_ready
        result.execution_block_reason = prepared.execution_block_reason
        result.execution_scene_contract_sha256 = (
            prepared.execution_scene_contract_sha256
        )
        result.execution_monitor_id = prepared.execution_monitor_id
        result.tool0_runtime_calibration_id = prepared.tool0_runtime_calibration_id
        result.sensor_frame_id = prepared.frame_id
        result.scene_revision = int(prepared.scene_revision)
        result.candidate_id = prepared.candidate_id
        result.gripper_width_m = float(prepared.gripper_width_m)
        result.has_image_plane_candidate = prepared.has_image_plane_candidate
        result.environment_id = prepared.environment_id
        result.environment_cloud_sha256 = prepared.environment_cloud_sha256
        result.environment_voxel_count = int(prepared.environment_voxel_count)
        result.environment_observation_applied = prepared.environment_observation_applied
        result.environment_filtered_cloud_sha256 = (
            prepared.environment_filtered_cloud_sha256
        )
        result.environment_filtered_content_sha256 = (
            prepared.environment_filtered_content_sha256
        )
        result.environment_filtered_point_count = int(
            prepared.environment_filtered_point_count
        )
        result.environment_filtered_serialized_bytes = int(
            prepared.environment_filtered_serialized_bytes
        )
        result.environment_receipt_sha256 = prepared.environment_receipt_sha256
        result.environment_receipt_verified = prepared.environment_receipt_verified
        result.environment_octomap_sha256 = prepared.environment_octomap_sha256
        result.environment_octomap_serialized_bytes = int(
            prepared.environment_octomap_serialized_bytes
        )
        result.environment_snapshot_verified = prepared.environment_snapshot_verified
        result.scene_lease_id = prepared.scene_lease_id
        result.scene_lease_receipt_sha256 = prepared.scene_lease_receipt_sha256
        result.scene_fingerprint_sha256 = prepared.scene_fingerprint_sha256
        result.scene_tracked_collision_geometry_count = int(
            prepared.scene_tracked_collision_geometry_count
        )
        result.scene_change_tracking_scope = prepared.scene_change_tracking_scope
        result.scene_occupancy_scope = prepared.scene_occupancy_scope
        result.scene_observation_lease_verified = (
            prepared.scene_observation_lease_verified
        )
        result.full_scene_change_tracking_ok = prepared.full_scene_change_tracking_ok
        result.full_scene_occupancy_coverage_ok = (
            prepared.full_scene_occupancy_coverage_ok
        )
        result.scene_occupancy_snapshot_id = prepared.scene_occupancy_snapshot_id
        result.scene_occupancy_receipt_sha256 = (
            prepared.scene_occupancy_receipt_sha256
        )
        result.scene_occupancy_data_sha256 = prepared.scene_occupancy_data_sha256
        result.scene_occupancy_profile_id = prepared.scene_occupancy_profile_id
        result.scene_occupancy_occupied_voxel_count = int(
            prepared.scene_occupancy_occupied_voxel_count
        )
        result.scene_occupancy_total_voxel_count = int(
            prepared.scene_occupancy_total_voxel_count
        )
        result.scene_occupancy_snapshot_verified = (
            prepared.scene_occupancy_snapshot_verified
        )
        result.scene_occupancy_declared_volume_complete = (
            prepared.scene_occupancy_declared_volume_complete
        )
        result.predicted_target_exclusion_id = (
            prepared.predicted_target_exclusion_id
        )
        result.predicted_target_exclusion_profile_id = (
            prepared.predicted_target_exclusion_profile_id
        )
        result.predicted_target_surface_sha256 = (
            prepared.predicted_target_surface_sha256
        )
        result.predicted_target_exclusion_receipt_sha256 = (
            prepared.predicted_target_exclusion_receipt_sha256
        )
        result.predicted_target_excluded_data_sha256 = (
            prepared.predicted_target_excluded_data_sha256
        )
        result.predicted_target_retained_data_sha256 = (
            prepared.predicted_target_retained_data_sha256
        )
        result.predicted_target_surface_point_count = int(
            prepared.predicted_target_surface_point_count
        )
        result.predicted_target_seed_voxel_count = int(
            prepared.predicted_target_seed_voxel_count
        )
        result.predicted_target_excluded_voxel_count = int(
            prepared.predicted_target_excluded_voxel_count
        )
        result.predicted_target_retained_voxel_count = int(
            prepared.predicted_target_retained_voxel_count
        )
        result.predicted_target_exclusion_verified = (
            prepared.predicted_target_exclusion_verified
        )
        result.full_object_exclusion_coverage_ok = (
            prepared.full_object_exclusion_coverage_ok
        )
        result.planning_occupancy_environment_id = (
            prepared.planning_occupancy_environment_id
        )
        result.planning_occupancy_receipt_sha256 = (
            prepared.planning_occupancy_receipt_sha256
        )
        result.planning_occupancy_octomap_sha256 = (
            prepared.planning_occupancy_octomap_sha256
        )
        result.planning_occupancy_octomap_serialized_bytes = int(
            prepared.planning_occupancy_octomap_serialized_bytes
        )
        result.planning_occupancy_applied = prepared.planning_occupancy_applied
        result.frozen_trajectory_sweep_sha256 = (
            prepared.frozen_trajectory_sweep_sha256
        )
        result.frozen_trajectory_sweep_sample_count = int(
            prepared.frozen_trajectory_sweep_sample_count
        )
        result.frozen_trajectory_sweep_max_joint_step_rad = float(
            prepared.frozen_trajectory_sweep_max_joint_step_rad
        )
        result.frozen_trajectory_sweep_verified = (
            prepared.frozen_trajectory_sweep_verified
        )
        result.execution_scene_coverage_ok = (
            prepared.execution_scene_coverage_ok
        )
        result.scene_collision_sync_ok = prepared.scene_collision_sync_ok
        result.tool_axis_calibration_id = prepared.tool_axis_calibration_id
        result.tool0_calibration_ok = prepared.tool0_calibration_ok
        result.object_handle = prepared.object_handle
        result.candidate_quality = float(
            prepared.candidate.get('quality', prepared.candidate.get('model_score', 0.0))
        )
        result.candidate_rank = int(prepared.candidate.get('rank', 0))
        result.candidate_u = float(prepared.candidate.get('center_u', 0.0))
        result.candidate_v = float(prepared.candidate.get('center_v', 0.0))
        result.candidate_width_px = float(prepared.candidate.get('width_px', 0.0))
        result.candidate_angle_rad = float(prepared.candidate.get('angle_rad', 0.0))
        result.contact_pose = copy.deepcopy(prepared.contact_pose)
        result.pregrasp_pose = copy.deepcopy(prepared.pregrasp_pose)
        result.lift_pose = copy.deepcopy(prepared.lift_pose)
        result.pregrasp_trajectory = copy.deepcopy(prepared.pregrasp_trajectory)
        result.descend_trajectory = copy.deepcopy(prepared.descend_trajectory)
        result.lift_trajectory = copy.deepcopy(prepared.lift_trajectory)
        result.pregrasp_duration_sec = self._trajectory_duration(prepared.pregrasp_trajectory)
        result.descend_duration_sec = self._trajectory_duration(prepared.descend_trajectory)
        result.lift_duration_sec = self._trajectory_duration(prepared.lift_trajectory)
        result.max_joint_delta = prepared.max_joint_delta
        result.debug_image_path = prepared.debug_image_path

    def _plan_vlg_candidate(
        self,
        goal_handle,
        candidate: dict,
        base_from_optical: Sequence[float],
        joint_names: Sequence[str],
        joint_positions: Sequence[float],
        tool_offset: Sequence[float],
        *,
        emit_feedback: bool = True,
    ):
        '''完整规划同一 VLG 候选的两个平行夹爪对称分支。'''
        width_m = float(candidate['gripper_width_m'])
        maximum_width = float(self.get_parameter('max_grasp_width_m').value)
        try:
            require_wsg_width(width_m, maximum_width)
        except ValueError as exc:
            raise VlgCandidateRejected(str(exc)) from exc
        workspace_min = list(self.get_parameter('vlg_workspace_min_xyz_m').value)
        workspace_max = list(self.get_parameter('vlg_workspace_max_xyz_m').value)
        center_optical = candidate['grasp_center_xyz_m']
        rotation_optical = candidate['rotation_matrix_row_major']
        branch_plans = []
        branch_errors = []
        limit = float(self.get_parameter('max_plan_joint_delta_rad').value)
        clearance = float(self.get_parameter('pregrasp_clearance_m').value)
        lift_distance = float(self.get_parameter('lift_distance_m').value)

        # closing/binormal 同时翻转是同一抓取绕 approach 的 180° 对称姿态。
        for symmetric in (False, True):
            label = 'identity' if not symmetric else 'closing-binormal-flipped'
            try:
                self._check_cancel(goal_handle)
                center_base, approach, _closing, _binormal, orientation = vlg_grasp_in_base(
                    base_from_optical,
                    center_optical,
                    rotation_optical,
                    symmetric=symmetric,
                )
                pad_center = vlg_pad_center_for_grasp(
                    center_base, approach, candidate['gripper_depth_m']
                )
                pregrasp_center = shifted(pad_center, approach, -clearance)
                lift_center = shifted(pad_center, (0.0, 0.0, 1.0), lift_distance)
                require_point_in_workspace(center_base, workspace_min, workspace_max, 'grasp center')
                require_point_in_workspace(pad_center, workspace_min, workspace_max, 'physical pad center')
                require_point_in_workspace(
                    pregrasp_center, workspace_min, workspace_max, 'pregrasp center'
                )
                require_point_in_workspace(lift_center, workspace_min, workspace_max, 'lift center')

                tool_contact = tool_origin_for_contact(pad_center, orientation, tool_offset)
                tool_pregrasp = tool_origin_for_contact(pregrasp_center, orientation, tool_offset)
                tool_lift = tool_origin_for_contact(lift_center, orientation, tool_offset)
                require_point_in_workspace(tool_contact, workspace_min, workspace_max, 'contact tool0')
                require_point_in_workspace(tool_pregrasp, workspace_min, workspace_max, 'pregrasp tool0')
                require_point_in_workspace(tool_lift, workspace_min, workspace_max, 'lift tool0')
                contact_pose = self._make_pose(tool_contact, orientation)
                pregrasp_pose = self._make_pose(tool_pregrasp, orientation)
                lift_pose = self._make_pose(tool_lift, orientation)

                # Keep the transformed geometry observable without adding any
                # Unity object identity or ground truth.  This makes a genuine
                # IK failure distinguishable from a frame/axis mapping error.
                self.get_logger().info(
                    'VLG candidate geometry '
                    f"rank={int(candidate['rank'])} branch={label} "
                    f'center_base={list(center_base)} approach_base={list(approach)} '
                    f'pad_center_base={pad_center} depth_m={float(candidate["gripper_depth_m"]):.6f} '
                    f'pregrasp_tool0={list(tool_pregrasp)} '
                    f'orientation_xyzw={list(orientation)}'
                )

                if emit_feedback:
                    self._feedback_prepare(goal_handle, 'PLAN_PREGRASP_OMPL', 0.58)
                pregrasp_plan = self._plan(
                    pregrasp_pose, joint_names, joint_positions, cartesian=False
                )
                descend_names, descend_positions = self._trajectory_endpoint(
                    pregrasp_plan.trajectory
                )
                if emit_feedback:
                    self._feedback_prepare(goal_handle, 'PLAN_DESCEND_CARTESIAN', 0.72)
                descend_plan = self._plan(
                    contact_pose, descend_names, descend_positions, cartesian=True
                )
                lift_names, lift_positions = self._trajectory_endpoint(
                    descend_plan.trajectory
                )
                if emit_feedback:
                    self._feedback_prepare(goal_handle, 'PLAN_LIFT_CARTESIAN', 0.84)
                lift_plan = self._plan(
                    lift_pose, lift_names, lift_positions, cartesian=True
                )
                maximum_delta = self._maximum_plan_delta(
                    joint_names,
                    joint_positions,
                    [pregrasp_plan.trajectory, descend_plan.trajectory, lift_plan.trajectory],
                )
                if maximum_delta > limit:
                    raise VlgCandidateRejected(
                        f'planned joint delta {maximum_delta:.6f} rad exceeds '
                        f'safety limit {limit:.6f} rad'
                    )
                total_duration = sum(
                    self._trajectory_duration(plan.trajectory)
                    for plan in (pregrasp_plan, descend_plan, lift_plan)
                )
                branch_plans.append((
                    maximum_delta,
                    total_duration,
                    symmetric,
                    contact_pose,
                    pregrasp_pose,
                    lift_pose,
                    pregrasp_plan,
                    descend_plan,
                    lift_plan,
                ))
            except (CandidatePlanInfeasible, VlgCandidateRejected, ValueError) as exc:
                branch_errors.append(f'{label}: {exc}')
        if not branch_plans:
            raise VlgCandidateRejected(
                'no feasible symmetric branch: ' + '; '.join(branch_errors)
            )
        branch_plans.sort(key=lambda item: (item[0], item[1], item[2]))
        return branch_plans[0]

    def _replan_frozen_vlg_branch(
        self,
        goal_handle,
        frozen_branch,
        joint_names: Sequence[str],
        joint_positions: Sequence[float],
    ):
        '''Replan one frozen candidate branch without selecting a new IK solution.

        The provisional plan has already selected the model rank, gripper
        symmetry and pregrasp IK endpoint. Full-collider occupancy is allowed
        only to accept or reject that exact branch; it cannot make the system
        switch candidate, symmetry or IK family.
        '''

        (
            _old_maximum_delta,
            _old_total_duration,
            symmetric,
            contact_pose,
            pregrasp_pose,
            lift_pose,
            frozen_pregrasp,
            _frozen_descend,
            _frozen_lift,
        ) = frozen_branch
        self._check_cancel(goal_handle)
        target_names, target_positions = self._trajectory_endpoint(
            frozen_pregrasp.trajectory
        )
        pregrasp_plan = self._plan_joint_target(
            target_names,
            target_positions,
            joint_names,
            joint_positions,
        )
        descend_names, descend_positions = self._trajectory_endpoint(
            pregrasp_plan.trajectory
        )
        descend_plan = self._plan(
            contact_pose,
            descend_names,
            descend_positions,
            cartesian=True,
        )
        lift_names, lift_positions = self._trajectory_endpoint(
            descend_plan.trajectory
        )
        lift_plan = self._plan(
            lift_pose,
            lift_names,
            lift_positions,
            cartesian=True,
        )
        trajectories = (
            pregrasp_plan.trajectory,
            descend_plan.trajectory,
            lift_plan.trajectory,
        )
        maximum_delta = self._maximum_plan_delta(
            joint_names,
            joint_positions,
            trajectories,
        )
        limit = float(self.get_parameter('max_plan_joint_delta_rad').value)
        if maximum_delta > limit:
            raise VlgCandidateRejected(
                f'replanned joint delta {maximum_delta:.6f} rad exceeds '
                f'safety limit {limit:.6f} rad'
            )
        total_duration = sum(
            self._trajectory_duration(trajectory)
            for trajectory in trajectories
        )
        return (
            maximum_delta,
            total_duration,
            symmetric,
            contact_pose,
            pregrasp_pose,
            lift_pose,
            pregrasp_plan,
            descend_plan,
            lift_plan,
        )

    def _abandon_unarmed_execution_monitor(
        self,
        monitor_lease,
        association,
    ) -> None:
        '''Best-effort cleanup for a monitor that never became executable.

        This path is used only while Prepare is still read-only.  Failure to
        close the lease is logged, not hidden; Unity will also expire the
        unarmed monitor after its fixed TTL.  No stop or motion command is
        appropriate because the monitor has not authorized motion.
        '''

        try:
            self._robot_call(
                'execution/end_scene_monitor',
                {
                    'schema_version': 1,
                    'runtime_session_id': association.runtime_session_id,
                    'monitor_id': monitor_lease.monitor_id,
                    'monitor_receipt_sha256': monitor_lease.begin_receipt_sha256,
                    'final_sequence': 1,
                    'previous_check_receipt_sha256': (
                        monitor_lease.begin_receipt_sha256
                    ),
                    'phase': 'approach',
                },
                timeout=2.0,
            )
        except Exception as cleanup_error:
            self.get_logger().warning(
                'Could not close an unarmed VLG execution monitor after '
                f'Prepare failed: {cleanup_error}'
            )

    def _build_vlg_execution_artifacts(
        self,
        goal_handle,
        *,
        plan_id: str,
        selected: dict,
        frozen_branch: tuple,
        handoff,
        scene_lease: SceneObservationLease,
        source_occupancy: SceneOccupancySnapshot,
        source_observation: EnvironmentObservation,
        joint_names: Sequence[str],
        joint_positions: Sequence[float],
        tool_axis_calibration_id: str,
    ) -> VlgExecutionArtifacts:
        '''Create execution evidence after rank, symmetry and IK are frozen.

        Unity sees only anonymous frozen grasp geometry.  Its association and
        target exclusion cannot feed back into model ranking, symmetry choice
        or IK-family selection.  Any failure aborts this Prepare outright.
        '''

        if not self._tool0_runtime_calibration_id or not self._tool0_runtime_session_id:
            raise PlanningContractError(
                'Live tool0 calibration IDs are required for an execution contract'
            )
        runtime_info = self._robot_call('robot/get_info', {})
        self._validate_vlg_unity_execution_runtime(runtime_info)

        symmetric = bool(frozen_branch[2])
        center_base, approach_base, closing_base, _binormal, _quaternion = (
            vlg_grasp_in_base(
                handoff.base_from_optical,
                selected['grasp_center_xyz_m'],
                selected['rotation_matrix_row_major'],
                symmetric=symmetric,
            )
        )
        association_request = make_associate_frozen_grasp_request(
            runtime_session_id=self._tool0_runtime_session_id,
            scene_lease=scene_lease,
            source_occupancy=source_occupancy,
            candidate_id=str(selected['candidate_id']),
            grasp_center_base_m=center_base,
            approach_base=approach_base,
            closing_base=closing_base,
            gripper_width_m=float(selected['gripper_width_m']),
            candidate_frozen=True,
        )
        self._feedback_prepare(goal_handle, 'ASSOCIATE_FROZEN_GRASP', 0.989)
        association_response = self._robot_call(
            'execution/associate_frozen_grasp', association_request
        )
        association = validate_association_exchange(
            association_request,
            association_response,
            plan_id=plan_id,
            candidate_frozen=True,
        )

        self._feedback_prepare(goal_handle, 'BEGIN_EXECUTION_SCENE_MONITOR', 0.991)
        begin_request = make_begin_monitor_request(association)
        begin_response = self._robot_call(
            'execution/begin_scene_monitor', begin_request
        )
        monitor_lease, target_excluded_occupancy = (
            validate_begin_monitor_exchange(
                begin_request,
                begin_response,
                association,
            )
        )
        try:
            # Unity's complete, target-excluded fixed grid replaces the earlier
            # single-view map.  The already frozen branch is the only branch
            # allowed to be replanned against it.
            planning_observation = execution_occupancy_observation(
                target_excluded_occupancy,
                source_observation,
            )
            self._feedback_prepare(
                goal_handle, 'APPLY_EXECUTION_TARGET_EXCLUDED_OCCUPANCY', 0.993
            )
            planning_snapshot, planning_receipt = (
                self._apply_vlg_environment_observation(planning_observation)
            )
            self._feedback_prepare(
                goal_handle, 'REPLAN_FROZEN_EXECUTION_BRANCH', 0.995
            )
            try:
                final_branch = self._replan_frozen_vlg_branch(
                    goal_handle,
                    frozen_branch,
                    joint_names,
                    joint_positions,
                )
            except (CandidatePlanInfeasible, VlgCandidateRejected) as exc:
                raise PlanningContractError(
                    'Frozen VLG branch is infeasible under Unity target-excluded '
                    f'execution occupancy: {exc}'
                ) from exc

            final_trajectories = tuple(
                plan.trajectory for plan in final_branch[6:9]
            )
            self._feedback_prepare(
                goal_handle, 'VALIDATE_EXECUTION_TRAJECTORY_SWEEP', 0.997
            )
            trajectory_sweep = self._validate_frozen_trajectory_sweep(
                goal_handle,
                joint_names,
                joint_positions,
                final_trajectories,
                planning_snapshot,
            )
            occupancy_binding = bind_execution_occupancy(
                target_excluded_occupancy,
                planning_environment_id=planning_observation.environment_id,
                planning_receipt_sha256=planning_receipt.sha256,
                planning_octomap_sha256=planning_snapshot.sha256,
                planning_octomap_serialized_bytes=(
                    planning_snapshot.serialized_tree_bytes
                ),
            )
            contract = build_execution_scene_contract(
                plan_id=plan_id,
                candidate_id=str(selected['candidate_id']),
                candidate_rank=int(selected['rank']),
                frame_id=handoff.frame_contract.frame_id,
                scene_revision=int(handoff.frame_contract.scene_revision),
                rgb_sha256=handoff.frame_contract.rgb_sha256,
                depth_sha256=handoff.frame_contract.depth_sha256,
                scene_lease_id=scene_lease.lease_id,
                scene_lease_receipt_sha256=scene_lease.receipt_sha256,
                scene_fingerprint_sha256=(
                    scene_lease.scene_fingerprint_sha256
                ),
                monitor_id=monitor_lease.monitor_id,
                monitor_begin_receipt_sha256=(
                    monitor_lease.begin_receipt_sha256
                ),
                association=association,
                occupancy=occupancy_binding,
                trajectory_sweep_sha256=trajectory_sweep.sha256,
                trajectory_sweep_sample_count=trajectory_sweep.sample_count,
                trajectory_sweep_max_joint_step_rad=(
                    trajectory_sweep.maximum_joint_step_rad
                ),
                tool_axis_calibration_id=tool_axis_calibration_id,
                tool0_runtime_calibration_id=(
                    self._tool0_runtime_calibration_id
                ),
                runtime_session_id=self._tool0_runtime_session_id,
                robot_start_joint_names=joint_names,
                robot_start_joint_positions_rad=joint_positions,
                maximum_monitor_gap_sec=MAXIMUM_ALLOWED_MONITOR_GAP_SEC,
            )
            guard = ExecutionSceneGuard(contract, monitor_lease)
            self._feedback_prepare(
                goal_handle, 'VERIFY_EXECUTION_SCENE_MONITOR', 0.999
            )
            self._check_vlg_execution_monitor(
                contract,
                guard,
                'approach',
                arm_motion=False,
            )
            return VlgExecutionArtifacts(
                plan_id=plan_id,
                branch=final_branch,
                association=association,
                monitor_lease=monitor_lease,
                target_excluded_occupancy=target_excluded_occupancy,
                planning_observation=planning_observation,
                planning_receipt=planning_receipt,
                planning_snapshot=planning_snapshot,
                trajectory_sweep=trajectory_sweep,
                contract=contract,
                guard=guard,
            )
        except Exception:
            self._abandon_unarmed_execution_monitor(
                monitor_lease,
                association,
            )
            raise

    def _prepare_vlg_plan(
        self,
        goal_handle,
        prompt: str,
        joint_names: Sequence[str],
        joint_positions: Sequence[float],
        tool_offset: Sequence[float],
        tool_axis_calibration_id: str,
        runtime_tool0_ok: bool = False,
    ) -> PreparedPlan:
        '''执行 RGB-D→VLG→候选规划，只返回明确不可执行的 Plan-only 结果。'''
        self._feedback_prepare(goal_handle, 'CHECK_VLG', 0.08)
        vlg_info = self.vlg.get_info(
            timeout=min(5.0, float(self.get_parameter('vlg_timeout_sec').value))
        )
        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'CAPTURE_RGBD', 0.10)
        capture_request = {
            'schema_version': 1,
            'width': 640,
            'height': 480,
            'jpeg_quality': 90,
        }
        capture = self._robot_call('perception/capture_rgbd', capture_request)
        handoff = validate_unity_handoff(capture, expected_width=640, expected_height=480)

        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'VLG_INFERENCE', 0.22)
        inference = self.vlg.infer(
            handoff.frame,
            prompt,
            profile_id=str(self.get_parameter('vlg_profile_id').value),
            top_k=int(self.get_parameter('vlg_top_k').value),
            request_seed=int(self.get_parameter('vlg_request_seed').value),
            return_debug=False,
            timeout=float(self.get_parameter('vlg_timeout_sec').value),
        )
        validate_info_infer_association(vlg_info, inference)
        if inference['status'] != 'ok':
            raise RuntimeError(f"VLG produced no plan candidate: {inference['status']}")
        candidates = ordered_vlg_candidates(inference['candidates'])
        if not candidates:
            raise RuntimeError('VLG returned status ok without candidates')
        for candidate in candidates:
            self.get_logger().info(
                'VLG model candidate '
                f"rank={candidate['rank']} id={candidate['candidate_id']} "
                f"score={float(candidate['model_score']):.8f} "
                f"width={float(candidate['gripper_width_m']):.6f} m "
                f"center_optical={candidate['grasp_center_xyz_m']}"
            )

        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'SYNC_ANONYMOUS_ENVIRONMENT', 0.34)
        # Set the cleanup flag before publishing so a partial updater failure
        # cannot leave an OctoMap behind for a later CROG request.
        self._vlg_environment_active = True
        observation = self._publish_vlg_environment(handoff, inference)

        selected = None
        selected_branch = None
        candidate_errors = []
        # 候选只能按模型 rank 前进；拒绝依据仅限宽度、通用工作区和 MoveIt 结果。
        for candidate in candidates:
            self._check_cancel(goal_handle)
            rank = int(candidate['rank'])
            self._feedback_prepare(goal_handle, f'PLAN_VLG_RANK_{rank}', 0.42)
            try:
                branch = self._plan_vlg_candidate(
                    goal_handle,
                    candidate,
                    handoff.base_from_optical,
                    joint_names,
                    joint_positions,
                    tool_offset,
                )
            except VlgCandidateRejected as exc:
                candidate_errors.append(f'rank {rank}: {exc}')
                self.get_logger().warning(
                    f"Rejected VLG model candidate rank={rank} "
                    f"id={candidate['candidate_id']}: {exc}"
                )
                continue
            # 第一个具有完整可行轨迹的模型候选立即冻结；后续候选不再检查。
            selected = candidate
            selected_branch = branch
            break
        if selected is None or selected_branch is None:
            raise RuntimeError('No feasible VLG candidate: ' + '; '.join(candidate_errors))

        self._feedback_prepare(goal_handle, 'VALIDATE_SENSOR_FRAME', 0.94)
        frame_request = {
            'schema_version': 1,
            'frame_id': handoff.frame_contract.frame_id,
            'scene_revision': handoff.frame_contract.scene_revision,
        }
        frame_response = self._robot_call('perception/validate_frame', frame_request)
        frame_validation = validate_frame_exchange(frame_request, frame_response)
        if not frame_validation.valid:
            # 候选已冻结；帧失效时整次 Prepare 失败，绝不回退到更低 rank。
            raise RuntimeError(
                f'VLG sensor frame is no longer valid: {frame_validation.reason}'
            )

        snapshot = self._vlg_octomap_snapshot
        receipt = self._vlg_environment_receipt
        if (
            snapshot is None
            or receipt is None
            or self._vlg_environment_id != observation.environment_id
            or receipt.environment_id != observation.environment_id
            or receipt.source_cloud_sha256 != observation.cloud_sha256
            or receipt.octomap_sha256 != snapshot.sha256
        ):
            raise PlanningContractError('VLG environment snapshot association was lost')
        self._require_vlg_octomap_snapshot(snapshot)

        # Acquire the short-lived Unity lease only after the candidate and all
        # three trajectories have been frozen. This maximizes the useful
        # preflight window and binds the plan to the exact RGB-D hashes used by
        # VLG. A failed lease is a hard Prepare failure; it never causes rank
        # fallback or recapture.
        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'BEGIN_SCENE_LEASE', 0.97)
        scene_lease = self._begin_scene_observation_lease(handoff)

        # The full-collider grid is captured only after model candidate and
        # provisional trajectories are frozen. It therefore cannot identify
        # or rerank the target. v1.11 may replan only this same candidate after
        # a bounded RefTR-mask-derived exclusion has been constructed.
        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'CAPTURE_SCENE_OCCUPANCY', 0.985)
        scene_occupancy = self._capture_scene_occupancy(scene_lease)

        self._check_cancel(goal_handle)
        self._feedback_prepare(goal_handle, 'DERIVE_PREDICTED_TARGET_EXCLUSION', 0.988)
        target_exclusion = derive_predicted_target_exclusion(
            scene_occupancy, observation
        )
        plan_id = uuid.uuid4().hex[:12]
        execution_artifacts = None
        if runtime_tool0_ok:
            # The execution-grade path is permitted only after an independent
            # tool0 motion calibration in this exact Unity Play session.  It
            # uses Unity's anonymous target association and complete collider
            # coverage; the RefTR-derived exclusion above remains audit-only.
            execution_artifacts = self._build_vlg_execution_artifacts(
                goal_handle,
                plan_id=plan_id,
                selected=selected,
                frozen_branch=selected_branch,
                handoff=handoff,
                scene_lease=scene_lease,
                source_occupancy=scene_occupancy,
                source_observation=observation,
                joint_names=joint_names,
                joint_positions=joint_positions,
                tool_axis_calibration_id=tool_axis_calibration_id,
            )
            selected_branch = execution_artifacts.branch
            planning_occupancy_observation = (
                execution_artifacts.planning_observation
            )
            planning_occupancy_receipt = execution_artifacts.planning_receipt
            planning_occupancy_snapshot = execution_artifacts.planning_snapshot
            frozen_sweep = execution_artifacts.trajectory_sweep
        else:
            # Historical Plan-only fallback.  It is useful before tool0
            # calibration but deliberately cannot prove complete target
            # separation or enable execution.
            planning_occupancy_observation = (
                target_exclusion.as_planning_observation(observation)
            )
            self._feedback_prepare(
                goal_handle, 'APPLY_TARGET_EXCLUDED_OCCUPANCY', 0.990
            )
            planning_occupancy_snapshot, planning_occupancy_receipt = (
                self._apply_vlg_environment_observation(
                    planning_occupancy_observation
                )
            )
            self._feedback_prepare(
                goal_handle, 'REPLAN_FROZEN_VLG_CANDIDATE', 0.993
            )
            try:
                selected_branch = self._replan_frozen_vlg_branch(
                    goal_handle,
                    selected_branch,
                    joint_names,
                    joint_positions,
                )
            except (CandidatePlanInfeasible, VlgCandidateRejected) as exc:
                raise PlanningContractError(
                    'Frozen VLG candidate is infeasible under target-excluded '
                    f'full-collider occupancy: {exc}'
                ) from exc

            replanned_trajectories = tuple(
                plan.trajectory for plan in selected_branch[6:9]
            )
            self._feedback_prepare(
                goal_handle, 'VALIDATE_FROZEN_TRAJECTORY_SWEEP', 0.996
            )
            frozen_sweep = self._validate_frozen_trajectory_sweep(
                goal_handle,
                joint_names,
                joint_positions,
                replanned_trajectories,
                planning_occupancy_snapshot,
            )

            # The Plan-only fallback uses the v1.15.1 45-second observation lease.
            self._feedback_prepare(goal_handle, 'REVALIDATE_SCENE_LEASE', 0.998)
            scene_validation = self._validate_scene_observation_lease(scene_lease)
            if not scene_validation.valid:
                raise PlanningContractError(
                    'Scene lease became invalid during target-excluded replan: '
                    f'{scene_validation.reason}'
                )

        # MoveIt must return to the historical empty-map baseline before the
        # cached plan is exposed to either backend.
        self._clear_vlg_environment()
        self._vlg_environment_active = False

        (
            maximum_delta,
            _total_duration,
            symmetric,
            contact_pose,
            pregrasp_pose,
            lift_pose,
            pregrasp_plan,
            descend_plan,
            lift_plan,
        ) = selected_branch
        execution_ready, block_reason = execution_policy(
            'vlg',
            scene_collision_sync_ok=execution_artifacts is not None,
            execution_scene_coverage_ok=execution_artifacts is not None,
            tool0_calibration_ok=runtime_tool0_ok,
            # The public Prepare callback applies the release configuration
            # immediately after this pure planning routine returns.
            controlled_unity_execution_enabled=False,
        )
        execution_label = (
            'controlled-unity-execution-ready'
            if execution_artifacts is not None
            else 'plan-only'
        )
        self.get_logger().info(
            f"Frozen VLG candidate rank={selected['rank']} id={selected['candidate_id']}; "
            f'symmetric={symmetric}; max joint delta={maximum_delta:.6f} rad; '
            f'environment_id={observation.environment_id}; '
            f'target_exclusion_id={target_exclusion.exclusion_id}; '
            f'planning_occupancy_octomap={planning_occupancy_snapshot.sha256}; '
            f'sweep={frozen_sweep.sha256}; {execution_label}'
        )
        return PreparedPlan(
            plan_id=plan_id,
            created_monotonic=time.monotonic(),
            backend='vlg',
            execution_ready=execution_ready,
            execution_block_reason=block_reason,
            prompt=prompt,
            frame_id=handoff.frame_contract.frame_id,
            scene_revision=handoff.frame_contract.scene_revision,
            candidate_id=str(selected['candidate_id']),
            gripper_width_m=float(selected['gripper_width_m']),
            has_image_plane_candidate=False,
            projection_request={},
            candidate=selected,
            object_handle=(
                execution_artifacts.association.object_handle
                if execution_artifacts is not None else ''
            ),
            evaluation_trial_id='',
            start_joint_names=list(joint_names),
            start_joint_positions=list(joint_positions),
            contact_pose=contact_pose,
            pregrasp_pose=pregrasp_pose,
            lift_pose=lift_pose,
            pregrasp_trajectory=pregrasp_plan.trajectory,
            descend_trajectory=descend_plan.trajectory,
            lift_trajectory=lift_plan.trajectory,
            max_joint_delta=maximum_delta,
            debug_image_path='',
            environment_id=observation.environment_id,
            environment_cloud_sha256=observation.cloud_sha256,
            environment_voxel_count=observation.occupied_voxel_count,
            environment_observation_applied=True,
            environment_filtered_cloud_sha256=receipt.filtered_cloud.cloud_sha256,
            environment_filtered_content_sha256=(
                receipt.filtered_cloud.content_sha256
            ),
            environment_filtered_point_count=receipt.filtered_cloud.point_count,
            environment_filtered_serialized_bytes=(
                receipt.filtered_cloud.serialized_data_bytes
            ),
            environment_receipt_sha256=receipt.sha256,
            environment_receipt_verified=True,
            environment_octomap_sha256=snapshot.sha256,
            environment_octomap_serialized_bytes=snapshot.serialized_tree_bytes,
            environment_snapshot_verified=True,
            scene_lease_id=scene_lease.lease_id,
            scene_lease_receipt_sha256=scene_lease.receipt_sha256,
            scene_fingerprint_sha256=scene_lease.scene_fingerprint_sha256,
            scene_tracked_collision_geometry_count=(
                scene_lease.tracked_collision_geometry_count
            ),
            scene_change_tracking_scope=scene_lease.change_tracking_scope,
            scene_occupancy_scope=scene_lease.occupancy_scope,
            scene_observation_lease_verified=True,
            full_scene_change_tracking_ok=scene_lease.scene_change_tracking_ok,
            full_scene_occupancy_coverage_ok=(execution_artifacts is not None),
            scene_occupancy_snapshot_id=scene_occupancy.snapshot_id,
            scene_occupancy_receipt_sha256=scene_occupancy.receipt_sha256,
            scene_occupancy_data_sha256=scene_occupancy.data_sha256,
            scene_occupancy_profile_id=scene_occupancy.profile_id,
            scene_occupancy_occupied_voxel_count=(
                scene_occupancy.occupied_voxel_count
            ),
            scene_occupancy_total_voxel_count=scene_occupancy.total_voxel_count,
            scene_occupancy_snapshot_verified=True,
            scene_occupancy_declared_volume_complete=(
                scene_occupancy.declared_volume_complete
            ),
            predicted_target_exclusion_id=target_exclusion.exclusion_id,
            predicted_target_exclusion_profile_id=target_exclusion.profile_id,
            predicted_target_surface_sha256=(
                target_exclusion.target_surface_sha256
            ),
            predicted_target_exclusion_receipt_sha256=(
                target_exclusion.receipt_sha256
            ),
            predicted_target_excluded_data_sha256=(
                target_exclusion.excluded_data_sha256
            ),
            predicted_target_retained_data_sha256=(
                target_exclusion.retained_data_sha256
            ),
            predicted_target_surface_point_count=(
                target_exclusion.in_grid_target_surface_point_count
            ),
            predicted_target_seed_voxel_count=target_exclusion.seed_voxel_count,
            predicted_target_excluded_voxel_count=(
                target_exclusion.excluded_voxel_count
            ),
            predicted_target_retained_voxel_count=(
                target_exclusion.retained_voxel_count
            ),
            predicted_target_exclusion_verified=True,
            full_object_exclusion_coverage_ok=(execution_artifacts is not None),
            planning_occupancy_environment_id=(
                planning_occupancy_observation.environment_id
            ),
            planning_occupancy_receipt_sha256=(
                planning_occupancy_receipt.sha256
            ),
            planning_occupancy_octomap_sha256=(
                planning_occupancy_snapshot.sha256
            ),
            planning_occupancy_octomap_serialized_bytes=(
                planning_occupancy_snapshot.serialized_tree_bytes
            ),
            planning_occupancy_applied=True,
            frozen_trajectory_sweep_sha256=frozen_sweep.sha256,
            frozen_trajectory_sweep_sample_count=frozen_sweep.sample_count,
            frozen_trajectory_sweep_max_joint_step_rad=(
                frozen_sweep.maximum_joint_step_rad
            ),
            frozen_trajectory_sweep_verified=True,
            execution_scene_coverage_ok=(execution_artifacts is not None),
            scene_collision_sync_ok=(execution_artifacts is not None),
            tool_axis_calibration_id=tool_axis_calibration_id,
            tool0_calibration_ok=runtime_tool0_ok,
            execution_scene_contract_sha256=(
                execution_artifacts.contract.sha256
                if execution_artifacts is not None else ''
            ),
            execution_monitor_id=(
                execution_artifacts.monitor_lease.monitor_id
                if execution_artifacts is not None else ''
            ),
            tool0_runtime_calibration_id=(
                self._tool0_runtime_calibration_id
                if execution_artifacts is not None else ''
            ),
            runtime_session_id=(
                self._tool0_runtime_session_id
                if execution_artifacts is not None else ''
            ),
            environment_observation=observation,
            environment_receipt=receipt,
            scene_observation_lease=scene_lease,
            scene_occupancy_snapshot=scene_occupancy,
            predicted_target_exclusion=target_exclusion,
            planning_occupancy_observation=planning_occupancy_observation,
            planning_occupancy_receipt=planning_occupancy_receipt,
            planning_occupancy_snapshot=planning_occupancy_snapshot,
            frozen_trajectory_sweep=frozen_sweep,
            execution_grasp_association=(
                execution_artifacts.association
                if execution_artifacts is not None else None
            ),
            execution_occupancy_snapshot=(
                execution_artifacts.target_excluded_occupancy
                if execution_artifacts is not None else None
            ),
            execution_scene_monitor_lease=(
                execution_artifacts.monitor_lease
                if execution_artifacts is not None else None
            ),
            execution_scene_contract=(
                execution_artifacts.contract
                if execution_artifacts is not None else None
            ),
            execution_scene_guard=(
                execution_artifacts.guard
                if execution_artifacts is not None else None
            ),
        )

    def prepare_grasp(self, goal_handle):
        # prepare 的总原则：所有验证或规划失败都在“零运动”状态结束。
        result = PrepareGrasp.Result()
        self._active_prepare_stage = 'START'
        try:
            # A failed VLG cleanup must never contaminate a later CROG or VLG
            # Prepare.  Retry it before any new Unity/perception/planning work.
            self._ensure_no_stale_vlg_environment()
            prompt = goal_handle.request.prompt.strip()
            backend = resolve_perception_backend(
                goal_handle.request.backend, self.default_backend
            )
            self._feedback_prepare(goal_handle, 'CHECK_UNITY', 0.02)
            self._check_cancel(goal_handle)
            # 1) 先确认 Unity 静止/无错，再读取同一时刻实际关节作为规划起点。
            status = self._robot_call('robot/get_status', {})
            self._validate_robot_status(status)
            joint_state = self._robot_call('robot/get_joint_state', {})
            joint_names, joint_positions = self._validate_joint_state(joint_state)
            self._set_commanded_state(joint_names, joint_positions, 'unity_prepare_grasp_sync')

            # tool0 到指间中心偏移来自当前 Unity 模型实测，禁止猜用其他教程长度。
            gripper_status = self._robot_call('gripper/get_status', {})
            if gripper_status.get('attached') is True:
                raise RuntimeError('Gripper is already attached; open/reset it before preparing a new grasp')
            offset = gripper_status.get('grasp_center_from_tool0_flu_m')
            if not isinstance(offset, list) or len(offset) != 3:
                raise RuntimeError('Unity did not provide the measured tool0-to-grasp-center offset')
            if not all(math.isfinite(float(value)) for value in offset):
                raise RuntimeError('Measured tool0-to-grasp-center offset is non-finite')

            if backend == 'vlg':
                tool_axis_calibration_id = self._validate_vlg_tool_contract(gripper_status)
                runtime_tool0_ok = self._runtime_tool0_calibration_is_live()
                prepared = self._prepare_vlg_plan(
                    goal_handle,
                    prompt,
                    joint_names,
                    joint_positions,
                    [float(value) for value in offset],
                    tool_axis_calibration_id,
                    runtime_tool0_ok=runtime_tool0_ok,
                )
                prepared.tool0_calibration_ok = runtime_tool0_ok
                prepared.execution_ready, prepared.execution_block_reason = execution_policy(
                    'vlg',
                    scene_collision_sync_ok=prepared.scene_collision_sync_ok,
                    execution_scene_coverage_ok=prepared.execution_scene_coverage_ok,
                    tool0_calibration_ok=prepared.tool0_calibration_ok,
                    controlled_unity_execution_enabled=bool(
                        self.get_parameter('vlg_unity_execution_enabled').value
                    ),
                )
                self._store_prepared_plan(prepared)
                self._feedback_prepare(
                    goal_handle,
                    (
                        'PREPARED_VLG_EXECUTION_CONTRACT'
                        if prepared.execution_scene_contract is not None
                        else 'PREPARED_VLG_PLAN_ONLY'
                    ),
                    1.0,
                )
                self._populate_prepare_result(result, prepared)
                goal_handle.succeed()
                return result

            self._feedback_prepare(goal_handle, 'CAPTURE_RGBD_FOR_CROG_ENVIRONMENT', 0.10)
            # The model still receives only RGB. The very same capture also
            # supplies depth for this plan's obstacles and its 2-D projection.
            captured = self._robot_call('perception/capture_rgbd',
                {'schema_version': 1, 'width': 640, 'height': 480, 'jpeg_quality': 90})
            handoff = validate_unity_handoff(captured, expected_width=640, expected_height=480)
            capture = dict(frame_id=handoff.frame_contract.frame_id,
                image_base64=handoff.frame['rgb']['data_base64'])

            self._check_cancel(goal_handle)
            self._feedback_prepare(goal_handle, 'CROG_INFERENCE', 0.20)
            # 3) CROG 必须真实参与候选选择；没有候选立即失败，不查询 Unity 方块真值替代。
            infer_result = self.crog.infer(
                capture['image_base64'],
                prompt,
                top_k=int(self.get_parameter('top_k').value),
                quality_threshold=float(self.get_parameter('quality_threshold').value),
                timeout=float(self.get_parameter('crog_timeout_sec').value),
            )
            candidates = list(infer_result.get('candidates', []))
            if not candidates:
                raise RuntimeError('CROG returned no grasp candidates')
            # 冻结模型 rank-1：后续几何检查只能接受或拒绝，不得遍历候选直到命中某个
            # Unity 已知物体，否则仿真真值会变成隐藏的候选重排器。
            selected = select_primary_model_candidate(candidates)

            self._feedback_prepare(goal_handle, 'PROJECT_GRASP', 0.42)
            # 4) Unity 只把模型选中的二维点变成匿名三维几何；不接收目标名称。
            projection_request = {
                'frame_id': capture['frame_id'],
                'center_u': float(selected['center_u']),
                'center_v': float(selected['center_v']),
                'width_px': float(selected['width_px']),
                'angle_rad': float(selected['angle_rad']),
            }
            projection = self._robot_call('perception/project_grasp', projection_request)
            if projection.get('valid') is not True:
                raise RuntimeError(projection.get('message', 'CROG rank-1 projection is invalid'))
            if projection.get('geometry_source') != 'unity_physics_raycast':
                raise RuntimeError('Unity returned an unknown projection geometry source')
            if projection.get('graspable') is not True:
                raise RuntimeError('CROG rank-1 ray hit is not a dynamic graspable body')
            object_handle = require_anonymous_handle(projection.get('object_handle'))
            width_m = float(projection.get('width_m', math.inf))
            require_wsg_width(width_m, float(self.get_parameter('max_grasp_width_m').value))

            self._check_cancel(goal_handle)
            self._feedback_prepare(goal_handle, 'SYNC_CROG_ANONYMOUS_ENVIRONMENT', 0.46)
            # Freeze rank-1 before applying the model mask. This cloud can
            # accept/reject that candidate, never replace or rerank it.
            observation, snapshot, receipt = self._publish_crog_environment(handoff, infer_result)

            # 评分基线在隔离模块内封存，响应只含随机 trial_id。这里没有任何
            # Transform/类别/Ground Truth 能进入规划输入。
            evaluation = self._robot_call(
                'evaluation/begin_trial', {'object_handle': object_handle}
            )
            if evaluation.get('accepted') is not True:
                raise RuntimeError('Unity evaluation module could not seal the trial baseline')
            evaluation_trial_id = str(evaluation.get('trial_id', ''))
            if not evaluation_trial_id.startswith('trial-'):
                raise RuntimeError('Unity returned an invalid evaluation trial_id')

            raw_axis = [float(value) for value in projection['grasp_axis_base']]
            normal = projection['surface_normal_base']
            contact = [float(value) for value in projection['contact_point_base_m']]
            pregrasp_contact = shifted(contact, normal, float(self.get_parameter('pregrasp_clearance_m').value))
            lift_contact = shifted(contact, normal, float(self.get_parameter('lift_distance_m').value))
            limit = float(self.get_parameter('max_plan_joint_delta_rad').value)
            branch_plans = []
            branch_errors = []
            # 平行夹爪轴无方向：axis 与 -axis 是同一物理抓取的两个腕部姿态。
            # 两个分支都完整规划三段，最后选择最大关节变化更小（其次总时长更短）的分支。
            for axis_sign in (1.0, -1.0):
                try:
                    self._check_cancel(goal_handle)
                    axis = [axis_sign * value for value in raw_axis]
                    orientation = top_down_quaternion_from_grasp_axis(axis)
                    tool_contact = tool_origin_for_contact(contact, orientation, offset)
                    tool_pregrasp = tool_origin_for_contact(pregrasp_contact, orientation, offset)
                    tool_lift = tool_origin_for_contact(lift_contact, orientation, offset)
                    contact_pose = self._make_pose(tool_contact, orientation)
                    pregrasp_pose = self._make_pose(tool_pregrasp, orientation)
                    lift_pose = self._make_pose(tool_lift, orientation)

                    self._feedback_prepare(goal_handle, 'PLAN_PREGRASP_OMPL', 0.52)
                    # 每段起点取上一段轨迹的真实规划终点，使三条独立 trajectory 首尾连续。
                    pregrasp_plan = self._plan(
                        pregrasp_pose, joint_names, joint_positions, cartesian=False
                    )
                    descend_start_names, descend_start_positions = self._trajectory_endpoint(
                        pregrasp_plan.trajectory
                    )
                    self._feedback_prepare(goal_handle, 'PLAN_DESCEND_CARTESIAN', 0.68)
                    descend_plan = self._plan(
                        contact_pose, descend_start_names, descend_start_positions, cartesian=True
                    )
                    lift_start_names, lift_start_positions = self._trajectory_endpoint(
                        descend_plan.trajectory
                    )
                    self._feedback_prepare(goal_handle, 'PLAN_LIFT_CARTESIAN', 0.82)
                    lift_plan = self._plan(
                        lift_pose, lift_start_names, lift_start_positions, cartesian=True
                    )
                    maximum_delta = self._maximum_plan_delta(
                        joint_names,
                        joint_positions,
                        [pregrasp_plan.trajectory, descend_plan.trajectory, lift_plan.trajectory],
                    )
                    if maximum_delta > limit:
                        raise RuntimeError(
                            f'planned joint delta {maximum_delta:.6f} rad exceeds '
                            f'safety limit {limit:.6f} rad'
                        )
                    total_duration = sum(
                        self._trajectory_duration(plan.trajectory)
                        for plan in (pregrasp_plan, descend_plan, lift_plan)
                    )
                    branch_plans.append((
                        maximum_delta,
                        total_duration,
                        axis_sign,
                        contact_pose,
                        pregrasp_pose,
                        lift_pose,
                        pregrasp_plan,
                        descend_plan,
                        lift_plan,
                    ))
                except OperationCanceled:
                    raise
                except Exception as exc:
                    branch_errors.append(f'axis sign {axis_sign:+.0f}: {exc}')
            if not branch_plans:
                raise RuntimeError(
                    'No safe equivalent grasp-axis branch: ' + '; '.join(branch_errors)
                )
            branch_plans.sort(key=lambda item: (item[0], item[1]))
            (
                maximum_delta,
                _total_duration,
                selected_axis_sign,
                contact_pose,
                pregrasp_pose,
                lift_pose,
                pregrasp_plan,
                descend_plan,
                lift_plan,
            ) = branch_plans[0]
            self._feedback_prepare(goal_handle, 'VALIDATE_CROG_FROZEN_TRAJECTORY_SWEEP', 0.94)
            frozen_sweep = self._validate_frozen_trajectory_sweep(goal_handle,
                joint_names, joint_positions,
                (pregrasp_plan.trajectory, descend_plan.trajectory, lift_plan.trajectory), snapshot)
            frame_request = dict(schema_version=1, frame_id=handoff.frame_contract.frame_id,
                scene_revision=handoff.frame_contract.scene_revision)
            validation = validate_frame_exchange(frame_request,
                self._robot_call('perception/validate_frame', frame_request))
            if not validation.valid:
                raise PlanningContractError('CROG environment frame changed: ' + validation.reason)
            self._require_vlg_octomap_snapshot(snapshot)
            self.get_logger().info(
                f'Selected equivalent grasp-axis sign {selected_axis_sign:+.0f}; '
                f'max joint delta={maximum_delta:.6f} rad'
            )

            # 到这里仍然没有任何运动。生成一次性 plan_id 并冻结全部执行证据。
            plan_id = uuid.uuid4().hex[:12]
            debug_path = self._save_debug_image(infer_result, plan_id)
            prepared = PreparedPlan(
                plan_id=plan_id,
                created_monotonic=time.monotonic(),
                backend='crog',
                execution_ready=True,
                execution_block_reason='',
                prompt=prompt,
                frame_id=capture['frame_id'],
                scene_revision=handoff.frame_contract.scene_revision,
                candidate_id=f"{capture['frame_id']}:crog-rank-1",
                gripper_width_m=width_m,
                has_image_plane_candidate=True,
                projection_request=projection_request,
                candidate=selected,
                object_handle=object_handle,
                evaluation_trial_id=evaluation_trial_id,
                start_joint_names=list(joint_names),
                start_joint_positions=list(joint_positions),
                contact_pose=contact_pose,
                pregrasp_pose=pregrasp_pose,
                lift_pose=lift_pose,
                pregrasp_trajectory=pregrasp_plan.trajectory,
                descend_trajectory=descend_plan.trajectory,
                lift_trajectory=lift_plan.trajectory,
                max_joint_delta=maximum_delta,
                debug_image_path=debug_path,
                environment_id=observation.environment_id,
                environment_cloud_sha256=observation.cloud_sha256,
                environment_voxel_count=observation.occupied_voxel_count,
                environment_observation_applied=True,
                environment_filtered_cloud_sha256=receipt.filtered_cloud.cloud_sha256,
                environment_filtered_content_sha256=receipt.filtered_cloud.content_sha256,
                environment_filtered_point_count=receipt.filtered_cloud.point_count,
                environment_filtered_serialized_bytes=receipt.filtered_cloud.serialized_data_bytes,
                environment_receipt_sha256=receipt.sha256, environment_receipt_verified=True,
                environment_octomap_sha256=snapshot.sha256,
                environment_octomap_serialized_bytes=snapshot.serialized_tree_bytes,
                environment_snapshot_verified=True,
                planning_occupancy_environment_id=observation.environment_id,
                planning_occupancy_receipt_sha256=receipt.sha256,
                planning_occupancy_octomap_sha256=snapshot.sha256,
                planning_occupancy_octomap_serialized_bytes=snapshot.serialized_tree_bytes,
                planning_occupancy_applied=True,
                frozen_trajectory_sweep_sha256=frozen_sweep.sha256,
                frozen_trajectory_sweep_sample_count=frozen_sweep.sample_count,
                frozen_trajectory_sweep_max_joint_step_rad=frozen_sweep.max_joint_step_rad,
                frozen_trajectory_sweep_verified=True, scene_collision_sync_ok=True,
                environment_observation=observation, environment_receipt=receipt,
                planning_occupancy_observation=observation, planning_occupancy_receipt=receipt,
                planning_occupancy_snapshot=snapshot, frozen_trajectory_sweep=frozen_sweep,
            )
            # 先查找，再在验证后原子标记 consumed，防止同一 plan 被执行两次。
            self._store_prepared_plan(prepared)
            self._feedback_prepare(goal_handle, 'PREPARED_NO_MOTION', 1.0)
            self._populate_prepare_result(result, prepared)
            goal_handle.succeed()
            return result
        except OperationCanceled as exc:
            result.success = False
            result.message = format_prepare_failure(self._active_prepare_stage, exc)
            goal_handle.canceled()
            return result
        except Exception as exc:
            result.success = False
            result.message = format_prepare_failure(self._active_prepare_stage, exc)
            self.get_logger().error(f'Prepare grasp failed: {result.message}')
            goal_handle.abort()
            return result
        finally:
            if self._vlg_environment_active:
                try:
                    self._ensure_no_stale_vlg_environment()
                except Exception as cleanup_error:
                    self.get_logger().error(
                        f'Could not clear temporary VLG OctoMap: {cleanup_error}'
                    )
            self._release_operation()

    def _next_gripper_command_id(self, observed_last_command_id: int) -> int:
        # Unity survives a ROS-only restart and keeps its last accepted ID.
        # Continue above that live cursor; never reset or bypass Unity's check.
        if (type(observed_last_command_id) is not int
                or not 0 <= observed_last_command_id < 2**63-1):
            raise ValueError('WSG last command ID must leave space in signed int64')
        with self._gripper_command_lock:
            value = max(self._gripper_command_id, observed_last_command_id+1)
            if not 1 <= value <= 2**63-1:
                raise ValueError('WSG command ID space exhausted')
            self._gripper_command_id = value+1
            return value

    @staticmethod
    def _gripper_command_complete(status, command_id, attach_target, expected_object_handle=''):
        return wsg_command_complete(status, command_id, attach_target, expected_object_handle)

    @staticmethod
    def _classify_close_result(status, expected_object_handle):
        """Return whether a completed close is quality-pending, never synthesize attachment."""
        command_id = status.get('last_command_id') if isinstance(status, dict) else None
        if type(command_id) is not int:
            raise RuntimeError('WSG_CLOSE_RESULT_MISSING_COMMAND_ID')
        if status.get('attached') is True:
            if not wsg_command_complete(status, command_id, True, expected_object_handle):
                raise RuntimeError('Unity attached an object different from the frozen association')
            return False
        outcome = wsg_grasp_attempt_result(
            status, command_id, expected_object_handle
        )
        if outcome == 'held':
            if not handles_match(
                expected_object_handle, status.get('attached_object_handle')
            ):
                raise RuntimeError(
                    'Unity attached an object different from the frozen association'
                )
            return False
        if outcome == 'no_grasp':
            return True
        raise RuntimeError('WSG_CLOSE_RESULT_NOT_CLASSIFIED')

    def _set_gripper(self, position, attach_target, expected_object_handle='', timeout=5.0, *, goal_handle=None):
        if goal_handle is not None:
            self._check_cancel(goal_handle)
        if attach_target:
            expected_object_handle = require_anonymous_handle(expected_object_handle)
        status = self._robot_call('gripper/get_status', {})
        config = contact_configuration(status)
        if attach_target:
            require_contact_execution(status)
            wait = max(timeout, contact_wait_timeout(config))
        else:
            wait = wsg_position_wait_timeout(status, config, position, minimum_sec=timeout)
        if goal_handle is not None:
            self._check_cancel(goal_handle)
        command_id = self._next_gripper_command_id(status.get('last_command_id'))
        # Count the request itself within the local wait; the Unity deadline
        # starts when it accepts the command, not after a successful poll.
        deadline = time.monotonic()+wait
        self._robot_call('gripper/set_position', dict(position=float(position), command_id=command_id,
            attach_target=bool(attach_target), expected_object_handle=expected_object_handle))
        while time.monotonic() < deadline:
            if goal_handle is not None:
                self._check_cancel(goal_handle)
            status = self._robot_call('gripper/get_status', {}, timeout=max(.001, deadline-time.monotonic()))
            if goal_handle is not None:
                self._check_cancel(goal_handle)
            require_contact_configuration(status, config)
            if (attach_target and status.get('attached') is True
                    and not handles_match(expected_object_handle, status.get('attached_object_handle'))):
                raise RuntimeError('Gripper attached a different anonymous object than the frozen association')
            if self._gripper_command_complete(status, command_id, attach_target, expected_object_handle):
                return status
            time.sleep(min(.1, max(0., deadline-time.monotonic())))
        raise TimeoutError(f'WSG_GRIPPER_COMMAND_TIMEOUT command_id={command_id}; no contact/endpoint completion')

    def _execute_trajectory(self, outer_goal_handle, trajectory, stage: str):
        # 所有手臂运动只走 executor Action；成功后按已验收末点推进 CommandedState。
        timeout = float(self.get_parameter('service_timeout_sec').value)
        if not self._executor.wait_for_server(timeout_sec=timeout):
            raise TimeoutError('/robot_execute_trajectory is unavailable')
        goal = ExecuteTrajectory.Goal()
        goal.trajectory = trajectory
        action_goal = self._wait_future(self._executor.send_goal_async(goal), timeout)
        if action_goal is None or not action_goal.accepted:
            raise RuntimeError(f'Executor rejected {stage} trajectory')
        future = action_goal.get_result_async()
        while not future.done():
            if outer_goal_handle.is_cancel_requested:
                try:
                    self._wait_future(action_goal.cancel_goal_async(), timeout)
                finally:
                    raise OperationCanceled(f'Canceled during {stage}')
            time.sleep(0.02)
        wrapped = future.result()
        result = wrapped.result
        if not result.success or not result.commanded_state_safe_to_reuse:
            raise RuntimeError(f'{stage} execution failed: {result.message}')
        self._set_commanded_state(
            result.last_commanded_joint_names,
            result.last_commanded_positions,
            f'grasp_{stage}_endpoint',
        )
        return result

    @staticmethod
    def _max_named_error(expected_names, expected_positions, actual_names, actual_positions) -> float:
        actual = dict(zip(actual_names, (float(value) for value in actual_positions)))
        if set(actual) != set(expected_names):
            raise RuntimeError('Unity joint names changed after planning')
        return max(
            abs(float(position) - actual[name])
            for name, position in zip(expected_names, expected_positions)
        )

    def _wait_robot_endpoint(self, trajectory, timeout: float = 5.0) -> None:
        # executor 已检查收敛；这里再按编排层容差复核阶段边界。
        names, positions = self._trajectory_endpoint(trajectory)
        deadline = time.monotonic() + timeout
        last_error = math.inf
        while time.monotonic() < deadline:
            status = self._robot_call('robot/get_status', {})
            state = self._robot_call('robot/get_joint_state', {})
            actual_names, actual_positions = self._validate_joint_state(state)
            last_error = self._max_named_error(names, positions, actual_names, actual_positions)
            if status.get('moving') is not True and last_error <= float(
                self.get_parameter('joint_finish_tolerance_rad').value
            ):
                self._validate_robot_status(status)
                return
            time.sleep(0.1)
        raise TimeoutError(f'Unity did not converge to trajectory endpoint; max error={last_error:.6f} rad')

    def inspect_tool0_calibration(self, goal_handle):
        '''Capture one FK comparison sample without issuing any motion command.'''

        result = InspectTool0Calibration.Result()
        result.motion_commands_sent = 0
        stage = 'INITIALIZE_SESSION'
        try:
            if goal_handle.request.reset_session:
                self._tool0_calibration_session = self._new_tool0_calibration_session()
                self._tool0_runtime_calibration_id = ''
                self._tool0_runtime_session_id = ''

            session = self._tool0_calibration_session
            result.session_id = session.session_id
            result.required_sample_count = session.minimum_samples
            result.minimum_joint_span_rad = session.minimum_joint_span_rad

            stage = 'CAPTURE_UNITY_TOOL0'
            self._feedback_tool0_calibration(goal_handle, stage, 0.20)
            self._check_cancel(goal_handle)
            observation = validate_tool0_observation(self._robot_call(
                'calibration/sample_tool0', {'schema_version': 1}
            ))
            result.sample_id = observation.sample_id

            stage = 'COMPUTE_MOVEIT_FK'
            self._feedback_tool0_calibration(goal_handle, stage, 0.48)
            fk_position, fk_quaternion = self._query_tool0_fk(observation)

            stage = 'COMPARE_AND_RECORD'
            self._feedback_tool0_calibration(goal_handle, stage, 0.72)
            sample, accepted = session.add(
                observation, fk_position, fk_quaternion
            )
            summary = session.summary()
            result.sample_accepted = accepted
            result.sample_count = summary.sample_count
            result.sample_sha256 = sample.sha256
            result.position_error_m = sample.position_error_m
            result.orientation_error_deg = sample.orientation_error_deg
            result.max_position_error_m = summary.maximum_position_error_m
            result.max_orientation_error_deg = summary.maximum_orientation_error_deg
            result.coverage_joint_names = list(summary.coverage_joint_names)
            result.coverage_joint_spans_rad = list(summary.coverage_joint_spans_rad)
            result.fk_match = summary.fk_match
            result.coverage_ok = summary.coverage_ok

            if not summary.fk_match:
                raise RuntimeError(
                    'Unity tool0 pose does not match MoveIt FK within configured tolerances; '
                    'reset the session after correcting the model'
                )

            if goal_handle.request.finalize_session:
                stage = 'FINALIZE_SESSION'
                self._feedback_tool0_calibration(goal_handle, stage, 0.90)
                if not summary.coverage_ok:
                    raise RuntimeError(
                        'tool0 calibration coverage is incomplete: collect distinct '
                        'stationary samples spanning every configured wrist joint'
                    )
                if not summary.calibration_ok or not summary.calibration_id:
                    raise RuntimeError('tool0 runtime calibration did not pass')
                self._tool0_runtime_calibration_id = summary.calibration_id
                self._tool0_runtime_session_id = observation.runtime_session_id
                result.runtime_calibration_id = summary.calibration_id
                result.tool0_calibration_ok = True
                result.message = (
                    'Runtime tool0 multi-pose calibration passed; VLG execution remains '
                    'disabled until the independent scene-collision gate passes'
                )
            else:
                result.runtime_calibration_id = self._tool0_runtime_calibration_id
                result.tool0_calibration_ok = bool(self._tool0_runtime_calibration_id)
                result.message = (
                    'Tool0 FK sample recorded without motion; move only through a separately '
                    'authorized safe workflow before collecting the next distinct pose'
                )

            result.success = True
            result.failed_stage = ''
            self._feedback_tool0_calibration(goal_handle, 'SAMPLE_RECORDED', 1.0)
            goal_handle.succeed()
            return result
        except OperationCanceled as exc:
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            goal_handle.canceled()
            return result
        except Exception as exc:
            self.get_logger().error(
                f'Tool0 calibration inspection failed at {stage}: {exc}'
            )
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            goal_handle.abort()
            return result
        finally:
            self._release_operation()

    def _preflight_vlg_execution_contract(
        self,
        goal_handle,
        prepared: PreparedPlan,
        result,
    ) -> None:
        '''Replay one execution-grade plan under Unity's sticky monitor.

        The old 15-second RGB-D lease is intentionally not revalidated here.
        Once BeginSceneMonitor has sealed the frozen association and complete
        target-excluded occupancy, Unity's per-Update sticky audit is the
        authoritative freshness source.  Requiring the older lease as well
        would make a valid execution contract expire prematurely.
        '''

        contract = prepared.execution_scene_contract
        if prepared.execution_occupancy_snapshot is None:
            raise PlanningContractError(
                'Prepared VLG plan has no execution occupancy snapshot'
            )
        validate_execution_scene_contract(contract)
        if (
            contract.sha256 != prepared.execution_scene_contract_sha256
            or contract.plan_id != prepared.plan_id
            or contract.candidate_id != prepared.candidate_id
            or contract.candidate_rank != int(prepared.candidate.get('rank', 0))
            or contract.monitor_id != prepared.execution_monitor_id
            or contract.association != prepared.execution_grasp_association
            or contract.association.object_handle != prepared.object_handle
            or contract.occupancy.snapshot_id
            != prepared.execution_occupancy_snapshot.snapshot_id
            or contract.occupancy.planning_receipt_sha256
            != prepared.planning_occupancy_receipt.sha256
            or contract.occupancy.planning_octomap_sha256
            != prepared.planning_occupancy_snapshot.sha256
            or contract.occupancy.planning_octomap_serialized_bytes
            != prepared.planning_occupancy_snapshot.serialized_tree_bytes
            or contract.trajectory_sweep_sha256
            != prepared.frozen_trajectory_sweep_sha256
        ):
            raise PlanningContractError(
                'Execution scene contract does not match the cached VLG plan'
            )
        if not all((
            prepared.full_scene_change_tracking_ok,
            prepared.full_scene_occupancy_coverage_ok,
            prepared.full_object_exclusion_coverage_ok,
            prepared.execution_scene_coverage_ok,
            prepared.scene_collision_sync_ok,
            prepared.frozen_trajectory_sweep_verified,
        )):
            raise PlanningContractError(
                'Cached VLG execution coverage gates are incomplete'
            )

        self._feedback_preflight(
            goal_handle, 'VALIDATE_EXECUTION_RUNTIME', 0.18
        )
        self._check_cancel(goal_handle)
        info = self._robot_call('robot/get_info', {})
        self._validate_vlg_unity_execution_runtime(info)
        calibration_id = prepared.tool_axis_calibration_id
        require_execution_runtime_binding(
            contract,
            runtime_session_id=self._tool0_runtime_session_id,
            tool_axis_calibration_id=calibration_id,
            tool0_runtime_calibration_id=self._tool0_runtime_calibration_id,
        )

        guard = prepared.execution_scene_guard
        if not isinstance(guard, ExecutionSceneGuard):
            raise PlanningContractError(
                'Prepared VLG plan has no live execution scene guard'
            )
        self._check_vlg_execution_monitor(
            contract,
            guard,
            'approach',
            arm_motion=False,
        )

        self._feedback_preflight(goal_handle, 'VALIDATE_SENSOR_FRAME', 0.30)
        frame_request = {
            'schema_version': 1,
            'frame_id': prepared.frame_id,
            'scene_revision': int(prepared.scene_revision),
        }
        frame_response = self._robot_call(
            'perception/validate_frame', frame_request
        )
        frame_validation = validate_frame_exchange(frame_request, frame_response)
        result.sensor_frame_valid = frame_validation.valid
        if not frame_validation.valid:
            raise RuntimeError(
                f'VLG sensor frame is no longer valid: {frame_validation.reason}'
            )

        self._feedback_preflight(goal_handle, 'VALIDATE_ROBOT_START', 0.42)
        status = self._robot_call('robot/get_status', {})
        self._validate_robot_status(status)
        result.robot_ready = True
        state = self._robot_call('robot/get_joint_state', {})
        actual_names, actual_positions = self._validate_joint_state(state)
        tolerance = float(
            self.get_parameter('joint_start_tolerance_rad').value
        )
        start_error = max_named_joint_error(
            prepared.start_joint_names,
            prepared.start_joint_positions,
            actual_names,
            actual_positions,
        )
        result.max_start_joint_error_rad = start_error
        require_execution_robot_start_match(
            contract,
            actual_names,
            actual_positions,
            tolerance_rad=tolerance,
        )
        result.robot_start_state_valid = True

        self._feedback_preflight(goal_handle, 'VALIDATE_TOOL_CONTRACT', 0.52)
        gripper_status = self._robot_call('gripper/get_status', {})
        live_tool_axis_id = self._validate_vlg_tool_contract(gripper_status)
        if live_tool_axis_id != calibration_id:
            raise RuntimeError('Unity tool-axis contract changed after Prepare')
        result.tool_contract_valid = True
        result.tool0_calibration_ok = self._runtime_tool0_calibration_is_live()
        require_execution_runtime_binding(
            contract,
            runtime_session_id=self._tool0_runtime_session_id,
            tool_axis_calibration_id=live_tool_axis_id,
            tool0_runtime_calibration_id=self._tool0_runtime_calibration_id,
        )

        self._feedback_preflight(
            goal_handle, 'REPLAY_EXECUTION_OCCUPANCY_AND_SWEEP', 0.68
        )
        self._check_cancel(goal_handle)
        planning_snapshot, planning_receipt, replay_sweep = (
            self._replay_planning_occupancy_and_sweep(goal_handle, prepared)
        )
        # ``_replay_planning_occupancy_and_sweep`` has already compared the
        # replay receipt with the original through
        # ``require_environment_replay_match``.  A replay deliberately uses a
        # fresh ROS timestamp, so its receipt SHA differs even when every
        # geometry byte and the resulting OctoMap are identical.  The
        # execution contract binds the original receipt for provenance; the
        # replay gate binds the stable OctoMap bytes and frozen trajectory.
        changed_bindings = []
        if planning_snapshot.sha256 != contract.occupancy.planning_octomap_sha256:
            changed_bindings.append('planning_octomap_sha256')
        if (
            planning_snapshot.serialized_tree_bytes
            != contract.occupancy.planning_octomap_serialized_bytes
        ):
            changed_bindings.append('planning_octomap_serialized_bytes')
        if replay_sweep.sha256 != contract.trajectory_sweep_sha256:
            changed_bindings.append('trajectory_sweep_sha256')
        if changed_bindings:
            raise PlanningContractError(
                'Execution occupancy replay changed stable contract bindings: '
                + ', '.join(changed_bindings)
            )
        result.replay_planning_occupancy_receipt_sha256 = (
            planning_receipt.sha256
        )
        result.replay_planning_occupancy_octomap_sha256 = (
            planning_snapshot.sha256
        )
        result.planning_occupancy_replay_verified = True
        result.frozen_trajectory_sweep_sha256 = replay_sweep.sha256
        result.frozen_trajectory_sweep_sample_count = replay_sweep.sample_count
        result.frozen_trajectory_sweep_verified = True

        self._feedback_preflight(
            goal_handle, 'AUTHORIZE_EXECUTION_CONTRACT', 0.94
        )
        self._check_cancel(goal_handle)
        self._check_vlg_execution_monitor(
            contract,
            guard,
            'approach',
            arm_motion=False,
        )
        result.scene_lease_valid = False
        result.scene_lease_reason = (
            'superseded_by_active_execution_scene_monitor'
        )
        result.scene_unchanged = True
        result.full_scene_change_tracking_ok = True
        result.full_scene_occupancy_coverage_ok = True
        result.scene_occupancy_snapshot_verified = True
        result.predicted_target_exclusion_verified = True
        result.full_object_exclusion_coverage_ok = True
        result.execution_scene_coverage_ok = True
        result.environment_receipt_verified = True
        result.scene_collision_sync_ok = True
        result.execution_ready, block_reason = execution_policy(
            'vlg',
            scene_collision_sync_ok=True,
            execution_scene_coverage_ok=True,
            tool0_calibration_ok=result.tool0_calibration_ok,
            controlled_unity_execution_enabled=bool(
                self.get_parameter('vlg_unity_execution_enabled').value
            ),
        )
        if not result.execution_ready:
            raise RuntimeError(block_reason)
        with self._plans_lock:
            current = self._plans.get(prepared.plan_id)
            if current is not prepared or prepared.consumed:
                raise RuntimeError('Prepared plan changed during preflight')
            self._check_cancel(goal_handle)
            prepared.preflight_authorized_contract_sha256 = contract.sha256
            prepared.preflight_authorized_monotonic = time.monotonic()

    def _cleanup_failed_preflight(self, prepared) -> str:
        """Revoke this no-motion attempt and close its authenticated monitor.

        An interrupted replay must not leave a cached execution authorization.
        Reuse the existing stationary/receipt-checked cleanup path; never force
        an armed monitor clear or send a robot/gripper command from Preflight.
        """
        if prepared is None or getattr(prepared, 'backend', None) != 'vlg':
            return ''
        with self._plans_lock:
            if self._plans.get(prepared.plan_id) is not prepared or prepared.consumed:
                return ''
            prepared.preflight_authorized_contract_sha256 = ''
            prepared.preflight_authorized_monotonic = 0.0
            prepared.consumed = True
        contract = getattr(prepared, 'execution_scene_contract', None)
        guard = getattr(prepared, 'execution_scene_guard', None)
        if contract is None or guard is None or guard.complete:
            return ''
        try:
            self._end_vlg_execution_monitor(contract, guard, 'approach', require_valid=False)
            return ''
        except Exception as exc:
            message = f'PREFLIGHT_MONITOR_CLEANUP_FAILED: {exc}'
            self.get_logger().error(message)
            return message

    def preflight_prepared_grasp(self, goal_handle):
        '''Revalidate and replay one VLG plan without enabling or sending motion.'''

        result = PreflightPreparedGrasp.Result()
        result.scene_collision_sync_ok = False
        result.tool0_calibration_ok = False
        result.execution_ready = False
        stage = 'LOOKUP_PLAN'
        prepared = None
        try:
            plan_id = goal_handle.request.plan_id.strip()
            with self._plans_lock:
                prepared = self._plans.get(plan_id)
            if prepared is None:
                raise RuntimeError('Unknown plan_id')
            result.perception_backend = prepared.backend
            if prepared.backend != 'vlg':
                raise RuntimeError('Read-only preflight currently accepts VLG plans only')
            # A repeated attempt cannot borrow the previous attempt's grant.
            with self._plans_lock:
                prepared.preflight_authorized_contract_sha256 = ''
                prepared.preflight_authorized_monotonic = 0.0
            execution_contract = getattr(
                prepared, 'execution_scene_contract', None
            )

            result.environment_id = prepared.environment_id
            result.original_receipt_sha256 = prepared.environment_receipt_sha256
            result.original_filtered_content_sha256 = (
                prepared.environment_filtered_content_sha256
            )
            result.original_octomap_sha256 = prepared.environment_octomap_sha256
            result.scene_lease_id = prepared.scene_lease_id
            result.scene_lease_receipt_sha256 = prepared.scene_lease_receipt_sha256
            result.scene_occupancy_snapshot_id = (
                prepared.scene_occupancy_snapshot_id
            )
            result.original_scene_occupancy_receipt_sha256 = (
                prepared.scene_occupancy_receipt_sha256
            )
            result.original_scene_occupancy_data_sha256 = (
                prepared.scene_occupancy_data_sha256
            )
            result.scene_occupancy_occupied_voxel_count = int(
                prepared.scene_occupancy_occupied_voxel_count
            )
            result.scene_occupancy_total_voxel_count = int(
                prepared.scene_occupancy_total_voxel_count
            )
            result.scene_occupancy_declared_volume_complete = (
                prepared.scene_occupancy_declared_volume_complete
            )
            result.predicted_target_exclusion_id = (
                prepared.predicted_target_exclusion_id
            )
            result.predicted_target_exclusion_receipt_sha256 = (
                prepared.predicted_target_exclusion_receipt_sha256
            )
            result.predicted_target_excluded_voxel_count = int(
                prepared.predicted_target_excluded_voxel_count
            )
            result.predicted_target_retained_voxel_count = int(
                prepared.predicted_target_retained_voxel_count
            )
            result.full_object_exclusion_coverage_ok = False
            result.original_planning_occupancy_receipt_sha256 = (
                prepared.planning_occupancy_receipt_sha256
            )
            result.original_planning_occupancy_octomap_sha256 = (
                prepared.planning_occupancy_octomap_sha256
            )
            result.frozen_trajectory_sweep_sha256 = (
                prepared.frozen_trajectory_sweep_sha256
            )
            result.frozen_trajectory_sweep_sample_count = int(
                prepared.frozen_trajectory_sweep_sample_count
            )
            result.execution_scene_coverage_ok = False

            self._feedback_preflight(goal_handle, 'CHECK_PLAN_LEASE', 0.08)
            self._check_cancel(goal_handle)
            is_execution_plan = execution_contract is not None
            plan_ttl = float(self.get_parameter(
                'vlg_execution_plan_ttl_sec'
                if is_execution_plan else 'plan_ttl_sec'
            ).value)
            if is_execution_plan and (
                not math.isfinite(plan_ttl) or not 0.0 < plan_ttl <= 60.0
            ):
                raise RuntimeError('VLG execution plan TTL configuration is invalid')
            lease = plan_lease_status(
                created_monotonic=prepared.created_monotonic,
                now_monotonic=time.monotonic(),
                ttl_sec=plan_ttl,
                consumed=prepared.consumed,
            )
            result.plan_age_sec = lease.age_sec
            result.plan_ttl_sec = lease.ttl_sec
            result.plan_fresh = lease.fresh
            if not lease.fresh:
                raise RuntimeError(lease.reason)

            # Execution-grade plans have already crossed the post-freeze
            # association boundary.  Their authoritative freshness source is
            # the Unity sticky execution monitor, not the older 15-second
            # RGB-D lease used by historical Plan-only diagnostics.
            if execution_contract is not None:
                stage = 'EXECUTION_CONTRACT_PREFLIGHT'
                self._preflight_vlg_execution_contract(
                    goal_handle,
                    prepared,
                    result,
                )
                self._check_cancel(goal_handle)
                result.success = True
                result.message = (
                    'No-motion VLG preflight passed and authorized the exact '
                    'Unity execution-scene contract'
                )
                result.failed_stage = ''
                self._feedback_preflight(
                    goal_handle, 'PREFLIGHT_VERIFIED', 1.0
                )
                goal_handle.succeed()
                return result

            stage = 'VALIDATE_SCENE_LEASE'
            self._feedback_preflight(goal_handle, stage, 0.16)
            self._check_cancel(goal_handle)
            scene_lease = prepared.scene_observation_lease
            if scene_lease is None or not prepared.scene_observation_lease_verified:
                raise PlanningContractError(
                    'Prepared VLG plan has no verified scene-observation lease'
                )
            if (
                scene_lease.lease_id != prepared.scene_lease_id
                or scene_lease.receipt_sha256 != prepared.scene_lease_receipt_sha256
                or scene_lease.scene_fingerprint_sha256
                != prepared.scene_fingerprint_sha256
                or scene_lease.tracked_collision_geometry_count
                != prepared.scene_tracked_collision_geometry_count
                or scene_lease.change_tracking_scope
                != prepared.scene_change_tracking_scope
                or scene_lease.occupancy_scope != prepared.scene_occupancy_scope
                or scene_lease.scene_change_tracking_ok
                != prepared.full_scene_change_tracking_ok
                or scene_lease.full_scene_occupancy_coverage_ok
                != prepared.full_scene_occupancy_coverage_ok
            ):
                raise PlanningContractError('Stored scene-observation lease is inconsistent')
            scene_validation = self._validate_scene_observation_lease(scene_lease)
            result.scene_lease_valid = scene_validation.valid
            result.scene_lease_reason = scene_validation.reason
            result.scene_lease_age_sec = scene_validation.age_sec
            result.scene_lease_remaining_ttl_sec = (
                scene_validation.remaining_ttl_sec
            )
            result.scene_unchanged = scene_validation.scene_unchanged
            result.full_scene_change_tracking_ok = (
                scene_lease.scene_change_tracking_ok
            )
            result.full_scene_occupancy_coverage_ok = (
                prepared.full_scene_occupancy_coverage_ok
            )
            if not scene_validation.valid:
                raise RuntimeError(
                    'VLG scene-observation lease is no longer valid: '
                    f'{scene_validation.reason}'
                )

            stage = 'REPLAY_SCENE_OCCUPANCY'
            self._feedback_preflight(goal_handle, stage, 0.22)
            self._check_cancel(goal_handle)
            original_occupancy = prepared.scene_occupancy_snapshot
            if original_occupancy is None or not prepared.scene_occupancy_snapshot_verified:
                raise PlanningContractError(
                    'Prepared VLG plan has no verified scene occupancy snapshot'
                )
            if (
                original_occupancy.snapshot_id
                != prepared.scene_occupancy_snapshot_id
                or original_occupancy.receipt_sha256
                != prepared.scene_occupancy_receipt_sha256
                or original_occupancy.data_sha256
                != prepared.scene_occupancy_data_sha256
                or original_occupancy.occupied_voxel_count
                != prepared.scene_occupancy_occupied_voxel_count
                or original_occupancy.total_voxel_count
                != prepared.scene_occupancy_total_voxel_count
                or original_occupancy.profile_id
                != prepared.scene_occupancy_profile_id
                or original_occupancy.declared_volume_complete
                != prepared.scene_occupancy_declared_volume_complete
            ):
                raise PlanningContractError(
                    'Stored scene occupancy snapshot is inconsistent'
                )
            replay_occupancy = self._capture_scene_occupancy(scene_lease)
            result.replay_scene_occupancy_receipt_sha256 = (
                replay_occupancy.receipt_sha256
            )
            result.replay_scene_occupancy_data_sha256 = (
                replay_occupancy.data_sha256
            )
            result.scene_occupancy_snapshot_verified = True
            if replay_occupancy != original_occupancy:
                raise RuntimeError(
                    'Anonymous scene occupancy changed during the lease'
                )
            result.scene_occupancy_replay_verified = True

            stage = 'RECOMPUTE_PREDICTED_TARGET_EXCLUSION'
            self._feedback_preflight(goal_handle, stage, 0.26)
            original_exclusion = prepared.predicted_target_exclusion
            observation = prepared.environment_observation
            if (
                original_exclusion is None
                or observation is None
                or not prepared.predicted_target_exclusion_verified
            ):
                raise PlanningContractError(
                    'Prepared VLG plan has no verified predicted target exclusion'
                )
            if (
                original_exclusion.exclusion_id
                != prepared.predicted_target_exclusion_id
                or original_exclusion.profile_id
                != prepared.predicted_target_exclusion_profile_id
                or original_exclusion.target_surface_sha256
                != prepared.predicted_target_surface_sha256
                or original_exclusion.receipt_sha256
                != prepared.predicted_target_exclusion_receipt_sha256
                or original_exclusion.excluded_data_sha256
                != prepared.predicted_target_excluded_data_sha256
                or original_exclusion.retained_data_sha256
                != prepared.predicted_target_retained_data_sha256
                or original_exclusion.excluded_voxel_count
                != prepared.predicted_target_excluded_voxel_count
                or original_exclusion.retained_voxel_count
                != prepared.predicted_target_retained_voxel_count
                or original_exclusion.full_object_exclusion_coverage_ok
                or original_exclusion.execution_target_exclusion_ok
            ):
                raise PlanningContractError(
                    'Stored predicted target exclusion is inconsistent'
                )
            replay_exclusion = derive_predicted_target_exclusion(
                replay_occupancy, observation
            )
            if replay_exclusion != original_exclusion:
                raise RuntimeError(
                    'Predicted target exclusion changed during the lease'
                )
            result.predicted_target_exclusion_verified = True

            stage = 'VERIFY_ORIGINAL_RECEIPT'
            self._feedback_preflight(goal_handle, stage, 0.30)
            original = prepared.environment_receipt
            observation = prepared.environment_observation
            if original is None or observation is None:
                raise PlanningContractError('Prepared VLG plan has no replay evidence')
            if not prepared.environment_receipt_verified:
                raise PlanningContractError('Original VLG environment receipt is unverified')
            if (
                original.sha256 != prepared.environment_receipt_sha256
                or original.environment_id != prepared.environment_id
                or original.source_cloud_sha256 != prepared.environment_cloud_sha256
                or original.filtered_cloud.cloud_sha256
                != prepared.environment_filtered_cloud_sha256
                or original.filtered_cloud.content_sha256
                != prepared.environment_filtered_content_sha256
                or original.octomap_sha256 != prepared.environment_octomap_sha256
                or observation.environment_id != prepared.environment_id
                or observation.cloud_sha256 != prepared.environment_cloud_sha256
            ):
                raise PlanningContractError('Stored VLG environment evidence is inconsistent')
            result.environment_receipt_verified = True

            stage = 'VALIDATE_SENSOR_FRAME'
            self._feedback_preflight(goal_handle, stage, 0.40)
            self._check_cancel(goal_handle)
            frame_request = {
                'schema_version': 1,
                'frame_id': prepared.frame_id,
                'scene_revision': int(prepared.scene_revision),
            }
            frame_response = self._robot_call(
                'perception/validate_frame', frame_request
            )
            frame_validation = validate_frame_exchange(frame_request, frame_response)
            result.sensor_frame_valid = frame_validation.valid
            if not frame_validation.valid:
                raise RuntimeError(
                    f'VLG sensor frame is no longer valid: {frame_validation.reason}'
                )

            stage = 'VALIDATE_ROBOT_START'
            self._feedback_preflight(goal_handle, stage, 0.50)
            status = self._robot_call('robot/get_status', {})
            self._validate_robot_status(status)
            result.robot_ready = True
            state = self._robot_call('robot/get_joint_state', {})
            actual_names, actual_positions = self._validate_joint_state(state)
            start_error = max_named_joint_error(
                prepared.start_joint_names,
                prepared.start_joint_positions,
                actual_names,
                actual_positions,
            )
            result.max_start_joint_error_rad = start_error
            tolerance = float(self.get_parameter('joint_start_tolerance_rad').value)
            if start_error > tolerance:
                raise RuntimeError(
                    'Unity joint state changed after prepare: '
                    f'max error={start_error:.6f} rad > {tolerance:.6f} rad'
                )
            result.robot_start_state_valid = True

            stage = 'VALIDATE_TOOL_CONTRACT'
            self._feedback_preflight(goal_handle, stage, 0.60)
            gripper_status = self._robot_call('gripper/get_status', {})
            calibration_id = self._validate_vlg_tool_contract(gripper_status)
            if calibration_id != prepared.tool_axis_calibration_id:
                raise RuntimeError('Unity tool-axis contract changed after prepare')
            result.tool_contract_valid = True
            result.tool0_calibration_ok = self._runtime_tool0_calibration_is_live()

            stage = 'REPLAY_ENVIRONMENT'
            self._feedback_preflight(goal_handle, stage, 0.70)
            self._check_cancel(goal_handle)
            replay_snapshot, replay_receipt = self._replay_vlg_environment(prepared)
            result.replay_receipt_sha256 = replay_receipt.sha256
            result.replay_filtered_content_sha256 = (
                replay_receipt.filtered_cloud.content_sha256
            )
            result.replay_octomap_sha256 = replay_snapshot.sha256
            result.environment_replay_verified = True

            stage = 'REPLAY_PLANNING_OCCUPANCY_AND_SWEEP'
            self._feedback_preflight(goal_handle, stage, 0.82)
            self._check_cancel(goal_handle)
            (
                planning_snapshot,
                planning_receipt,
                replay_sweep,
            ) = self._replay_planning_occupancy_and_sweep(goal_handle, prepared)
            result.replay_planning_occupancy_receipt_sha256 = (
                planning_receipt.sha256
            )
            result.replay_planning_occupancy_octomap_sha256 = (
                planning_snapshot.sha256
            )
            result.planning_occupancy_replay_verified = True
            result.frozen_trajectory_sweep_sha256 = replay_sweep.sha256
            result.frozen_trajectory_sweep_sample_count = replay_sweep.sample_count
            result.frozen_trajectory_sweep_verified = True

            # v1.14 turns a successful read-only preflight into a short-lived
            # authorization only when an immutable execution-scene contract is
            # present. Older/single-view plans still pass diagnostics but never
            # receive an authorization signature.
            execution_contract = getattr(prepared, 'execution_scene_contract', None)
            if execution_contract is not None:
                stage = 'AUTHORIZE_EXECUTION_CONTRACT'
                self._feedback_preflight(goal_handle, stage, 0.96)
                validate_execution_scene_contract(execution_contract)
                if (
                    execution_contract.sha256
                    != prepared.execution_scene_contract_sha256
                    or execution_contract.plan_id != prepared.plan_id
                    or execution_contract.candidate_id != prepared.candidate_id
                ):
                    raise PlanningContractError(
                        'Execution scene contract does not match the cached plan'
                    )
                require_execution_runtime_binding(
                    execution_contract,
                    runtime_session_id=self._tool0_runtime_session_id,
                    tool_axis_calibration_id=calibration_id,
                    tool0_runtime_calibration_id=self._tool0_runtime_calibration_id,
                )
                require_execution_robot_start_match(
                    execution_contract,
                    actual_names,
                    actual_positions,
                    tolerance_rad=tolerance,
                )
                guard = getattr(prepared, 'execution_scene_guard', None)
                if not isinstance(guard, ExecutionSceneGuard):
                    raise PlanningContractError(
                        'Prepared VLG plan has no live execution scene guard'
                    )
                self._check_vlg_execution_monitor(
                    execution_contract, guard, 'approach', arm_motion=False
                )
                result.full_scene_occupancy_coverage_ok = bool(
                    prepared.full_scene_occupancy_coverage_ok
                )
                result.full_object_exclusion_coverage_ok = bool(
                    prepared.full_object_exclusion_coverage_ok
                )
                result.execution_scene_coverage_ok = bool(
                    prepared.execution_scene_coverage_ok
                )
                result.scene_collision_sync_ok = bool(
                    prepared.scene_collision_sync_ok
                )
                result.execution_ready, block_reason = execution_policy(
                    'vlg',
                    scene_collision_sync_ok=prepared.scene_collision_sync_ok,
                    execution_scene_coverage_ok=prepared.execution_scene_coverage_ok,
                    tool0_calibration_ok=result.tool0_calibration_ok,
                    controlled_unity_execution_enabled=bool(
                        self.get_parameter('vlg_unity_execution_enabled').value
                    ),
                )
                if not result.execution_ready:
                    raise RuntimeError(block_reason)
                with self._plans_lock:
                    current = self._plans.get(plan_id)
                    if current is not prepared or prepared.consumed:
                        raise RuntimeError('Prepared plan changed during preflight')
                    self._check_cancel(goal_handle)
                    prepared.preflight_authorized_contract_sha256 = (
                        execution_contract.sha256
                    )
                    prepared.preflight_authorized_monotonic = time.monotonic()

            self._check_cancel(goal_handle)
            result.success = True
            if result.execution_ready:
                result.message = (
                    'No-motion VLG preflight passed and issued a short-lived '
                    'authorization for the exact execution scene contract'
                )
            else:
                result.message = (
                    'No-motion VLG preflight passed with target-excluded occupancy '
                    'replay and frozen-trajectory sweep; execution remains disabled '
                    'pending complete target separation and execution coverage'
                    if result.tool0_calibration_ok else
                    'No-motion VLG preflight passed with target-excluded occupancy '
                    'replay and frozen-trajectory sweep; execution remains disabled '
                    'pending complete target separation, execution coverage and '
                    'tool0 motion calibration'
                )
            result.failed_stage = ''
            self._feedback_preflight(goal_handle, 'PREFLIGHT_VERIFIED', 1.0)
            goal_handle.succeed()
            return result
        except OperationCanceled as exc:
            result.success = False
            result.execution_ready = False
            cleanup_error = self._cleanup_failed_preflight(prepared)
            result.message = str(exc) + (f'; {cleanup_error}' if cleanup_error else '')
            result.failed_stage = stage
            goal_handle.canceled()
            return result
        except Exception as exc:
            self.get_logger().error(f'Prepared-plan preflight failed at {stage}: {exc}')
            result.success = False
            result.execution_ready = False
            cleanup_error = self._cleanup_failed_preflight(prepared)
            result.message = str(exc) + (f'; {cleanup_error}' if cleanup_error else '')
            result.failed_stage = stage
            goal_handle.abort()
            return result
        finally:
            self._release_operation()

    @staticmethod
    def _strict_monitor_payload(payload: dict, expected_fields, description: str) -> None:
        if not isinstance(payload, dict):
            raise PlanningContractError(f'{description} returned a non-object payload')
        fields = set(payload)
        expected = set(expected_fields)
        if fields != expected:
            missing = sorted(expected - fields)
            unknown = sorted(fields - expected)
            raise PlanningContractError(
                f'{description} field mismatch: missing={missing}, unknown={unknown}'
            )

    def _check_vlg_execution_monitor(
        self,
        contract,
        guard: ExecutionSceneGuard,
        phase: str,
        *,
        arm_motion: bool = False,
    ) -> SceneMonitorCheckpoint:
        '''Consume one receipt-chained Unity sticky-monitor checkpoint.

        Preflight always leaves ``arm_motion`` false.  Execute sets it true only
        after every immutable binding and the operator confirmation have passed;
        this prevents a read-only or abandoned preflight from interlocking CROG.
        '''

        request = {
            'schema_version': 1,
            'runtime_session_id': contract.runtime_session_id,
            'monitor_id': contract.monitor_id,
            'monitor_receipt_sha256': contract.monitor_begin_receipt_sha256,
            'expected_sequence': int(guard.next_sequence),
            'previous_check_receipt_sha256': guard.previous_receipt_sha256,
            'phase': phase,
            'arm_motion': bool(arm_motion),
        }
        response = self._robot_call('execution/check_scene_monitor', request)
        fields = {
            'schema_version', 'monitor_id', 'monitor_receipt_sha256',
            'runtime_session_id', 'association_id', 'sequence',
            'check_receipt_sha256', 'valid', 'active', 'reason', 'phase',
            'arm_motion_requested',
            'bound_scene_revision', 'current_scene_revision',
            'comparison_baseline_fingerprint_sha256',
            'comparison_current_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256', 'camera_unchanged',
            'base_unchanged', 'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present', 'attached_target_matches_association',
            'attached_target_motion_exempted', 'remaining_ttl_sec',
            'internal_audit_continuous',
            'maximum_internal_audit_gap_sec_observed',
            'maximum_internal_audit_gap_us_observed',
            'motion_interlock_armed',
            'tracking_scope', 'attached_motion_policy',
        }
        self._strict_monitor_payload(response, fields, 'execution scene monitor check')
        if (
            response['schema_version'] != 1
            or response['monitor_id'] != contract.monitor_id
            or response['monitor_receipt_sha256']
            != contract.monitor_begin_receipt_sha256
            or response['runtime_session_id'] != contract.runtime_session_id
            or response['association_id'] != contract.association.association_id
            or response['arm_motion_requested'] is not bool(arm_motion)
            or int(response['bound_scene_revision']) != contract.scene_revision
            or response['baseline_target_excluded_occupancy_sha256']
            != contract.occupancy.data_sha256
        ):
            raise PlanningContractError('Unity execution monitor binding changed')
        remaining = float(response['remaining_ttl_sec'])
        observed_at = (
            float(guard.lease.issued_at_unity_sec)
            + float(guard.lease.ttl_sec)
            - remaining
        )
        checkpoint = SceneMonitorCheckpoint(
            sequence=int(response['sequence']),
            receipt_sha256=str(response['check_receipt_sha256']),
            previous_receipt_sha256=request['previous_check_receipt_sha256'],
            phase=str(response['phase']),
            arm_motion_requested=response['arm_motion_requested'],
            valid=response['valid'],
            active=response['active'],
            reason=str(response['reason']),
            bound_scene_revision=int(response['bound_scene_revision']),
            current_scene_revision=int(response['current_scene_revision']),
            comparison_baseline_fingerprint_sha256=str(
                response['comparison_baseline_fingerprint_sha256']
            ),
            current_scene_fingerprint_sha256=str(
                response['comparison_current_fingerprint_sha256']
            ),
            current_target_excluded_occupancy_sha256=str(
                response['current_target_excluded_occupancy_sha256']
            ),
            baseline_target_excluded_occupancy_sha256=str(
                response['baseline_target_excluded_occupancy_sha256']
            ),
            camera_unchanged=response['camera_unchanged'],
            base_unchanged=response['base_unchanged'],
            environment_geometry_unchanged=response['environment_geometry_unchanged'],
            target_geometry_unchanged=response['target_geometry_unchanged'],
            fixed_grid_environment_occupancy_unchanged=(
                response['fixed_grid_environment_occupancy_unchanged']
            ),
            attached_target_present=response['attached_target_present'],
            attached_target_matches_association=(
                response['attached_target_matches_association']
            ),
            attached_target_motion_exempted=(
                response['attached_target_motion_exempted']
            ),
            remaining_ttl_sec=remaining,
            observed_at_unity_sec=observed_at,
            internal_audit_continuous=response['internal_audit_continuous'],
            maximum_internal_audit_gap_sec_observed=float(
                response['maximum_internal_audit_gap_sec_observed']
            ),
            maximum_internal_audit_gap_us_observed=int(
                response['maximum_internal_audit_gap_us_observed']
            ),
            motion_interlock_armed=response['motion_interlock_armed'],
            tracking_scope=str(response['tracking_scope']),
            attached_motion_policy=str(response['attached_motion_policy']),
        )
        try:
            guard.accept(checkpoint)
        except ExecutionSceneContractError as exc:
            raise PlanningContractError(f'{exc.code}: {exc}') from exc
        return checkpoint

    def _end_vlg_execution_monitor(
        self,
        contract,
        guard: ExecutionSceneGuard,
        phase: str,
        *,
        require_valid: bool,
    ) -> dict:
        '''End a Unity monitor once; validate the receipt chain on success.'''

        request = {
            'schema_version': 1,
            'runtime_session_id': contract.runtime_session_id,
            'monitor_id': contract.monitor_id,
            'monitor_receipt_sha256': contract.monitor_begin_receipt_sha256,
            'final_sequence': int(guard.next_sequence),
            'previous_check_receipt_sha256': guard.previous_receipt_sha256,
            'phase': phase,
        }
        response = self._robot_call('execution/end_scene_monitor', request)
        fields = {
            'schema_version', 'monitor_id', 'monitor_receipt_sha256',
            'runtime_session_id', 'association_id', 'sequence',
            'final_receipt_sha256', 'ended', 'already_ended', 'valid',
            'reason', 'phase', 'current_scene_revision',
            'comparison_baseline_fingerprint_sha256',
            'comparison_current_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256', 'camera_unchanged',
            'base_unchanged', 'environment_geometry_unchanged',
            'target_geometry_unchanged',
            'fixed_grid_environment_occupancy_unchanged',
            'attached_target_present', 'attached_target_matches_association',
            'attached_target_motion_exempted',
            'internal_audit_continuous',
            'maximum_internal_audit_gap_sec_observed',
            'maximum_internal_audit_gap_us_observed',
            'motion_interlock_armed',
        }
        self._strict_monitor_payload(response, fields, 'execution scene monitor end')
        # Preserve wire types before constructing the typed completion. int()
        # and str() below must not turn bool/fractional/string payloads into
        # apparently valid sequence or digest evidence.
        for field in (
            'schema_version', 'sequence', 'current_scene_revision',
            'maximum_internal_audit_gap_us_observed',
        ):
            if type(response[field]) is not int:
                raise PlanningContractError(f'Unity monitor end {field} must be an integer')
        for field in (
            'monitor_id', 'monitor_receipt_sha256', 'runtime_session_id',
            'association_id', 'final_receipt_sha256', 'reason', 'phase',
            'comparison_baseline_fingerprint_sha256',
            'comparison_current_fingerprint_sha256',
            'baseline_target_excluded_occupancy_sha256',
            'current_target_excluded_occupancy_sha256',
        ):
            if not isinstance(response[field], str):
                raise PlanningContractError(f'Unity monitor end {field} must be a string')
        if (isinstance(response['maximum_internal_audit_gap_sec_observed'], bool)
                or not isinstance(response['maximum_internal_audit_gap_sec_observed'], (int, float))):
            raise PlanningContractError('Unity monitor end audit gap must be a real number')
        if (
            response['schema_version'] != 1
            or response['monitor_id'] != contract.monitor_id
            or response['monitor_receipt_sha256']
            != contract.monitor_begin_receipt_sha256
            or response['runtime_session_id'] != contract.runtime_session_id
            or response['association_id'] != contract.association.association_id
            or response['phase'] != phase
        ):
            raise PlanningContractError('Unity execution monitor end binding changed')
        completion = SceneMonitorCompletion(
            final_sequence=int(response['sequence']),
            final_receipt_sha256=str(response['final_receipt_sha256']),
            monitor_id=str(response['monitor_id']),
            monitor_receipt_sha256=str(response['monitor_receipt_sha256']),
            runtime_session_id=str(response['runtime_session_id']),
            association_id=str(response['association_id']),
            ended=response['ended'],
            already_ended=response['already_ended'],
            valid=response['valid'],
            reason=str(response['reason']),
            phase=str(response['phase']),
            current_scene_revision=int(response['current_scene_revision']),
            comparison_baseline_fingerprint_sha256=str(
                response['comparison_baseline_fingerprint_sha256']
            ),
            current_scene_fingerprint_sha256=str(
                response['comparison_current_fingerprint_sha256']
            ),
            baseline_target_excluded_occupancy_sha256=str(
                response['baseline_target_excluded_occupancy_sha256']
            ),
            current_target_excluded_occupancy_sha256=str(
                response['current_target_excluded_occupancy_sha256']
            ),
            camera_unchanged=response['camera_unchanged'],
            base_unchanged=response['base_unchanged'],
            environment_geometry_unchanged=response['environment_geometry_unchanged'],
            target_geometry_unchanged=response['target_geometry_unchanged'],
            fixed_grid_environment_occupancy_unchanged=(
                response['fixed_grid_environment_occupancy_unchanged']
            ),
            attached_target_present=response['attached_target_present'],
            attached_target_matches_association=(
                response['attached_target_matches_association']
            ),
            attached_target_motion_exempted=(
                response['attached_target_motion_exempted']
            ),
            internal_audit_continuous=response['internal_audit_continuous'],
            maximum_internal_audit_gap_sec_observed=float(
                response['maximum_internal_audit_gap_sec_observed']
            ),
            maximum_internal_audit_gap_us_observed=int(
                response['maximum_internal_audit_gap_us_observed']
            ),
            motion_interlock_armed=response['motion_interlock_armed'],
        )
        if require_valid:
            guard.finish(completion)
        else:
            guard.finish_cleanup(completion)
        return response

    def _validate_prepared_plan(self, prepared: PreparedPlan) -> None:
        # 执行前复查计划一次性、TTL、机器人、关节、匿名目标、相机和轨迹幅度。
        age = time.monotonic() - prepared.created_monotonic
        ttl = float(self.get_parameter('plan_ttl_sec').value)
        if prepared.consumed:
            raise RuntimeError('Prepared plan was already consumed')
        if age > ttl:
            raise RuntimeError(f'Prepared plan expired ({age:.1f}s > {ttl:.1f}s)')
        status = self._robot_call('robot/get_status', {})
        self._validate_robot_status(status)
        state = self._robot_call('robot/get_joint_state', {})
        actual_names, actual_positions = self._validate_joint_state(state)
        error = self._max_named_error(
            prepared.start_joint_names,
            prepared.start_joint_positions,
            actual_names,
            actual_positions,
        )
        tolerance = float(self.get_parameter('joint_start_tolerance_rad').value)
        if error > tolerance:
            raise RuntimeError(
                f'Unity joint state changed after prepare: max error={error:.6f} rad > {tolerance:.6f} rad'
            )
        # Reprojecting the exact cached frame makes Unity verify frame age, camera pose,
        # object position, object rotation, and ray hit immediately before execution.
        # 重投影同一请求会让 Unity 复查帧龄、相机姿态、目标位姿和射线命中。
        reprojected = self._robot_call('perception/project_grasp', prepared.projection_request)
        if reprojected.get('valid') is not True:
            raise RuntimeError(
                reprojected.get('message', 'Prepared perception frame is no longer valid')
            )
        if not handles_match(prepared.object_handle, reprojected.get('object_handle')):
            raise RuntimeError('Reprojection hit a different anonymous object')
        if prepared.max_joint_delta > float(self.get_parameter('max_plan_joint_delta_rad').value):
            raise RuntimeError('Prepared trajectory exceeds the configured joint-delta limit')
        frame_request = dict(schema_version=1, frame_id=prepared.frame_id,
            scene_revision=prepared.scene_revision)
        frame = validate_frame_exchange(frame_request,
            self._robot_call('perception/validate_frame', frame_request))
        if not frame.valid:
            raise PlanningContractError('CROG planning environment changed: ' + frame.reason)

    def _validate_vlg_execution_plan(self, prepared: PreparedPlan, request):
        '''Validate, consume and arm one preflight-authorized Unity plan.

        Everything through the operator-phrase check is read-only.  The plan is
        then consumed atomically *before* the single Unity arming edge so a lost
        response or rejected sticky checkpoint can never leave a reusable plan.
        '''

        feature_enabled = bool(
            self.get_parameter('vlg_unity_execution_enabled').value
        )
        if not feature_enabled:
            raise RuntimeError('Controlled VLG Unity execution is disabled')
        contract = prepared.execution_scene_contract
        validate_execution_scene_contract(contract)
        if (
            contract.plan_id != prepared.plan_id
            or contract.candidate_id != prepared.candidate_id
            or contract.candidate_rank != int(prepared.candidate.get('rank', 0))
            or contract.sha256 != prepared.execution_scene_contract_sha256
            or contract.monitor_id != prepared.execution_monitor_id
            or contract.association.object_handle != prepared.object_handle
            or contract.trajectory_sweep_sha256
            != prepared.frozen_trajectory_sweep_sha256
        ):
            raise PlanningContractError(
                'Prepared VLG execution contract is inconsistent with the frozen plan'
            )
        if prepared.consumed:
            raise RuntimeError('Prepared plan was already consumed')
        # Preflight checked the 45-second prepared-plan lease before its
        # read-only occupancy replay. Execute must use the fresh 90-second
        # authorization issued *after* replay, plus the live scene monitor.
        # Rechecking the original preparation age here makes a successful
        # long preflight impossible to execute without adding safety.
        require_fresh_preflight_authorization(
            created_monotonic=prepared.created_monotonic,
            authorized_monotonic=prepared.preflight_authorized_monotonic,
            now_monotonic=time.monotonic(),
            ttl_sec=float(self.get_parameter(
                'vlg_preflight_authorization_ttl_sec'
            ).value),
            expected_contract_sha256=contract.sha256,
            authorized_contract_sha256=(
                prepared.preflight_authorized_contract_sha256
            ),
        )

        info = self._robot_call('robot/get_info', {})
        self._validate_vlg_unity_execution_runtime(info)
        frame_request = {
            'schema_version': 1,
            'frame_id': prepared.frame_id,
            'scene_revision': int(prepared.scene_revision),
        }
        frame_response = self._robot_call('perception/validate_frame', frame_request)
        frame_validation = validate_frame_exchange(frame_request, frame_response)
        if not frame_validation.valid:
            raise RuntimeError(
                f'VLG sensor frame is no longer valid: {frame_validation.reason}'
            )
        status = self._robot_call('robot/get_status', {})
        self._validate_robot_status(status)
        state = self._robot_call('robot/get_joint_state', {})
        actual_names, actual_positions = self._validate_joint_state(state)
        require_execution_robot_start_match(
            contract,
            actual_names,
            actual_positions,
            tolerance_rad=float(
                self.get_parameter('joint_start_tolerance_rad').value
            ),
        )
        gripper_status = self._robot_call('gripper/get_status', {})
        require_contact_execution(gripper_status)
        tool_axis_calibration_id = self._validate_vlg_tool_contract(gripper_status)
        tool0_live = self._runtime_tool0_calibration_is_live()
        require_execution_runtime_binding(
            contract,
            runtime_session_id=self._tool0_runtime_session_id,
            tool_axis_calibration_id=tool_axis_calibration_id,
            tool0_runtime_calibration_id=self._tool0_runtime_calibration_id,
        )
        authorize_vlg_unity_execution(
            feature_enabled=feature_enabled,
            backend=prepared.backend,
            execution_ready=prepared.execution_ready,
            scene_collision_sync_ok=prepared.scene_collision_sync_ok,
            execution_scene_coverage_ok=prepared.execution_scene_coverage_ok,
            tool0_calibration_ok=tool0_live,
            robot_type=str(info.get('robot_type', '')),
            runtime_environment=str(info.get('runtime_environment', '')),
            runtime_session_id=self._tool0_runtime_session_id,
            prepared_runtime_session_id=prepared.runtime_session_id,
            plan_id=prepared.plan_id,
            prepared_contract_sha256=contract.sha256,
            requested_contract_sha256=getattr(
                request, 'execution_scene_contract_sha256', ''
            ),
            prepared_tool0_calibration_id=prepared.tool0_runtime_calibration_id,
            requested_tool0_calibration_id=getattr(
                request, 'tool0_runtime_calibration_id', ''
            ),
            live_tool0_calibration_id=self._tool0_runtime_calibration_id,
            confirm_unity_simulation=getattr(
                request, 'confirm_unity_simulation', False
            ),
            supplied_confirmation_phrase=getattr(
                request, 'confirmation_phrase', ''
            ),
        )
        if prepared.max_joint_delta > float(
            self.get_parameter('max_plan_joint_delta_rad').value
        ):
            raise RuntimeError('Prepared trajectory exceeds the configured joint-delta limit')
        guard = prepared.execution_scene_guard
        if not isinstance(guard, ExecutionSceneGuard):
            raise PlanningContractError('Prepared VLG plan has no live execution scene guard')
        with self._plans_lock:
            current = self._plans.get(prepared.plan_id)
            if current is not prepared or prepared.consumed:
                raise RuntimeError('Prepared plan changed before VLG execution arming')
            prepared.consumed = True
        # This is the sole arming edge.  It occurs after runtime, frame, robot
        # start, calibration, contract, preflight TTL and operator phrase checks.
        self._check_vlg_execution_monitor(
            contract, guard, 'approach', arm_motion=True
        )
        return contract, guard

    def _best_effort_stop_and_invalidate(self, stage: str) -> bool:
        # 无论停止请求是否成功，旧 CommandedState 都要失效，计划也不能复用。
        stopped = False
        try:
            response = self._robot_call(
                'robot/stop',
                {'command_id': int(time.time_ns() & 0x7FFFFFFFFFFFFFFF)},
                timeout=2.0,
            )
            if response.get('accepted') is not True:
                raise RuntimeError('Unity did not accept robot/stop')
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                robot_status = self._robot_call(
                    'robot/get_status', {}, timeout=1.0
                )
                gripper_status = self._robot_call(
                    'gripper/get_status', {}, timeout=1.0
                )
                if (
                    robot_status.get('ready') is True
                    and robot_status.get('error') is False
                    and robot_status.get('moving') is False
                    and gripper_status.get('ready') is True
                    and gripper_status.get('moving') is False
                ):
                    stopped = True
                    break
                time.sleep(0.05)
            if not stopped:
                self.get_logger().error(
                    'robot/stop was accepted but arm and gripper stationary '
                    'state was not confirmed'
                )
        except Exception as exc:
            self.get_logger().error(f'Best-effort robot/stop failed: {exc}')
        self._invalidate_commanded_state(f'grasp_failed_{stage}')
        return stopped

    def _finish_grasp_quality_failure(self, goal_handle, prepared, result, final_command_id,
                                    *, score=None, failure_code='GRASP_NOT_ESTABLISHED_BEFORE_LIFT'):
        """Finish the authorized opening only; never submit a lift or retry.

        Caller has confirmed the last endpoint and ended any scene monitor.
        A failed opening/score remains a real exception and takes the normal
        stop path; a completed quality miss does not invalidate a quiet arm.
        """
        self._check_cancel(goal_handle)
        opened = self._set_gripper(0.0, attach_target=False, goal_handle=goal_handle)
        if opened.get('attached') is not False:
            raise RuntimeError('WSG_NO_GRASP_RECOVERY_REMAINED_ATTACHED')
        if score is None:
            score = self._robot_call(
                'evaluation/score_trial', {'trial_id': prepared.evaluation_trial_id}
            )
        if score.get('valid') is not True or score.get('object_attached') is not False:
            raise RuntimeError('WSG_NO_GRASP_RECOVERY_SCORE_INVALID')
        lifted = float(score.get('object_lift_m', math.nan))
        if not math.isfinite(lifted):
            raise RuntimeError('WSG_NO_GRASP_RECOVERY_SCORE_NONFINITE')
        result.success = False
        result.message = failure_code
        result.failed_stage = ('NO_GRASP_BEFORE_LIFT' if failure_code ==
                               'GRASP_NOT_ESTABLISHED_BEFORE_LIFT' else 'VERIFY_LIFT')
        result.final_command_id = final_command_id
        result.object_attached = False
        result.object_lift_m = lifted
        result.attached_object_handle = ''
        result.post_action_score_valid = True
        self._feedback_execute(goal_handle, result.failed_stage, 1.0)
        goal_handle.abort()
        return result

    def _execute_vlg_prepared_grasp(self, goal_handle, prepared, result):
        '''Execute one frozen VLG plan inside its Unity sticky scene monitor.'''

        stage = 'AUTHORIZE_VLG_UNITY'
        final_command_id = 0
        completed_segments = 0
        motion_started = False
        stop_confirmed = False
        monitor_ended = False
        # Keep the monitor references available even when the arming RPC raises;
        # an already-consumed plan then gets a best-effort monitor end in finally.
        contract = getattr(prepared, 'execution_scene_contract', None)
        guard = getattr(prepared, 'execution_scene_guard', None)
        phase = 'approach'
        result.perception_backend = 'vlg'
        try:
            self._feedback_execute(goal_handle, stage, 0.01)
            self._check_cancel(goal_handle)
            contract, guard = self._validate_vlg_execution_plan(
                prepared, goal_handle.request
            )
            result.execution_scene_contract_sha256 = contract.sha256
            result.execution_monitor_id = contract.monitor_id

            # Ground Truth stays isolated in Unity's evaluation namespace. The
            # association is already frozen and fully planned before this call;
            # the returned trial id is never used by planning or scene checks.
            stage = 'BEGIN_POST_ACTION_EVALUATION'
            evaluation = self._robot_call(
                'evaluation/begin_trial', {'object_handle': prepared.object_handle}
            )
            if evaluation.get('accepted') is not True:
                raise RuntimeError('Unity evaluation module could not seal the trial baseline')
            trial_id = str(evaluation.get('trial_id', ''))
            if not trial_id.startswith('trial-'):
                raise RuntimeError('Unity returned an invalid evaluation trial_id')
            prepared.evaluation_trial_id = trial_id

            stage = 'CHECK_BEFORE_OPEN'
            self._check_vlg_execution_monitor(contract, guard, phase)
            self._check_cancel(goal_handle)
            self._feedback_execute(goal_handle, 'OPEN_GRIPPER', 0.06)
            motion_started = True
            open_status = self._set_gripper(0.0, attach_target=False, goal_handle=goal_handle)
            if open_status.get('attached') is True:
                raise RuntimeError('Gripper remained attached after opening')
            stage = 'CHECK_AFTER_OPEN'
            self._check_vlg_execution_monitor(contract, guard, phase)

            for name, trajectory, before_progress, after_progress in (
                ('pregrasp', prepared.pregrasp_trajectory, 0.12, 0.36),
                ('descend', prepared.descend_trajectory, 0.40, 0.58),
            ):
                self._check_cancel(goal_handle)
                stage = f'CHECK_BEFORE_{name.upper()}'
                self._check_vlg_execution_monitor(contract, guard, phase)
                stage = f'EXECUTE_{name.upper()}'
                self._feedback_execute(goal_handle, stage, before_progress)
                arm_result = self._execute_trajectory(
                    goal_handle, trajectory, name
                )
                final_command_id = int(arm_result.final_command_id)
                self._wait_robot_endpoint(trajectory)
                completed_segments += 1
                result.completed_motion_segments = completed_segments
                stage = f'CHECK_AFTER_{name.upper()}'
                self._feedback_execute(goal_handle, stage, after_progress)
                self._check_vlg_execution_monitor(contract, guard, phase)

            self._check_cancel(goal_handle)
            stage = 'CHECK_BEFORE_CLOSE'
            self._check_vlg_execution_monitor(contract, guard, phase)
            stage = 'CLOSE_AND_ATTACH'
            self._feedback_execute(goal_handle, stage, 0.62)
            close_status = self._set_gripper(
                1.0,
                attach_target=True,
                expected_object_handle=prepared.object_handle,
                goal_handle=goal_handle,
            )
            quality_pending = self._classify_close_result(
                close_status, prepared.object_handle
            )

            if quality_pending:
                stage = 'NO_GRASP_BEFORE_LIFT'
                self._wait_robot_endpoint(prepared.descend_trajectory)
                completion = self._end_vlg_execution_monitor(
                    contract, guard, phase, require_valid=False
                )
                monitor_ended = True
                if completion.get('valid') is not True:
                    raise RuntimeError('SCENE_MONITOR_REJECTED: no-grasp completion invalid: '
                                       + str(completion.get('reason', 'unknown')))
                return self._finish_grasp_quality_failure(
                    goal_handle, prepared, result, final_command_id
                )

            phase = 'attached_lift'
            stage = 'CHECK_AFTER_CLOSE'
            self._check_vlg_execution_monitor(contract, guard, phase)
            self._check_cancel(goal_handle)
            stage = 'CHECK_BEFORE_LIFT'
            self._check_vlg_execution_monitor(contract, guard, phase)
            stage = 'EXECUTE_LIFT'
            self._feedback_execute(goal_handle, stage, 0.72)
            arm_result = self._execute_trajectory(
                goal_handle, prepared.lift_trajectory, 'lift'
            )
            final_command_id = int(arm_result.final_command_id)
            self._wait_robot_endpoint(prepared.lift_trajectory)
            completed_segments += 1
            result.completed_motion_segments = completed_segments
            stage = 'CHECK_AFTER_LIFT'
            self._feedback_execute(goal_handle, stage, 0.88)
            self._check_vlg_execution_monitor(contract, guard, phase)

            stage = 'HOLD_AND_FINAL_SCENE_CHECK'
            deadline = time.monotonic() + float(
                self.get_parameter('hold_after_lift_sec').value
            )
            while time.monotonic() < deadline:
                self._check_cancel(goal_handle)
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            self._check_vlg_execution_monitor(contract, guard, phase)
            stage = 'END_EXECUTION_SCENE_MONITOR'
            self._end_vlg_execution_monitor(
                contract, guard, phase, require_valid=True
            )
            monitor_ended = True

            # Scoring is deliberately last: no score, lift or attached state can
            # influence the selected candidate or any motion decision.
            stage = 'SCORE_COMPLETED_ACTION'
            score = self._robot_call(
                'evaluation/score_trial', {'trial_id': prepared.evaluation_trial_id}
            )
            gripper = self._robot_call('gripper/get_status', {})
            if score.get('valid') is not True:
                raise RuntimeError('Unity post-trial score is invalid')
            result.post_action_score_valid = True
            lifted = float(score.get('object_lift_m', math.nan))
            required = float(self.get_parameter('min_verified_lift_m').value)
            if score.get('object_attached') is not True or gripper.get('attached') is not True:
                return self._finish_grasp_quality_failure(goal_handle, prepared, result, final_command_id,
                    score=score, failure_code='GRASP_LOST_AFTER_LIFT')
            if not handles_match(prepared.object_handle, score.get('attached_object_handle')):
                raise RuntimeError('VLG score refers to a different anonymous object')
            if not handles_match(prepared.object_handle, gripper.get('attached_object_handle')):
                raise RuntimeError('VLG gripper reports a different anonymous object')
            if not math.isfinite(lifted) or lifted < required:
                raise RuntimeError(
                    f'Object lift {lifted:.4f} m is below required {required:.4f} m'
                )

            result.success = True
            result.message = 'Controlled Unity VLG grasp executed and verified successfully'
            result.failed_stage = ''
            result.final_command_id = final_command_id
            result.object_attached = True
            result.object_lift_m = lifted
            result.attached_object_handle = prepared.object_handle
            self._feedback_execute(goal_handle, 'COMPLETED', 1.0)
            goal_handle.succeed()
            return result
        except OperationCanceled as exc:
            if motion_started:
                stop_confirmed = self._best_effort_stop_and_invalidate(stage)
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            result.final_command_id = final_command_id
            goal_handle.canceled()
            return result
        except Exception as exc:
            self.get_logger().error(f'VLG Execute failed at {stage}: {exc}')
            if motion_started:
                stop_confirmed = self._best_effort_stop_and_invalidate(stage)
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            result.final_command_id = final_command_id
            goal_handle.abort()
            return result
        finally:
            if (
                getattr(prepared, 'consumed', False)
                and contract is not None
                and guard is not None
                and not monitor_ended
                and (not motion_started or stop_confirmed)
            ):
                try:
                    self._end_vlg_execution_monitor(
                        contract, guard, phase, require_valid=False
                    )
                except Exception as cleanup_error:
                    cleanup_message = (
                        'MONITOR_CLEANUP_FAILED: could not end failed Unity '
                        f'scene monitor: {cleanup_error}'
                    )
                    result.message = (
                        f'{result.message}; {cleanup_message}'
                        if result.message else cleanup_message
                    )
                    self.get_logger().error(
                        cleanup_message
                    )
            elif (
                getattr(prepared, 'consumed', False)
                and motion_started
                and not stop_confirmed
                and not monitor_ended
            ):
                cleanup_message = (
                    'MONITOR_CLEANUP_DEFERRED: robot stationary state could '
                    'not be confirmed; Unity monitor remains armed until TTL'
                )
                result.message = (
                    f'{result.message}; {cleanup_message}'
                    if result.message else cleanup_message
                )
                self.get_logger().error(
                    cleanup_message
                )

    def execute_prepared_grasp(self, goal_handle):
        # stage 同时用于进度反馈和失败定位。
        result = ExecutePreparedGrasp.Result()
        stage = 'VALIDATE_PLAN'
        final_command_id = 0
        motion_started = False
        try:
            plan_id = goal_handle.request.plan_id.strip()
            with self._plans_lock:
                prepared = self._plans.get(plan_id)
            if prepared is None:
                raise RuntimeError('Unknown plan_id')
            result.perception_backend = prepared.backend
            if prepared.backend == 'vlg':
                return self._execute_vlg_prepared_grasp(
                    goal_handle, prepared, result
                )
            if not prepared.execution_ready:
                result.success = False
                result.message = prepared.execution_block_reason or VLG_EXECUTION_BLOCK_REASON
                result.failed_stage = 'EXECUTION_DISABLED'
                result.final_command_id = 0
                goal_handle.abort()
                return result
            self._feedback_execute(goal_handle, stage, 0.02)
            self._validate_prepared_plan(prepared)
            stage = 'REPLAY_CROG_ENVIRONMENT_AND_SWEEP'
            self._replay_planning_occupancy_and_sweep(goal_handle, prepared)
            # Replay takes time: repeat the original start/frame/TTL checks
            # before consuming the exact plan or issuing its first motion.
            self._validate_prepared_plan(prepared)
            require_contact_execution(self._robot_call('gripper/get_status', {}))
            with self._plans_lock:
                if prepared.consumed:
                    raise RuntimeError('Prepared plan was already consumed')
                prepared.consumed = True

            self._check_cancel(goal_handle)
            stage = 'OPEN_GRIPPER'
            motion_started = True
            self._feedback_execute(goal_handle, stage, 0.08)
            # 固定顺序从张开开始，确保没有遗留附着。
            open_status = self._set_gripper(0.0, attach_target=False, goal_handle=goal_handle)
            if open_status.get('attached') is True:
                raise RuntimeError('Gripper remained attached after opening')

            stage = 'EXECUTE_PREGRASP'
            motion_started = True
            self._feedback_execute(goal_handle, stage, 0.15)
            arm_result = self._execute_trajectory(goal_handle, prepared.pregrasp_trajectory, 'pregrasp')
            final_command_id = int(arm_result.final_command_id)
            self._wait_robot_endpoint(prepared.pregrasp_trajectory)

            stage = 'EXECUTE_DESCEND'
            self._feedback_execute(goal_handle, stage, 0.42)
            arm_result = self._execute_trajectory(goal_handle, prepared.descend_trajectory, 'descend')
            final_command_id = int(arm_result.final_command_id)
            self._wait_robot_endpoint(prepared.descend_trajectory)

            stage = 'CLOSE_AND_ATTACH'
            self._feedback_execute(goal_handle, stage, 0.62)
            # attach_target 只是允许尝试；Unity 仍会做距离/方向检查，拒绝隔空附着。
            close_status = self._set_gripper(
                1.0,
                attach_target=True,
                expected_object_handle=prepared.object_handle,
                goal_handle=goal_handle,
            )
            quality_pending = self._classify_close_result(
                close_status, prepared.object_handle
            )

            if quality_pending:
                stage = 'NO_GRASP_BEFORE_LIFT'
                self._wait_robot_endpoint(prepared.descend_trajectory)
                return self._finish_grasp_quality_failure(
                    goal_handle, prepared, result, final_command_id
                )

            stage = 'EXECUTE_LIFT'
            self._feedback_execute(goal_handle, stage, 0.72)
            arm_result = self._execute_trajectory(goal_handle, prepared.lift_trajectory, 'lift')
            final_command_id = int(arm_result.final_command_id)
            self._wait_robot_endpoint(prepared.lift_trajectory)

            stage = 'VERIFY_LIFT'
            self._feedback_execute(goal_handle, stage, 0.92)
            # 抬升后保持两秒，再检查附着状态和真实高度变化。
            hold = float(self.get_parameter('hold_after_lift_sec').value)
            deadline = time.monotonic() + hold
            while time.monotonic() < deadline:
                self._check_cancel(goal_handle)
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
            # 动作序列到此已经结束；现在才允许 evaluation 命名空间公开最小评分值。
            score = self._robot_call(
                'evaluation/score_trial',
                {'trial_id': prepared.evaluation_trial_id},
            )
            gripper = self._robot_call('gripper/get_status', {})
            if score.get('valid') is not True:
                raise RuntimeError('Unity post-trial score is invalid')
            lifted = float(score.get('object_lift_m', math.nan))
            required = float(self.get_parameter('min_verified_lift_m').value)
            if score.get('object_attached') is not True or gripper.get('attached') is not True:
                return self._finish_grasp_quality_failure(goal_handle, prepared, result, final_command_id,
                    score=score, failure_code='GRASP_LOST_AFTER_LIFT')
            if not handles_match(prepared.object_handle, score.get('attached_object_handle')):
                raise RuntimeError('Post-trial score refers to a different anonymous object')
            if not handles_match(prepared.object_handle, gripper.get('attached_object_handle')):
                raise RuntimeError('Gripper reports a different attached anonymous object')
            if not math.isfinite(lifted) or lifted < required:
                raise RuntimeError(f'Object lift {lifted:.4f} m is below required {required:.4f} m')

            result.success = True
            result.message = 'Prepared grasp executed and verified successfully'
            result.failed_stage = ''
            result.final_command_id = final_command_id
            result.object_attached = True
            result.object_lift_m = lifted
            result.attached_object_handle = prepared.object_handle
            self._feedback_execute(goal_handle, 'COMPLETED', 1.0)
            goal_handle.succeed()
            return result
        except OperationCanceled as exc:
            if motion_started:
                self._best_effort_stop_and_invalidate(stage)
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            result.final_command_id = final_command_id
            goal_handle.canceled()
            return result
        except Exception as exc:
            self.get_logger().error(f'Execute prepared grasp failed at {stage}: {exc}')
            if motion_started:
                self._best_effort_stop_and_invalidate(stage)
            result.success = False
            result.message = str(exc)
            result.failed_stage = stage
            result.final_command_id = final_command_id
            goal_handle.abort()
            return result
        finally:
            self._release_operation()


def main(args=None):
    rclpy.init(args=args)
    node = RobotGraspOrchestrator()
    executor = MultiThreadedExecutor(num_threads=8)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
