// 返回协议版本、机器人类型、稳定 ROS 关节顺序和单位。ROS 在运动前用这些
// 信息检查双方是否对同一台机器人和弧度制达成一致。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    [Serializable]
    public class RobotInfoData
    {
        // 1.0 adds Unity-only frozen association, target-excluded occupancy,
        // and continuous sticky execution-scene monitoring. No capability
        // expose scene-object names, handles, transforms, collider identity, or
        // evaluation Ground Truth.
        public string protocol_version = "1.0";
        public string robot_type = "UR3_Unity";
        public string runtime_environment;
        public string[] ros_joint_names;
        public string command_unit = "rad";
        public string state_position_unit = "rad";
        public string state_velocity_unit = "rad/s";
        public bool rgbd_available;
        public string rgbd_capture_service = "perception/capture_rgbd";
        public string rgbd_validate_service = "perception/validate_frame";
        public string rgbd_depth_source = RgbdCaptureProvider.DepthSource;
        public string rgbd_depth_encoding = "uint16_le";
        public string rgbd_depth_quantity = "optical_z";
        public bool scene_observation_lease_available;
        public string scene_observation_lease_begin_service =
            "perception/begin_scene_lease";
        public string scene_observation_lease_validate_service =
            "perception/validate_scene_lease";
        public float scene_observation_lease_ttl_sec = RgbdCaptureProvider.SceneLeaseTtlSec;
        public string scene_change_tracking_scope =
            RgbdCaptureProvider.SceneChangeTrackingScope;
        public string scene_occupancy_scope = RgbdCaptureProvider.SceneOccupancyScope;
        public bool full_scene_occupancy_coverage_ok = false;
        public bool execution_scene_coverage_ok = false;
        public bool scene_occupancy_snapshot_available;
        public string scene_occupancy_capture_service = SceneOccupancyProvider.ServiceName;
        public string scene_occupancy_profile_id = SceneOccupancyProvider.ProfileId;
        public string scene_occupancy_source = SceneOccupancyProvider.Source;
        public string scene_occupancy_coverage_scope = SceneOccupancyProvider.CoverageScope;
        public string scene_occupancy_target_policy = SceneOccupancyProvider.TargetPolicy;
        public bool scene_occupancy_declared_volume_complete = true;
        public bool frozen_grasp_association_available;
        public string frozen_grasp_association_service =
            ExecutionSceneProvider.AssociationServiceName;
        public string frozen_grasp_association_geometry_source =
            ExecutionSceneProvider.GeometrySource;
        public string frozen_grasp_association_policy =
            ExecutionSceneProvider.AssociationPolicy;
        public bool execution_scene_monitor_available;
        public string execution_scene_monitor_begin_service =
            ExecutionSceneProvider.BeginMonitorServiceName;
        public string execution_scene_monitor_check_service =
            ExecutionSceneProvider.CheckMonitorServiceName;
        public string execution_scene_monitor_end_service =
            ExecutionSceneProvider.EndMonitorServiceName;
        public float execution_scene_monitor_ttl_sec =
            ExecutionSceneProvider.MonitorTtlSec;
        public float execution_scene_monitor_max_internal_audit_gap_sec =
            ExecutionSceneProvider.MaximumInternalAuditGapSec;
        public bool execution_scene_monitor_continuous_sticky = true;
        public bool execution_scene_motion_interlock_available = true;
        public string execution_scene_monitor_trigger =
            "unity_main_thread_update_every_rendered_frame_sticky";
        public string execution_scene_monitor_tracking_scope =
            ExecutionSceneProvider.TrackingScope;
        public string execution_scene_monitor_attached_motion_policy =
            ExecutionSceneProvider.AttachedMotionPolicy;
        public string execution_target_excluded_occupancy_policy =
            SceneOccupancyProvider.ExecutionTargetPolicy;
        public bool gripper_available;
        public string gripper_model = RobotGripperController.GripperModel;
        public float gripper_max_opening_m = RobotGripperController.MaximumOpeningM;
        public string gripper_tool_frame_id = RobotGripperController.ToolFrameId;
        public string gripper_tool_coordinate_convention =
            RobotGripperController.ToolCoordinateConvention;
        public string gripper_grasp_center_reference =
            RobotGripperController.GraspCenterReference;
        public bool gripper_grasp_center_is_opening_dependent = true;
        public float[] gripper_approach_axis_tool0_flu =
            RobotGripperController.ApproachAxisTool0Flu();
        public float[] gripper_closing_axis_tool0_flu_undirected =
            RobotGripperController.ClosingAxisTool0FluUndirected();
        public float[] gripper_binormal_axis_tool0_flu_undirected =
            RobotGripperController.BinormalAxisTool0FluUndirected();
        public string gripper_tool_axis_calibration_id =
            RobotGripperController.ToolAxisCalibrationId;
        public string gripper_tool_axis_calibration_status =
            RobotGripperController.ToolAxisCalibrationStatus;
        public bool tool0_runtime_observation_available;
        public string tool0_runtime_observation_service = Tool0CalibrationProvider.ServiceName;
        public string tool0_runtime_geometry_source = Tool0CalibrationProvider.GeometrySource;
    }

    public class RobotInfoService : IUnityService
    {
        private readonly RobotJointProvider provider;
        private readonly RgbdCaptureProvider rgbdProvider;
        private readonly SceneOccupancyProvider sceneOccupancyProvider;
        private readonly RobotGripperController gripperController;
        private readonly Tool0CalibrationProvider tool0CalibrationProvider;
        private readonly ExecutionSceneProvider executionSceneProvider;
        public string ServiceName { get { return "robot/get_info"; } }
        public RobotInfoService(RobotJointProvider p) : this(p, null, null, null, null, null) { }
        public RobotInfoService(RobotJointProvider p, RgbdCaptureProvider rgbd)
            : this(p, rgbd, null, null, null, null) { }
        public RobotInfoService(
            RobotJointProvider p,
            RgbdCaptureProvider rgbd,
            SceneOccupancyProvider occupancy,
            RobotGripperController gripper,
            Tool0CalibrationProvider tool0Calibration = null,
            ExecutionSceneProvider executionScene = null)
        {
            provider = p;
            rgbdProvider = rgbd;
            sceneOccupancyProvider = occupancy;
            gripperController = gripper;
            tool0CalibrationProvider = tool0Calibration;
            executionSceneProvider = executionScene;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null) return ResponseMessage.Fail(request, "RobotJointProvider is null.");
            RobotInfoData data = new RobotInfoData
            {
                runtime_environment = Application.isEditor
                    ? ExecutionSceneProvider.RuntimeEnvironment
                    : "unity_player_simulation",
                ros_joint_names = provider.RosJointNames,
                rgbd_available = rgbdProvider != null && rgbdProvider.EnsureReady(),
                scene_observation_lease_available =
                    rgbdProvider != null && rgbdProvider.EnsureReady(),
                scene_occupancy_snapshot_available =
                    sceneOccupancyProvider != null &&
                    sceneOccupancyProvider.EnsureReady(),
                frozen_grasp_association_available =
                    executionSceneProvider != null && executionSceneProvider.EnsureReady(),
                execution_scene_monitor_available =
                    executionSceneProvider != null && executionSceneProvider.EnsureReady(),
                gripper_available = gripperController != null && gripperController.IsReady,
                tool0_runtime_observation_available =
                    tool0CalibrationProvider != null && tool0CalibrationProvider.EnsureReady(),
            };
            return ResponseMessage.Ok(request, JsonUtility.ToJson(data));
        }
    }
}
