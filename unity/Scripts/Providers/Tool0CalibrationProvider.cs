// Read-only runtime observation of tool0 and inner-finger geometry.
//
// The observation is intentionally independent of the VLG candidate and scene
// objects.  ROS compares this Unity articulation result with MoveIt FK at the
// exact same measured joint state.  Multiple distinct poses are required before
// the runtime calibration gate can pass.
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class Tool0CalibrationProvider : MonoBehaviour
    {
        public const int ProtocolSchemaVersion = 1;
        public const string ServiceName = "calibration/sample_tool0";
        public const string GeometrySource = "unity_articulation_runtime_transforms";

        [SerializeField] private RobotJointProvider jointProvider;
        [SerializeField] private RobotStatusProvider statusProvider;
        [SerializeField] private RobotGripperController gripperController;
        [SerializeField] private Transform baseLink;
        [SerializeField] private string baseLinkPath = "ur3_with_gripper/world/base_link";

        private string runtimeSessionId;

        private void Awake()
        {
            runtimeSessionId = Guid.NewGuid().ToString("N");
            ResolveReferences();
        }

        public bool EnsureReady()
        {
            ResolveReferences();
            return baseLink != null && jointProvider != null && jointProvider.EnsureReady() &&
                statusProvider != null && gripperController != null && gripperController.EnsureReady();
        }

        // Shared by execution safety services so every receipt is scoped to the
        // exact Unity Play session used by runtime tool0 calibration.
        public string CurrentRuntimeSessionId
        {
            get { return RuntimeSessionId(); }
        }

        public Tool0CalibrationSampleData Capture(Tool0CalibrationSampleRequestData request)
        {
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("schema_version must be 1.");
            if (!EnsureReady())
                throw new InvalidOperationException("tool0 calibration references are not ready.");

            RobotStatusData robotStatus = statusProvider.GetStatus();
            GripperStatusData gripperStatus = gripperController.GetStatus();
            if (!robotStatus.ready || robotStatus.error || robotStatus.moving)
                throw new InvalidOperationException("robot must be ready, error-free, and stationary.");
            if (!gripperStatus.ready || gripperStatus.moving || gripperStatus.attached)
                throw new InvalidOperationException("gripper must be ready, stationary, and detached.");

            JointStateData joints = jointProvider.GetJointState();
            Transform tool0;
            Transform leftFinger;
            Transform rightFinger;
            if (!gripperController.TryGetCalibrationTransforms(
                out tool0, out leftFinger, out rightFinger))
                throw new InvalidOperationException("tool0 calibration transforms are unavailable.");

            // Physics and Transform state are sampled in one Unity main-thread
            // request; no FixedUpdate can interleave these values.
            Physics.SyncTransforms();
            Vector3 toolPosition = RgbdGeometry.ToRosFluPoint(baseLink, tool0.position);
            Vector3 leftPosition = RgbdGeometry.ToRosFluPoint(baseLink, leftFinger.position);
            Vector3 rightPosition = RgbdGeometry.ToRosFluPoint(baseLink, rightFinger.position);
            Vector3 graspCenter = 0.5f * (leftPosition + rightPosition);

            // tool0 local ROS FLU axes correspond to Unity local +Z, -X, +Y.
            Vector3 toolX = RgbdGeometry.ToRosFluDirection(baseLink, tool0.forward).normalized;
            Vector3 toolY = RgbdGeometry.ToRosFluDirection(baseLink, -tool0.right).normalized;
            Vector3 toolZ = RgbdGeometry.ToRosFluDirection(baseLink, tool0.up).normalized;

            return new Tool0CalibrationSampleData
            {
                runtime_session_id = RuntimeSessionId(),
                sample_id = Guid.NewGuid().ToString("N"),
                captured_at_unity_sec = Time.realtimeSinceStartup,
                stable = true,
                joint_names = (string[])joints.joint_names.Clone(),
                joint_positions_rad = (float[])joints.position_rad.Clone(),
                tool_position_base_m = Values(toolPosition),
                tool_rotation_base_row_major = new[]
                {
                    toolX.x, toolY.x, toolZ.x,
                    toolX.y, toolY.y, toolZ.y,
                    toolX.z, toolY.z, toolZ.z,
                },
                left_inner_finger_base_m = Values(leftPosition),
                right_inner_finger_base_m = Values(rightPosition),
                grasp_center_base_m = Values(graspCenter),
                gripper_position = gripperStatus.position,
                robot_last_command_id = robotStatus.last_command_id,
                gripper_last_command_id = gripperStatus.last_command_id,
                geometry_source = GeometrySource,
            };
        }

        private void ResolveReferences()
        {
            if (jointProvider == null) jointProvider = FindObjectOfType<RobotJointProvider>();
            if (statusProvider == null) statusProvider = FindObjectOfType<RobotStatusProvider>();
            if (gripperController == null)
                gripperController = FindObjectOfType<RobotGripperController>();
            if (baseLink == null)
            {
                GameObject value = GameObject.Find(baseLinkPath);
                if (value != null) baseLink = value.transform;
            }
        }

        private string RuntimeSessionId()
        {
            // Awake normally initializes this.  The fallback keeps direct editor
            // test invocation valid without ever reusing a previous Play session.
            if (string.IsNullOrEmpty(runtimeSessionId))
                runtimeSessionId = Guid.NewGuid().ToString("N");
            return runtimeSessionId;
        }

        private static float[] Values(Vector3 value)
        {
            return new[] { value.x, value.y, value.z };
        }
    }
}
