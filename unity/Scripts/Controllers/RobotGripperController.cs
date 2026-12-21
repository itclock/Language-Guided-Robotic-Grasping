using System;
using UnityEngine;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Controllers
{
    // Preserve the current scene/service component type while delegating to
    // WSG runtime. Only native bilateral contact can authorize attachment.
    public sealed class RobotGripperController : MonoBehaviour
    {
        public const string GripperModel = WsgGripperController.GripperModel;
        public const float MaximumOpeningM = WsgGripperController.MaximumOpeningM;
        public const string ToolFrameId = WsgGripperController.ToolFrameId;
        public const string ToolCoordinateConvention = WsgGripperController.ToolCoordinateConvention;
        public const string GraspCenterReference = WsgGripperController.GraspCenterReference;
        public const string ToolAxisCalibrationId = WsgGripperController.ToolAxisCalibrationId;
        public const string ToolAxisCalibrationStatus = WsgGripperController.ToolAxisCalibrationStatus;
        public const string ContactPolicy = WsgGripperController.ContactPolicy;

        [SerializeField] private ArticulationBody leftJoint, rightJoint;
        [SerializeField] private BoxCollider leftPad, rightPad;
        [SerializeField] private Transform robotRoot, tool0;
        [SerializeField] private Tool0CalibrationProvider runtimeObservation;
        [SerializeField] private WsgGripperController backend;
        Func<GameObject, string> attachmentValidator;
        bool bound, initialStateApplied;
        [SerializeField] private bool enableNativeContact;
        [SerializeField] private bool runtimeCollisionAbortEnabled = false;
        [SerializeField] private bool initializeOpenOnPlay = true;
        string contactEntryError = "";
        WsgRuntimeContactBinding contactBinding;
        string bindingMessage = "WSG_SCENE_BINDINGS_REQUIRED";

        public Func<GameObject, string> AttachmentValidator
        {
            private get => attachmentValidator;
            set { attachmentValidator = value; if (backend != null) backend.AttachmentValidator = value; }
        }
        public long LastCommandId => backend == null ? 0 : backend.LastCommandId;
        public float CommandedPosition => backend == null ? 0 : backend.CommandedPosition;
        public GameObject AttachedObject => backend == null ? null : backend.AttachedObject;
        public bool IsClosingFor(GameObject value) => backend != null && backend.IsClosingFor(value);
        public bool IsQualityPendingFor(GameObject value) => backend != null && backend.IsQualityPendingFor(value);
        public Transform RobotRoot => robotRoot;
        public bool IsReady => EnsureReady();
        public float MaximumPadPenetrationM => WsgGripperController.MaximumPadPenetrationM;
        public float ContactCommandTimeoutSec => WsgJointPair.TravelM / WsgGripperController.ClosureSpeedMPerSec + 2.5f;

        public static float[] ApproachAxisTool0Flu() => WsgGripperController.ApproachAxisTool0Flu();
        public static float[] ClosingAxisTool0FluUndirected() => WsgGripperController.ClosingAxisTool0FluUndirected();
        public static float[] BinormalAxisTool0FluUndirected() => WsgGripperController.BinormalAxisTool0FluUndirected();

        // Initialize only the new simulation session, before plans or contact
        // evidence exist. This is not a live grasp reset or motion command.
        void InitializeOpenState()
        {
            if(initialStateApplied||!initializeOpenOnPlay)return;
            WsgJointPair.Need(Application.isEditor&&Application.isPlaying,
                "WSG_INITIAL_STATE_EDITOR_SIMULATION_ONLY");
            var initial=new WsgJointPair(leftJoint,rightJoint);
            leftJoint.jointPosition=new ArticulationReducedSpace(WsgJointPair.TravelM);
            rightJoint.jointPosition=new ArticulationReducedSpace(WsgJointPair.TravelM);
            leftJoint.jointVelocity=rightJoint.jointVelocity=new ArticulationReducedSpace(0f);
            initial.WriteTargets(WsgJointPair.TravelM,WsgJointPair.TravelM);
            initialStateApplied=true;
        }

        // All provider Awake calls must finish before binding the final Play ID.
        void Start() { Discover(); }
        void OnEnable() { if (backend != null) backend.enabled = true; }
        void OnDisable() { if (backend != null) backend.enabled = false; }

        public void ConfigureBindings(ArticulationBody left, ArticulationBody right,
            BoxCollider leftCap, BoxCollider rightCap, Transform root, Transform tool,
            Tool0CalibrationProvider observation)
        {
            WsgJointPair.Need(!bound && left != null && right != null && left != right &&
                leftCap != null && rightCap != null && root != null && tool != null && observation != null,
                "WSG_EXPLICIT_SCENE_BINDINGS_REQUIRED_ONCE");
            leftJoint = left; rightJoint = right; leftPad = leftCap; rightPad = rightCap;
            robotRoot = root; tool0 = tool; runtimeObservation = observation;
        }

        public bool Discover()
        {
            if(contactEntryError!="")return false;
            if (bound) return EnsureReady();
            if (leftJoint == null || rightJoint == null || leftPad == null || rightPad == null ||
                robotRoot == null || tool0 == null || runtimeObservation == null) return false;
            try
            {
                InitializeOpenState();
                if (backend == null) backend = GetComponent<WsgGripperController>();
                if (backend == null) backend = gameObject.AddComponent<WsgGripperController>();
                backend.Bind(leftJoint, rightJoint, leftPad, rightPad, robotRoot, tool0,
                    () => runtimeObservation.CurrentRuntimeSessionId);
                backend.AttachmentValidator = attachmentValidator;
                backend.BindPendingMotionPermission(() =>
                {
                    var scene=GetComponent<ExecutionSceneProvider>();
                    WsgJointPair.Need(scene!=null,"WSG_SCENE_PERMISSION_UNAVAILABLE");
                    scene.RequireMotionPermitted();
                });
                backend.BindIdleObservationPermission(() =>
                {
                    var scene = GetComponent<ExecutionSceneProvider>();
                    var robot = robotRoot.GetComponent<RobotStatusProvider>();
                    if (scene == null || scene.HasUnfinishedArmedMonitor || robot == null) return false;
                    var status = robot.GetStatus();
                    return status.ready && !status.error && !status.moving;
                });
                bound = true; bindingMessage = "awaiting WSG native sample";
                if (enableNativeContact) ConfigureRuntimeContact();
                return EnsureReady();
            }
            catch (Exception error)
            {
                contactEntryError = bindingMessage = "WSG_SCENE_BINDING_FAILED: " + error.Message;
                if (backend != null) backend.StopAndHold();
                return false;
            }
        }

        public bool EnsureReady() => contactEntryError == "" && bound && backend != null && isActiveAndEnabled && backend.EnsureReady();
        public void StopAndHold() { if (backend != null) backend.StopAndHold(); }
        internal void ConfigureRuntimeContact()
        {
            WsgJointPair.Need(bound && backend != null && contactBinding == null, "WSG_FRESH_RUNTIME_BINDING_REQUIRED");
            var arm = robotRoot.GetComponent<RobotJointController>();
            var scene = GetComponent<ExecutionSceneProvider>();
            WsgJointPair.Need(arm != null && scene != null, "WSG_ACTUAL_ARM_AND_SCENE_CALLBACKS_REQUIRED");
            contactBinding = WsgRuntimeContactBinding.Create(robotRoot, tool0, leftPad, rightPad,
                () => arm.StopAndHold(), scene.RequireMotionPermitted, runtimeCollisionAbortEnabled);
            AttachmentValidator = scene.ValidateBeforeAttachment;
        }
        internal WsgRuntimeContactBinding RuntimeContactBinding => contactBinding;

        public void SetPosition(float position, long id, bool attachTarget = true, string expectedObjectHandle = "")
        {
            WsgJointPair.Need(contactEntryError == "" && bound && backend != null, bindingMessage);
            if (attachTarget && contactBinding != null)
            { contactBinding.Begin(backend, position, id, expectedObjectHandle); return; }
            if (!attachTarget && backend.AttachedObject != null)
            {
                // Release before opening; validate the fresh command first.
                WsgJointPair.Need(backend.IsReady && id > backend.LastCommandId &&
                    WsgJointPair.Finite(position) && position >= 0 && position <= 1, "WSG_NEW_RELEASE_COMMAND_REQUIRED");
                backend.ReleaseContactCommand();
            }
            backend.SetPosition(position, id, attachTarget, expectedObjectHandle);
        }

        public GripperStatusData GetStatus()
        {
            if (bound && backend != null)
            {
                var status = backend.GetStatus();
                status.contact_execution_supported = contactBinding != null && contactEntryError == "";
                if (contactEntryError != "") { status.ready = false; status.moving = true; status.message = contactEntryError; }
                return status;
            }
            return new GripperStatusData {
                ready = false, moving = true, attached = false, attached_object_handle = "", attached_object = "",
                gripper_model = GripperModel, max_opening_m = MaximumOpeningM,
                tool_frame_id = ToolFrameId, tool_coordinate_convention = ToolCoordinateConvention,
                grasp_center_reference = GraspCenterReference, grasp_center_is_opening_dependent = true,
                approach_axis_tool0_flu = ApproachAxisTool0Flu(),
                closing_axis_tool0_flu_undirected = ClosingAxisTool0FluUndirected(),
                binormal_axis_tool0_flu_undirected = BinormalAxisTool0FluUndirected(),
                tool_axis_calibration_id = ToolAxisCalibrationId, tool_axis_calibration_status = ToolAxisCalibrationStatus,
                contact_policy = ContactPolicy, maximum_pad_penetration_m = MaximumPadPenetrationM,
                contact_command_timeout_sec = ContactCommandTimeoutSec, contact_execution_supported = false,
                message = bindingMessage,
            };
        }
        public bool IsAttachedTo(GameObject value) => backend != null && backend.IsAttachedTo(value);
        public bool TryGetCalibrationTransforms(out Transform tool, out Transform left, out Transform right)
        {
            tool = left = right = null;
            return bound && backend != null && backend.TryGetCalibrationTransforms(out tool, out left, out right);
        }
        public bool TryGetAttachedCenterWorld(GameObject value, out Vector3 center)
        {
            center = Vector3.zero;
            return bound && backend != null && backend.TryGetAttachedCenterWorld(value, out center);
        }
        public bool ValidateAttachedContact(out string reason)
        {
            reason = bindingMessage;
            return bound && backend != null && backend.ValidateAttachedContact(out reason);
        }
    }
}
