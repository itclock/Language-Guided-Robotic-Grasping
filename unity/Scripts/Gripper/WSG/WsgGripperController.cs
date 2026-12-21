using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Core;

namespace VLA.RobotPlatform.Controllers
{
    // Measured WSG drive/state and native contact execution. The scene facade
    // supplies target discovery, monitor permission and optional collision
    // aborts. Geometric-distance attachment is never a fallback.
    [DefaultExecutionOrder(-1000)]
    public sealed class WsgGripperController : MonoBehaviour
    {
        public const string GripperModel = "WSG-50-110-flat-pad";
        public const float MaximumOpeningM = .115f;
        public const string ToolFrameId = "tool0", ToolCoordinateConvention = "ros_flu";
        public const string GraspCenterReference = "midpoint_between_visible_inner_pad_faces_at_measured_travel";
        public const string ToolAxisCalibrationId = WsgToolAxisEvidence.ProfileId;
        public const string ToolAxisCalibrationStatus = WsgToolAxisEvidence.Status;
        public const string ContactPolicy = "finite_visible_pad_same_body_20_steps";
        public const bool ContactExecutionSupported = false;
        public const float ClosureSpeedMPerSec = .009f;
        public const float OpeningSpeedMPerSec = .01f;
        const float OpeningSlowTailM = .001f;
        public const float MaximumPadPenetrationM = .0008f;
        const double QuietSeconds = .4, MaximumObservationGap = .25;
        const float QuietRateMPerSec = .0001f, QuietExcursionM = .00002f;
        // Endpoint error under finger self-weight is not quiet drift
        // and never counts as a positive gap for contact permission.
        public const float PositionToleranceM = .00005f;

        WsgJointPair pair;
        BoxCollider leftPad, rightPad;
        Transform root, tool, leftReference, rightReference;
        Func<string> sessionProvider;
        string runtimeSession, fault = "", message = "not bound";
        long sequence, commandId;
        float leftMeasured, rightMeasured, leftTarget, rightTarget, goal, commandPosition;
        float quietLeft, quietRight;
        double lastWall = -1, quietWall = -1, quietFixed = -1;
        double commandDeadline = -1;
        // BEGIN sampling-gap observation fields (not motion or contact state).
        int lastPhysicsFrame = -1, commandGc0, commandGc1, commandGc2;
        double lastPhysicsFixed = -1, commandObservationStart = -1;
        bool samplingGapLogged;
        // END sampling-gap observation fields.
        bool preparedStep, subscribed, pending;
        WsgContactCommand contactCommand;
        Func<bool> idleObservationPermission;
        Action pendingMotionPermission;
        internal void BindPendingMotionPermission(Action permission)
        {
            WsgJointPair.Need(permission!=null && pendingMotionPermission==null,"WSG_PENDING_PERMISSION_BIND_ONCE");
            pendingMotionPermission=permission;
        }
        internal int IdleSampleEpochCount {get;private set;}
        internal void BindIdleObservationPermission(Func<bool> permission)
        {
            WsgJointPair.Need(permission != null && idleObservationPermission == null, "WSG_IDLE_PERMISSION_BIND_ONCE");
            idleObservationPermission = permission;
        }
        WsgStoppedFaultObservation stoppedFaultObservation;

        public Func<GameObject, string> AttachmentValidator { private get; set; }
        public long LastCommandId => commandId;
        public float CommandedPosition => commandPosition;
        public GameObject AttachedObject => contactCommand != null && contactCommand.Held ? contactCommand.Target : null;
        public bool QualityPendingLift => contactCommand != null && contactCommand.QualityPendingLift;
        public bool IsClosingFor(GameObject value) => contactCommand != null && contactCommand.IsClosingFor(value);
        public bool IsQualityPendingFor(GameObject value) => contactCommand != null && contactCommand.IsQualityPendingFor(value);
        public Transform RobotRoot => root;
        public bool IsReady => EnsureReady();
        public float ContactCommandTimeoutSec => WsgJointPair.TravelM / ClosureSpeedMPerSec + 2.5f;
        internal WsgContactCommand ContactCommand => contactCommand;

        public static float[] ApproachAxisTool0Flu() => new[] { 0f, 0f, 1f };
        public static float[] ClosingAxisTool0FluUndirected() => new[] { 1f, 0f, 0f };
        public static float[] BinormalAxisTool0FluUndirected() => new[] { 0f, 1f, 0f };

        public void Bind(ArticulationBody left, ArticulationBody right, BoxCollider leftCap,
                         BoxCollider rightCap, Transform robotRoot, Transform tool0,
                         Func<string> currentRuntimeSession)
        {
            WsgJointPair.Need(pair == null && currentRuntimeSession != null &&
                leftCap != null && rightCap != null && leftCap != rightCap &&
                robotRoot != null && tool0 != null, "WSG_EXPLICIT_BINDINGS_REQUIRED_ONCE");
            var candidate = new WsgJointPair(left, right);
            candidate.Read(out var l, out var r);
            string session = currentRuntimeSession();
            WsgJointPair.Need(!string.IsNullOrWhiteSpace(session) && session.Length <= 128,
                             "WSG_RUNTIME_SESSION_REQUIRED");
            WsgJointPair.Need(leftCap.GetComponentInParent<ArticulationBody>() == left &&
                             rightCap.GetComponentInParent<ArticulationBody>() == right &&
                             left.transform.IsChildOf(robotRoot) && right.transform.IsChildOf(robotRoot) &&
                             (tool0 == robotRoot || tool0.IsChildOf(robotRoot)), "WSG_BINDING_OWNERSHIP_MISMATCH");
            pair = candidate; leftPad = leftCap; rightPad = rightCap;
            root = robotRoot; tool = tool0; sessionProvider = currentRuntimeSession; runtimeSession = session;
            leftMeasured = leftTarget = l; rightMeasured = rightTarget = r;
            commandPosition = 1f-Mathf.Min(l,r)/WsgJointPair.TravelM;
            leftReference = Reference(leftPad, "left_pad_reference");
            rightReference = Reference(rightPad, "right_pad_reference");
            message = "awaiting native physics sample";
            if (isActiveAndEnabled) Subscribe();
        }

        static Transform Reference(BoxCollider cap, string label)
        {
            var value = new GameObject(label).transform;
            value.SetParent(cap.transform, false);
            value.localPosition = cap.center - Vector3.forward * (cap.size.z * .5f);
            return value;
        }

        void Subscribe()
        { if (!subscribed) { WsgPostPhysics.Add(BeforePhysics, AfterPhysics); subscribed = true; } }
        void OnEnable() { if (pair != null) Subscribe(); }
        void OnDisable()
        {
            if (subscribed) { WsgPostPhysics.Remove(AfterPhysics); subscribed = false; }
            preparedStep = false;
            if (pair != null) StopAndHold();
        }
        void OnDestroy()
        {
            DisposeContactCommand();
            foreach (var reference in new[] { leftReference, rightReference })
                if (reference != null) Destroy(reference.gameObject);
        }

        void BeforePhysics()
        {
            if (pair == null || fault != "") return;
            try
            {
                WsgJointPair.Need(Time.fixedDeltaTime == .005f, "WSG_NATIVE_5MS_STEP_REQUIRED");
                WsgJointPair.Need(!preparedStep, "WSG_PREVIOUS_NATIVE_PHASE_NOT_COMPLETED");
                double wall = Time.realtimeSinceStartupAsDouble;
                if (lastWall >= 0 && wall >= lastWall && wall-lastWall > MaximumObservationGap &&
                    !pending && contactCommand == null && idleObservationPermission != null &&
                    sessionProvider() == runtimeSession && idleObservationPermission())
                {
                    string stopError = pair.StopBestEffort();
                    WsgJointPair.Need(stopError == "", "WSG_IDLE_RESAMPLE_STOP_FAILED: " + stopError);
                    Debug.LogWarning("WSG_IDLE_SAMPLE_EPOCH_RESTARTED gap=" + (wall-lastWall));
                    lastWall = quietWall = quietFixed = -1;
                    IdleSampleEpochCount++;
                }
                if (lastWall >= 0) WsgJointPair.Need(wall >= lastWall && wall - lastWall <= MaximumObservationGap,
                                                    "WSG_STALE_OR_REVERSED_PHYSICS_SAMPLE");
                WsgJointPair.Need(!pending || wall <= commandDeadline, "WSG_POSITION_COMMAND_TIMEOUT");
                WsgJointPair.Need(sessionProvider() == runtimeSession, "WSG_RUNTIME_SESSION_CHANGED");
                pair.Validate(); preparedStep = true;
                if(pending)pendingMotionPermission?.Invoke();
                if (contactCommand != null && !contactCommand.Terminal)
                    contactCommand.BeginPhysicsStep(sequence + 1);
                else if (pending)
                {
                    leftTarget = NextPositionTarget(leftTarget, goal);
                    rightTarget = NextPositionTarget(rightTarget, goal);
                    pair.WriteTargets(leftTarget, rightTarget);
                }
            }
            catch (Exception error) { Fault(error.Message, "before_native"); }
        }

        void AfterPhysics()
        {
            if (stoppedFaultObservation != null && fault != "")
            {
                try
                {
                    WsgJointPair.Need(contactCommand == null && !pending && sessionProvider() == runtimeSession,
                        "WSG_STOP_RECOVERY_CONTEXT_CHANGED");
                    if (!stoppedFaultObservation.Observe(pair)) return;
                    Debug.LogWarning("WSG_EXPLICIT_STOP_RECOVERED: " + fault);
                    leftMeasured = stoppedFaultObservation.LeftM; rightMeasured = stoppedFaultObservation.RightM;
                    quietWall = stoppedFaultObservation.QuietWall; quietFixed = stoppedFaultObservation.QuietFixed;
                    quietLeft = leftMeasured; quietRight = rightMeasured;
                    lastWall = Time.realtimeSinceStartupAsDouble; sequence++;
                    lastPhysicsFrame = Time.frameCount; lastPhysicsFixed = Time.fixedTimeAsDouble; // sampling-gap observation
                    stoppedFaultObservation = null; fault = "";
                    message = "explicit stop measured quiet; old command disposed; scene monitor unchanged";
                }
                catch (Exception error)
                { stoppedFaultObservation = null; fault += "; stop_observation=" + error.Message; }
                return;
            }
            if (pair == null || fault != "" || !preparedStep) return;
            preparedStep = false;
            try
            {
                pair.Read(out var left, out var right);
                double wall = Time.realtimeSinceStartupAsDouble;
                if (lastWall >= 0) WsgJointPair.Need(wall >= lastWall && wall - lastWall <= MaximumObservationGap,
                                                    "WSG_STALE_OR_REVERSED_PHYSICS_SAMPLE");
                bool quiet = sequence > 0 && Mathf.Abs(left-leftMeasured) / .005f <= QuietRateMPerSec &&
                             Mathf.Abs(right-rightMeasured) / .005f <= QuietRateMPerSec;
                if (quietWall >= 0 && (Mathf.Abs(left-quietLeft) > QuietExcursionM ||
                                       Mathf.Abs(right-quietRight) > QuietExcursionM)) quiet = false;
                if (!quiet) { quietWall = quietFixed = -1; }
                else if (quietWall < 0)
                { quietWall = wall; quietFixed = Time.fixedTimeAsDouble; quietLeft = left; quietRight = right; }
                leftMeasured = left; rightMeasured = right; lastWall = wall; sequence++;
                lastPhysicsFrame = Time.frameCount; lastPhysicsFixed = Time.fixedTimeAsDouble; // sampling-gap observation
                if (contactCommand != null && !contactCommand.Terminal)
                {
                    contactCommand.CompletePhysicsStep();
                    if (contactCommand.FaultReason != "")
                    { Fault(contactCommand.FaultReason); return; }
                    pending = !contactCommand.Held && !contactCommand.Terminal &&
                              !contactCommand.QualityPendingLift;
                    if(contactCommand.Terminal)commandDeadline=-1;
                    message = contactCommand.LastObservation;
                }
                if (commandId == 0) message = "measured ready; no contact command active";
                if (pending && contactCommand == null && leftTarget == goal && rightTarget == goal &&
                    Mathf.Abs(left-goal) <= PositionToleranceM && Mathf.Abs(right-goal) <= PositionToleranceM && IsQuiet())
                { pending = false; commandDeadline = -1; message = "position reached; no attachment requested"; }
            }
            catch (Exception error) { Fault(error.Message, "after_native"); }
        }

        static float NextPositionTarget(float current, float target)
        {
            // Opening only. Normal contact closure uses 9mm/s; bounded
            // reacquisition uses the slower rate in WsgAsymmetricClosureGuard.
            float tailStart = target-OpeningSlowTailM;
            bool fastOpening = current < tailStart;
            float speed = fastOpening ? OpeningSpeedMPerSec : ClosureSpeedMPerSec;
            float next = Mathf.MoveTowards(current, target, speed*Time.fixedDeltaTime);
            if (fastOpening) next = Mathf.Min(next, tailStart);
            return next;
        }

        bool IsQuiet() => quietWall >= 0 && Time.realtimeSinceStartupAsDouble - quietWall >= QuietSeconds &&
                          Time.fixedTimeAsDouble - quietFixed >= QuietSeconds;
        void Update()
        {
            // A paused/stalled fixed loop cannot keep applying a pending
            // command forever merely because AfterPhysics has not resumed.
            if (pending && Time.realtimeSinceStartupAsDouble > commandDeadline)
                Fault("WSG_POSITION_COMMAND_TIMEOUT");
            if (contactCommand != null && !contactCommand.Terminal)
            {
                if (lastWall >= 0 && Time.realtimeSinceStartupAsDouble - lastWall > MaximumObservationGap)
                { Fault("WSG_STALE_OR_REVERSED_PHYSICS_SAMPLE", "render_update"); return; }
                contactCommand.CheckWallDeadline();
                if (contactCommand.FaultReason != "") Fault(contactCommand.FaultReason);
            }
        }
        void Fault(string reason, string samplePhase = "other")
        {
            double faultWall = Time.realtimeSinceStartupAsDouble; // sampling-gap observation
            string stop = pair == null ? "" : pair.StopBestEffort();
            if (contactCommand != null && !contactCommand.Terminal) contactCommand.Abort(reason);
            pending = preparedStep = false; commandDeadline = -1; fault = reason;
            if (stop != "") fault += "; jaw_stop=" + stop;
            if (contactCommand != null)
            {
                if (contactCommand.StopError != "") fault += "; contact_stop=" + contactCommand.StopError;
                if (contactCommand.RevokeError != "") fault += "; auxiliary_revoke=" + contactCommand.RevokeError;
            }
            message = "WSG_FAULT: " + fault;
            if (reason == "WSG_STALE_OR_REVERSED_PHYSICS_SAMPLE") ReportSamplingGap(samplePhase, faultWall); // sampling-gap observation
            Debug.LogWarning(message);
        }

        // BEGIN sampling-gap observation methods.
        // Three GC reads per accepted command, never per physics step. Counts
        // are correlation only; they do not prove that GC caused a wall stall.
        void SnapshotCommandObservation()
        {
            commandObservationStart = Time.realtimeSinceStartupAsDouble;
            commandGc0 = GC.CollectionCount(0); commandGc1 = GC.CollectionCount(1); commandGc2 = GC.CollectionCount(2);
            samplingGapLogged = false;
        }

        void ReportSamplingGap(string phase, double wall)
        {
            if (samplingGapLogged) return;
            samplingGapLogged = true;
            // Fault has already stopped the jaws and revoked an active contact
            // command before this one bounded log. No scene/profiler query.
            Debug.LogFormat(LogType.Warning, LogOption.NoStacktrace, null,
                "WSG_SAMPLING_GAP: phase={0}; runtime={1}; command={2}; sequence={3}; " +
                "gap_ms={4:F3}; last_wall={5:F6}; fault_wall={6:F6}; " +
                "last_physics_frame={7}; current_frame={8}; fixed_gap_ms={9:F3}; " +
                "frame_unscaled_ms={10:F3}; command_age_sec={11:F6}; " +
                "gc_since_command=[{12},{13},{14}]; limit_ms=250; diagnostic_only=true",
                phase, runtimeSession, commandId, sequence, (wall-lastWall)*1000.0, lastWall, wall,
                lastPhysicsFrame, Time.frameCount, (Time.fixedTimeAsDouble-lastPhysicsFixed)*1000.0,
                Time.unscaledDeltaTime*1000.0, commandObservationStart < 0 ? -1 : wall-commandObservationStart,
                GC.CollectionCount(0)-commandGc0, GC.CollectionCount(1)-commandGc1, GC.CollectionCount(2)-commandGc2);
        }
        // END sampling-gap observation methods.

        public bool EnsureReady()
        {
            if (pair == null || fault != "" || !isActiveAndEnabled || sequence == 0) return false;
            try
            {
                pair.Validate();
                return sessionProvider() == runtimeSession && leftPad != null && rightPad != null &&
                       leftPad.enabled && rightPad.enabled && !leftPad.isTrigger && !rightPad.isTrigger &&
                       Time.realtimeSinceStartupAsDouble - lastWall <= MaximumObservationGap;
            }
            catch { return false; }
        }

        public void SetPosition(float position, long id, bool attachTarget, string expectedObjectHandle)
        {
            ValidateCommand(position, id);
            // Deliberate capability refusal. Native target discovery, carried
            // sweep and the scene monitor are not yet wired to this controller.
            WsgJointPair.Need(!attachTarget, "WSG_CONTACT_EXECUTION_NOT_INTEGRATED");
            WsgJointPair.Need(contactCommand == null || contactCommand.Terminal ||
                              (!attachTarget && contactCommand.QualityPendingLift),
                              "WSG_CONTACT_COMMAND_ALREADY_ACTIVE");
            DisposeContactCommand();
            float nextGoal = WsgJointPair.Metres(WsgJointPair.TravelM * (1f-position));
            pair.Read(out var left, out var right);
            leftTarget = WsgJointPair.Metres(pair.Left.xDrive.target);
            rightTarget = WsgJointPair.Metres(pair.Right.xDrive.target); goal = nextGoal;
            commandPosition = position; commandId = id; pending = true;
            commandDeadline = Time.realtimeSinceStartupAsDouble + ContactCommandTimeoutSec;
            quietWall = quietFixed = -1; message = "position command pending; attachment disabled";
            SnapshotCommandObservation(); // sampling-gap observation
        }

        void ValidateCommand(float position, long id)
        {
            WsgJointPair.Need(EnsureReady(), "WSG_NOT_READY");
            WsgJointPair.Need(WsgJointPair.Finite(position) && position >= 0f && position <= 1f && id > commandId,
                             "WSG_NEW_FINITE_NORMALIZED_COMMAND_REQUIRED");
        }

        // Same native sampling, measured status and command ownership as normal
        // SetPosition. The scene facade supplies the frozen identity, actual
        // arm stop, auxiliary carry and monitor callbacks for this entry.
        internal void BeginContactCommand(float position, long id, string expectedObjectHandle,
            IWsgTargetSurfaceResolver resolver, Collider palm, IEnumerable<Collider> backing,
            IEnumerable<Collider> environment, Mesh visiblePad, Action stopArmAndHold,WsgCarryContext payloadCarry=null,
            WsgContactEnvironment sceneEnvironmentContext=null,bool collisionAbortEnabled=true)
        {
            ValidateCommand(position, id);
            WsgJointPair.Need(Application.isEditor && Application.isPlaying && !pending && contactCommand == null,
                             "WSG_FRESH_IDLE_EDITOR_CONTACT_COMMAND_REQUIRED");
            float nextGoal = WsgJointPair.Metres(WsgJointPair.TravelM * (1f-position));
            var next = new WsgContactCommand(pair, leftPad, rightPad, palm, backing, environment,
                visiblePad, root.GetComponentsInChildren<ArticulationBody>(true).Single(body => body.isRoot), resolver, nextGoal,
                expectedObjectHandle, AttachmentValidator, stopArmAndHold,payloadCarry,sceneEnvironmentContext,
                collisionAbortEnabled);
            contactCommand = next; goal = nextGoal; commandPosition = position; commandId = id;
            pending = true; commandDeadline = Time.realtimeSinceStartupAsDouble + ContactCommandTimeoutSec;
            quietWall = quietFixed = -1; message = "native bilateral contact command pending";
            SnapshotCommandObservation(); // sampling-gap observation
        }

        internal void ReleaseContactCommand()
        {
            WsgJointPair.Need(contactCommand != null && contactCommand.Held && fault == "",
                             "WSG_CONTACT_COMMAND_NOT_HELD");
            try { contactCommand.Release(); }
            catch (Exception error) { Fault(error.Message); throw; }
            pending = false; commandDeadline = -1;
            message = contactCommand.LastObservation; DisposeContactCommand();
        }

        void DisposeContactCommand()
        {
            if (contactCommand == null) return;
            try { contactCommand.Dispose(); contactCommand = null; }
            catch (Exception error)
            { fault = "WSG_CONTACT_CLEANUP_INCOMPLETE: " + error.Message; Debug.LogWarning(fault); }
        }

        public void StopAndHold()
        {
            string error = pair == null ? "" : pair.StopBestEffort();
            if (contactCommand != null && !contactCommand.Terminal) contactCommand.Cancel();
            if (contactCommand != null && (contactCommand.StopError != "" || contactCommand.RevokeError != ""))
                error += contactCommand.StopError + contactCommand.RevokeError;
            DisposeContactCommand();
            pending = false; commandDeadline = -1; quietWall = quietFixed = -1;
            message = error == "" ? "stopped; awaiting measured quiet" : "WSG_STOP_INCOMPLETE: " + error;
            if (error != "") fault = message;
            if (error == "" && fault != "" && contactCommand == null && pair != null)
                stoppedFaultObservation = new WsgStoppedFaultObservation();
        }

        public GripperStatusData GetStatus()
        {
            bool ready = EnsureReady();
            Vector3 offset = ready ? tool.InverseTransformPoint((leftReference.position+rightReference.position)*.5f) : Vector3.zero;
            var attached = AttachedObject;
            return new GripperStatusData {
                ready = ready, moving = !ready || (pending && !QualityPendingLift) || !IsQuiet(), position = commandPosition,
                last_command_id = commandId, attached = attached != null,
                attached_object_handle = attached == null ? "" : SceneObjectHandleRegistry.GetOrCreate(attached), attached_object = "",
                gripper_model = GripperModel, max_opening_m = MaximumOpeningM,
                tool_frame_id = ToolFrameId, tool_coordinate_convention = ToolCoordinateConvention,
                grasp_center_reference = GraspCenterReference, grasp_center_is_opening_dependent = true,
                grasp_center_from_tool0_flu_m = ready ? new[] { offset.z, -offset.x, offset.y } : null,
                approach_axis_tool0_flu = ApproachAxisTool0Flu(), closing_axis_tool0_flu_undirected = ClosingAxisTool0FluUndirected(),
                binormal_axis_tool0_flu_undirected = BinormalAxisTool0FluUndirected(),
                tool_axis_calibration_id = ToolAxisCalibrationId, tool_axis_calibration_status = ToolAxisCalibrationStatus,
                contact_policy = ContactPolicy, maximum_pad_penetration_m = MaximumPadPenetrationM,
                contact_command_timeout_sec = ContactCommandTimeoutSec,
                runtime_session_id = runtimeSession ?? "", jaw_state_schema = 1,
                jaw_measurement_sequence = sequence,
                jaw_joint_names = new[] { "wsg_finger_joint", "wsg_left_finger_joint" },
                jaw_positions_m = ready ? new[] { rightMeasured, leftMeasured } : null,
                closure_speed_m_sec = ClosureSpeedMPerSec,
                contact_execution_supported = ContactExecutionSupported,
                message = fault == "" ? message : "WSG_FAULT: " + fault,
            };
        }

        public bool TryGetCalibrationTransforms(out Transform tool0, out Transform left, out Transform right)
        { bool ready = EnsureReady(); tool0 = ready ? tool : null; left = ready ? leftReference : null; right = ready ? rightReference : null; return ready; }
        public bool IsAttachedTo(GameObject value) => value != null && AttachedObject == value;
        public bool TryGetAttachedCenterWorld(GameObject value, out Vector3 centerWorld)
        { bool attached = IsAttachedTo(value); centerWorld = attached ? value.transform.position : Vector3.zero; return attached; }
        public bool ValidateAttachedContact(out string reason)
        {
            if (contactCommand == null) { reason = "WSG_CONTACT_EXECUTION_NOT_INTEGRATED"; return false; }
            bool valid = contactCommand.ValidateHeld(out reason);
            if (!valid && contactCommand.FaultReason != "") Fault(contactCommand.FaultReason);
            return valid;
        }
    }
}
