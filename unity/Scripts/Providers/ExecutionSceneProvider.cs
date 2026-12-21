// Unity-only frozen-grasp association and execution-scene monitor.
//
// Safety boundary:
//   * a client freezes a model candidate before calling this provider;
//   * Unity associates that one pose with physical geometry using only generic
//     distance/corridor/dynamic-body rules (never a name, Tag, class, or GT);
//   * a target-excluded fixed-grid occupancy is produced for MoveIt;
//   * camera, base, target, and all other non-robot colliders are monitored;
//   * the server-bound target may move during contact closure and lift;
//     its identity/shape and the rest of the scene remain checked.
//
// All UnityEngine access happens on UnityRobotServer's main-thread dispatcher.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;

namespace VLA.RobotPlatform.Providers
{
    public class ExecutionSceneProvider : MonoBehaviour
    {
        public const int ProtocolSchemaVersion = 1;
        public const string AssociationServiceName =
            "execution/associate_frozen_grasp";
        public const string BeginMonitorServiceName =
            "execution/begin_scene_monitor";
        public const string CheckMonitorServiceName =
            "execution/check_scene_monitor";
        public const string EndMonitorServiceName =
            "execution/end_scene_monitor";
        public const string GeometrySource =
            "unity_physics_generic_frozen_grasp_association";
        public const string AssociationPolicy =
            "unique_dynamic_rigidbody_in_frozen_parallel_jaw_corridor_v1";
        public const string TrackingScope =
            "camera_base_and_all_enabled_non_robot_nontrigger_colliders_with_server_bound_target_partition";
        public const string AttachedMotionPolicy =
            "server_bound_target_motion_during_contact_closure_or_lift";
        public const string RuntimeEnvironment = "unity_editor_simulation";
        // Prepare installs the complete target-excluded grid and Preflight
        // independently replays it before motion. Keep a bounded two-minute
        // budget for that audited path; Update() still checks the scene every
        // rendered frame and any failure remains sticky.
        public const float MonitorTtlSec = 120f;
        public const float MaximumInternalAuditGapSec = 0.25f;

        private const float AssociationRadiusM = 0.05f;
        private const float AssociationJawMarginM = 0.03f;
        private const float AssociationApproachMarginM = 0.06f;
        private const float AssociationBinormalMarginM = 0.05f;
        private const float CameraPositionToleranceM = 0.0005f;
        private const float CameraRotationToleranceDeg = 0.1f;
        private const float GeometryPositionToleranceM = 0.001f;
        private const float GeometryRotationToleranceDeg = 0.5f;
        private const float GeometrySizeToleranceM = 0.001f;

        [SerializeField] private RgbdCaptureProvider rgbdProvider;
        [SerializeField] private SceneOccupancyProvider occupancyProvider;
        [SerializeField] private Tool0CalibrationProvider tool0Provider;
        [SerializeField] private RobotStatusProvider robotStatusProvider;
        [SerializeField] private RobotGripperController gripperController;
        [SerializeField, Range(1, 64)] private int associationCapacity = 16;
        [SerializeField, Range(1, 64)] private int monitorCapacity = 16;

        private readonly Dictionary<string, AssociationRecord> associations =
            new Dictionary<string, AssociationRecord>(StringComparer.Ordinal);
        private readonly Queue<string> associationOrder = new Queue<string>();
        private readonly Dictionary<string, MonitorRecord> monitors =
            new Dictionary<string, MonitorRecord>(StringComparer.Ordinal);
        private readonly Queue<string> monitorOrder = new Queue<string>();

        private sealed class AssociationRecord
        {
            public string Id;
            public string Receipt;
            public string RuntimeSessionId;
            public string ObjectHandle;
            public GameObject Target;
            public string LeaseId;
            public string FrameId;
            public long SceneRevision;
            public string LeaseReceipt;
            public string SceneFingerprint;
            public int TrackedCount;
            public string OccupancySnapshotId;
            public string OccupancyReceipt;
            public string OccupancySha;
            public string OccupancyProfileId;
            public string CandidateId;
            public string CandidateContractSha;
            public int[] CenterUm;
            public int[] ApproachQ;
            public int[] ClosingQ;
            public int WidthUm;
        }

        private sealed class MonitorRecord
        {
            public string Id;
            public string Receipt;
            public AssociationRecord Association;
            public float IssuedAt;
            public EnvironmentSnapshot Baseline;
            public SceneOccupancyData TargetExcludedOccupancy;
            public long LastSequence;
            public string LastReceipt;
            public bool Active;
            public bool Ended;
            public bool AttachedPhase;
            public bool QualityPendingPhase;
            public bool ContactClosingPhase;
            public string FailureReason;
            public ExecutionSceneMonitorCheckData LastCheck;
            public ExecutionSceneMonitorEndData LastEnd;
            public bool MotionArmed;
            public float LastAuditAt;
            public float MaximumAuditGapSec;
        }

        private sealed class CandidateBody
        {
            public GameObject Value;
            public float Distance;
        }

        private sealed class EnvironmentSnapshot
        {
            public CameraState Camera;
            public PoseState Base;
            public Dictionary<int, ColliderState> Environment;
            public Dictionary<int, ColliderState> Target;
        }

        private sealed class CameraState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public float VerticalFovDeg;
            public float NearClipM;
            public float FarClipM;
            public bool Orthographic;
            public Vector2 LensShift;
        }

        private sealed class PoseState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public Vector3 Scale;
        }

        private sealed class ColliderState
        {
            public Vector3 Position;
            public Quaternion Rotation;
            public Vector3 Scale;
            public Vector3 BoundsCenter;
            public Vector3 BoundsSize;
            public int ShapeIdentity;
            public Vector3 TargetLocalPosition;
            public Quaternion TargetLocalRotation;
        }

        private void Awake() { ResolveReferences(); }

        private void Update()
        {
            // Sticky audit runs independently of TCP requests on every rendered
            // Unity frame.  A transient change cannot be hidden by restoring the
            // scene before the next ROS checkpoint.
            foreach (MonitorRecord record in monitors.Values)
            {
                if (record.Active && !record.Ended)
                    AuditContinuously(record);
            }
        }

        public bool EnsureReady()
        {
            ResolveReferences();
            if (rgbdProvider == null || !rgbdProvider.EnsureReady() ||
                occupancyProvider == null || !occupancyProvider.EnsureReady() ||
                tool0Provider == null || !tool0Provider.EnsureReady() ||
                robotStatusProvider == null ||
                gripperController == null || !gripperController.EnsureReady())
                return false;

            // The lease/occupancy tracker and execution monitor must agree on
            // the exact robot subtree to exclude.  A scene wiring mismatch is
            // unsafe because robot motion could otherwise look like an
            // environment change in one subsystem but not the other.
            return rgbdProvider.OccupancyRobotRoot == gripperController.RobotRoot;
        }

        // Joint-command services call this immediately before every trajectory
        // sample.  With no unfinished VLG monitor it is a no-op, preserving the
        // CROG and diagnostic paths.  Once a monitor begins, however, motion is
        // possible only after a successful checkpoint for the server-observed
        // phase; a sticky audit failure rejects the next command ACK.
        public bool HasUnfinishedArmedMonitor
        {
            get
            {
                foreach (MonitorRecord record in monitors.Values)
                    if (record.MotionArmed && !record.Ended) return true;
                return false;
            }
        }

        public void RequireMotionPermitted()
        {
            MonitorRecord pending = null;
            foreach (MonitorRecord record in monitors.Values)
            {
                if (record.Ended || !record.MotionArmed) continue;
                if (pending != null)
                    throw new InvalidOperationException(
                        "Multiple unfinished execution monitors forbid motion.");
                pending = record;
            }
            if (pending == null) return;

            AuditContinuously(pending);
            if (!pending.Active)
                throw new InvalidOperationException(
                    "Execution scene monitor forbids motion: " +
                    pending.FailureReason + ".");
            if (pending.LastCheck == null || !pending.LastCheck.valid)
                throw new InvalidOperationException(
                    "Execution scene monitor requires a successful checkpoint before motion.");
            string requiredPhase = pending.AttachedPhase || pending.QualityPendingPhase
                ? "attached_lift" : "approach";
            if (pending.LastCheck.phase != requiredPhase)
                throw new InvalidOperationException(
                    "Execution scene monitor requires a successful " +
                    requiredPhase + " checkpoint before motion.");
        }

        public string ValidateBeforeAttachment(GameObject target)
        {
            foreach (MonitorRecord record in monitors.Values)
            {
                if (record.Ended || !record.MotionArmed) continue;
                // Closure can push this same target. Audit its identity/shape
                // and all non-target geometry before any parenting occurs.
                AuditContinuously(record);
                if (!record.Active) return record.FailureReason;
                if (record.Association.Target != target) return "attached_target_mismatch";
                if (record.LastCheck == null || !record.LastCheck.valid ||
                    record.LastCheck.phase != "approach")
                    return "missing_approach_checkpoint";
            }
            return "";
        }

        public FrozenGraspAssociationData AssociateFrozenGrasp(
            AssociateFrozenGraspRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException(
                    "Execution-scene dependencies are unavailable.");
            ValidateAssociationRequest(request);
            RequireCurrentRuntimeSession(request.runtime_session_id);

            CaptureSceneOccupancyRequestData occupancyRequest =
                OccupancyRequestFrom(request);
            occupancyProvider.RequireMatchingOriginalSnapshot(
                occupancyRequest,
                request.occupancy_snapshot_id,
                request.occupancy_receipt_sha256,
                request.occupancy_sha256);

            Vector3 center = Vector3From(request.grasp_center_base_m, "grasp_center_base_m");
            Vector3 approach = UnitVectorFrom(request.approach_base, "approach_base");
            Vector3 closing = UnitVectorFrom(request.closing_base, "closing_base");
            float orthogonality = Mathf.Abs(Vector3.Dot(approach, closing));
            if (orthogonality > 0.1f)
                throw new ArgumentException(
                    "approach_base and closing_base must be approximately orthogonal.");
            // Remove small model/numeric drift before applying the physical
            // corridor and before constructing the cross-language receipt.
            closing = (closing - approach * Vector3.Dot(approach, closing)).normalized;
            if (!IsFinite(request.gripper_width_m) ||
                request.gripper_width_m < 0.005f ||
                request.gripper_width_m > RobotGripperController.MaximumOpeningM)
                throw new ArgumentException("gripper_width_m is outside 0.005.." + RobotGripperController.MaximumOpeningM.ToString("R", CultureInfo.InvariantCulture) + " m.");

            GameObject target = AssociatePhysicalBody(
                center, approach, closing, request.gripper_width_m);
            string objectHandle = SceneObjectHandleRegistry.GetOrCreate(target);
            string associationId = "assoc-" + Guid.NewGuid().ToString("N");
            int[] centerUm = Quantize(center);
            int[] approachQ = Quantize(approach);
            int[] closingQ = Quantize(closing);
            int widthUm = Quantize(request.gripper_width_m);
            string candidateContract = CandidateContractSha256(
                request.candidate_id, centerUm, approachQ, closingQ, widthUm);
            string receipt = AssociationReceiptSha256(
                associationId,
                request,
                candidateContract,
                objectHandle);

            AssociationRecord record = new AssociationRecord
            {
                Id = associationId,
                Receipt = receipt,
                RuntimeSessionId = request.runtime_session_id,
                ObjectHandle = objectHandle,
                Target = target,
                LeaseId = request.lease_id,
                FrameId = request.frame_id,
                SceneRevision = request.scene_revision,
                LeaseReceipt = request.lease_receipt_sha256,
                SceneFingerprint = request.scene_fingerprint_sha256,
                TrackedCount = request.tracked_collision_geometry_count,
                OccupancySnapshotId = request.occupancy_snapshot_id,
                OccupancyReceipt = request.occupancy_receipt_sha256,
                OccupancySha = request.occupancy_sha256,
                OccupancyProfileId = request.occupancy_profile_id,
                CandidateId = request.candidate_id,
                CandidateContractSha = candidateContract,
                CenterUm = centerUm,
                ApproachQ = approachQ,
                ClosingQ = closingQ,
                WidthUm = widthUm,
            };
            RememberAssociation(record);
            return AssociationResponse(record);
        }

        public ExecutionSceneMonitorData BeginMonitor(
            BeginExecutionSceneMonitorRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException(
                    "Execution-scene dependencies are unavailable.");
            ValidateBeginRequest(request);
            RequireCurrentRuntimeSession(request.runtime_session_id);
            AssociationRecord association = RequireAssociation(
                request.association_id,
                request.object_handle,
                request.association_receipt_sha256,
                request.runtime_session_id);
            if (gripperController.AttachedObject != null)
                throw new InvalidOperationException(
                    "Execution monitor must begin before any object is attached.");

            // Revalidate both the original lease and its all-collider occupancy
            // immediately before sealing the execution baseline.
            occupancyProvider.RequireMatchingOriginalSnapshot(
                OccupancyRequestFrom(association),
                association.OccupancySnapshotId,
                association.OccupancyReceipt,
                association.OccupancySha);
            string monitorId = "mon-" + Guid.NewGuid().ToString("N");
            SceneOccupancyData targetExcluded = occupancyProvider.CaptureTargetExcluded(
                OccupancyRequestFrom(association),
                association.Target,
                monitorId,
                association.Id,
                association.Receipt,
                association.ObjectHandle);
            Physics.SyncTransforms();
            EnvironmentSnapshot baseline = CaptureEnvironment(association.Target);
            if (baseline.Target.Count != targetExcluded.excluded_collision_geometry_count)
                throw new InvalidOperationException(
                    "Associated target geometry changed while sealing monitor baseline.");

            string monitorReceipt = MonitorReceiptSha256(
                monitorId, association, baseline, targetExcluded);
            MonitorRecord record = new MonitorRecord
            {
                Id = monitorId,
                Receipt = monitorReceipt,
                Association = association,
                IssuedAt = Time.realtimeSinceStartup,
                Baseline = baseline,
                TargetExcludedOccupancy = targetExcluded,
                LastSequence = 0,
                LastReceipt = monitorReceipt,
                Active = true,
                Ended = false,
                AttachedPhase = false,
                QualityPendingPhase = false,
                FailureReason = "",
                MotionArmed = false,
                LastAuditAt = Time.realtimeSinceStartup,
                MaximumAuditGapSec = 0f,
            };
            RememberMonitor(record);
            return MonitorResponse(record);
        }

        public ExecutionSceneMonitorCheckData CheckMonitor(
            CheckExecutionSceneMonitorRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException(
                    "Execution-scene dependencies are unavailable.");
            ValidateCheckRequest(request);
            MonitorRecord record = RequireMonitor(
                request.runtime_session_id,
                request.monitor_id,
                request.monitor_receipt_sha256);
            RequireRollingRequest(
                record,
                request.expected_sequence,
                request.previous_check_receipt_sha256);
            if (record.Ended)
                throw new InvalidOperationException("Execution scene monitor has ended.");
            if (request.arm_motion && !record.MotionArmed)
                RequireNoOtherArmedMonitor(record);

            AuditContinuously(record);
            ExecutionSceneMonitorCheckData result = Evaluate(
                record, request.expected_sequence, request.phase, request.arm_motion);
            record.LastSequence = result.sequence;
            record.LastReceipt = result.check_receipt_sha256;
            record.LastCheck = result;
            if (result.valid && request.arm_motion && !record.MotionArmed)
            {
                record.MotionArmed = true;
                record.LastAuditAt = Time.realtimeSinceStartup;
                record.MaximumAuditGapSec = 0f;
                result.motion_interlock_armed = true;
                result.internal_audit_continuous = true;
                result.maximum_internal_audit_gap_sec_observed = 0f;
                result.maximum_internal_audit_gap_us_observed = 0;
                result.check_receipt_sha256 = CheckReceiptSha256(
                    record, request.previous_check_receipt_sha256, result);
                record.LastReceipt = result.check_receipt_sha256;
            }
            if (!result.valid)
            {
                record.Active = false;
                record.FailureReason = result.reason;
                result.active = false;
                // active participates in the receipt, so recompute after sealing.
                result.check_receipt_sha256 = CheckReceiptSha256(
                    record, request.previous_check_receipt_sha256, result);
                record.LastReceipt = result.check_receipt_sha256;
            }
            return result;
        }

        public ExecutionSceneMonitorEndData EndMonitor(
            EndExecutionSceneMonitorRequestData request)
        {
            if (!EnsureReady())
                throw new InvalidOperationException(
                    "Execution-scene dependencies are unavailable.");
            ValidateEndRequest(request);
            MonitorRecord record = RequireMonitor(
                request.runtime_session_id,
                request.monitor_id,
                request.monitor_receipt_sha256);
            if (record.Ended)
            {
                ExecutionSceneMonitorEndData repeated = record.LastEnd;
                repeated.already_ended = true;
                return repeated;
            }
            if (record.MotionArmed)
            {
                // Ending an armed monitor removes Unity's motion interlock.  A
                // rolling receipt alone is therefore insufficient: both the
                // arm and gripper must be observed ready and stationary by
                // Unity itself before the monitor may be disarmed.
                RobotStatusData robotStatus = robotStatusProvider.GetStatus();
                GripperStatusData gripperStatus = gripperController.GetStatus();
                if (!robotStatus.ready || robotStatus.error || robotStatus.moving ||
                    !gripperStatus.ready || gripperStatus.moving)
                    throw new InvalidOperationException(
                        "An armed execution monitor cannot end while robot or gripper motion is unconfirmed.");
            }
            RequireRollingRequest(
                record,
                request.final_sequence,
                request.previous_check_receipt_sha256);

            AuditContinuously(record);
            ExecutionSceneMonitorCheckData check = Evaluate(
                record, request.final_sequence, request.phase, false,
                allowStationaryQualityCompletion: true);
            if (!string.IsNullOrEmpty(record.FailureReason))
            {
                check.valid = false;
                check.active = false;
                check.reason = record.FailureReason;
                check.check_receipt_sha256 = CheckReceiptSha256(
                    record, request.previous_check_receipt_sha256, check);
            }
            record.LastSequence = check.sequence;
            record.LastReceipt = check.check_receipt_sha256;
            record.LastCheck = check;
            record.Active = false;
            record.Ended = true;

            ExecutionSceneMonitorEndData result = new ExecutionSceneMonitorEndData
            {
                monitor_id = record.Id,
                monitor_receipt_sha256 = record.Receipt,
                runtime_session_id = record.Association.RuntimeSessionId,
                association_id = record.Association.Id,
                sequence = check.sequence,
                ended = true,
                already_ended = false,
                valid = check.valid,
                reason = check.reason,
                phase = check.phase,
                current_scene_revision = check.current_scene_revision,
                comparison_baseline_fingerprint_sha256 =
                    check.comparison_baseline_fingerprint_sha256,
                comparison_current_fingerprint_sha256 =
                    check.comparison_current_fingerprint_sha256,
                baseline_target_excluded_occupancy_sha256 =
                    check.baseline_target_excluded_occupancy_sha256,
                current_target_excluded_occupancy_sha256 =
                    check.current_target_excluded_occupancy_sha256,
                camera_unchanged = check.camera_unchanged,
                base_unchanged = check.base_unchanged,
                environment_geometry_unchanged = check.environment_geometry_unchanged,
                target_geometry_unchanged = check.target_geometry_unchanged,
                fixed_grid_environment_occupancy_unchanged =
                    check.fixed_grid_environment_occupancy_unchanged,
                attached_target_present = check.attached_target_present,
                attached_target_matches_association =
                    check.attached_target_matches_association,
                attached_target_motion_exempted =
                    check.attached_target_motion_exempted,
                internal_audit_continuous = check.internal_audit_continuous,
                maximum_internal_audit_gap_sec_observed =
                    check.maximum_internal_audit_gap_sec_observed,
                maximum_internal_audit_gap_us_observed =
                    check.maximum_internal_audit_gap_us_observed,
                motion_interlock_armed = check.motion_interlock_armed,
            };
            result.final_receipt_sha256 = EndReceiptSha256(result, check.check_receipt_sha256);
            record.LastEnd = result;
            return result;
        }

        private ExecutionSceneMonitorCheckData Evaluate(
            MonitorRecord record,
            long sequence,
            string phase,
            bool armMotionRequested,
            bool allowStationaryQualityCompletion = false)
        {
            Physics.SyncTransforms();
            EnvironmentSnapshot current = CaptureEnvironment(record.Association.Target);
            bool cameraUnchanged = CameraEqual(record.Baseline.Camera, current.Camera);
            bool baseUnchanged = PoseEqual(record.Baseline.Base, current.Base);
            bool environmentUnchanged = GeometryEqual(
                record.Baseline.Environment, current.Environment);
            bool targetUnchanged = GeometryEqual(
                record.Baseline.Target, current.Target);
            bool attachedPresent = gripperController.AttachedObject != null;
            bool attachedMatches = attachedPresent &&
                gripperController.AttachedObject == record.Association.Target;
            bool qualityPending = gripperController.IsQualityPendingFor(
                record.Association.Target);
            bool closing = gripperController.IsClosingFor(record.Association.Target);
            // EndMonitor has already authenticated the rolling receipt and,
            // when armed, observed the arm and jaws ready/stationary. A real
            // no-grasp result may have shifted the target during closure; it
            // must not require that target to return to its old pose before
            // the authorized opening can run. This is completion-only: an
            // ordinary approach checkpoint cannot acquire this exemption.
            bool stationaryQualityCompletion = allowStationaryQualityCompletion &&
                phase == "approach" && record.QualityPendingPhase && qualityPending &&
                !attachedPresent && !closing;
            bool exemptTarget = stationaryQualityCompletion ||
                (phase == "approach" && record.ContactClosingPhase && closing) ||
                (phase == "attached_lift" &&
                ((record.AttachedPhase && attachedMatches) ||
                 (record.QualityPendingPhase && qualityPending)));
            bool includeTarget = !exemptTarget;
            string baselineFingerprint = SnapshotFingerprint(
                record.Baseline, includeTarget);
            // The comparison flags intentionally allow tiny Unity Physics
            // floating-point jitter.  Bind the comparison digest to those same
            // tolerances: an equivalent snapshot reuses the exact baseline
            // digest, while any out-of-tolerance or structural change is hashed
            // from the current raw snapshot and remains fail-closed in ROS.
            bool comparisonUnchanged = cameraUnchanged && baseUnchanged &&
                environmentUnchanged && (!includeTarget || targetUnchanged);
            string currentFingerprint = comparisonUnchanged
                ? baselineFingerprint
                : SnapshotFingerprint(current, includeTarget);

            string currentOccupancy = record.TargetExcludedOccupancy.occupancy_sha256;
            if (!environmentUnchanged || !baseUnchanged)
                currentOccupancy = occupancyProvider.CurrentTargetExcludedOccupancySha256(
                    record.Association.Target);
            bool occupancyUnchanged = baseUnchanged && environmentUnchanged &&
                currentOccupancy == record.TargetExcludedOccupancy.occupancy_sha256;

            float age = Mathf.Max(0f, Time.realtimeSinceStartup - record.IssuedAt);
            bool expired = age > MonitorTtlSec;
            bool valid = !expired && record.Active && cameraUnchanged && baseUnchanged &&
                environmentUnchanged && occupancyUnchanged;
            string reason = "valid";
            if (expired) reason = "expired";
            else if (!record.Active) reason = string.IsNullOrEmpty(record.FailureReason)
                ? "monitor_inactive" : record.FailureReason;
            else if (!cameraUnchanged) reason = "camera_changed";
            else if (!baseUnchanged) reason = "base_changed";
            else if (!environmentUnchanged) reason = "environment_geometry_changed";
            else if (!occupancyUnchanged) reason = "environment_occupancy_changed";
            else if (phase == "approach" && attachedPresent)
            {
                valid = false;
                reason = "unexpected_attachment";
            }
            else if (!GeometryStructureEqual(record.Baseline.Target, current.Target))
            {
                valid = false;
                reason = "target_structure_changed";
            }
            else if (phase == "approach" && !exemptTarget && !targetUnchanged)
            {
                valid = false;
                reason = "target_geometry_changed";
            }
            else if (phase == "attached_lift" && !attachedMatches)
            {
                if (qualityPending)
                {
                    if (!record.QualityPendingPhase)
                    {
                        valid = false;
                        reason = "quality_pending_phase_not_confirmed";
                    }
                }
                else
                {
                    valid = false;
                    reason = attachedPresent
                        ? "attached_target_mismatch"
                        : "attachment_required";
                }
            }
            else if (phase == "attached_lift" && !record.AttachedPhase)
            {
                valid = false;
                reason = "attached_phase_not_confirmed";
            }

            ExecutionSceneMonitorCheckData result = new ExecutionSceneMonitorCheckData
            {
                monitor_id = record.Id,
                monitor_receipt_sha256 = record.Receipt,
                runtime_session_id = record.Association.RuntimeSessionId,
                association_id = record.Association.Id,
                sequence = sequence,
                valid = valid,
                active = valid,
                reason = reason,
                phase = phase,
                arm_motion_requested = armMotionRequested,
                bound_scene_revision = record.Association.SceneRevision,
                current_scene_revision = rgbdProvider.ObserveExecutionSceneRevision(),
                comparison_baseline_fingerprint_sha256 = baselineFingerprint,
                comparison_current_fingerprint_sha256 = currentFingerprint,
                baseline_target_excluded_occupancy_sha256 =
                    record.TargetExcludedOccupancy.occupancy_sha256,
                current_target_excluded_occupancy_sha256 = currentOccupancy,
                camera_unchanged = cameraUnchanged,
                base_unchanged = baseUnchanged,
                environment_geometry_unchanged = environmentUnchanged,
                target_geometry_unchanged = targetUnchanged,
                fixed_grid_environment_occupancy_unchanged = occupancyUnchanged,
                attached_target_present = attachedPresent,
                attached_target_matches_association = attachedMatches,
                attached_target_motion_exempted = exemptTarget,
                internal_audit_continuous =
                    record.MaximumAuditGapSec <= MaximumInternalAuditGapSec,
                maximum_internal_audit_gap_sec_observed =
                    record.MaximumAuditGapSec,
                maximum_internal_audit_gap_us_observed = QuantizeGapUs(
                    record.MaximumAuditGapSec),
                motion_interlock_armed = record.MotionArmed,
                remaining_ttl_sec = Mathf.Max(0f, MonitorTtlSec - age),
                tracking_scope = TrackingScope,
                attached_motion_policy = AttachedMotionPolicy,
            };
            result.check_receipt_sha256 = CheckReceiptSha256(
                record, record.LastReceipt, result);
            return result;
        }

        private void AuditContinuously(MonitorRecord record)
        {
            float now = Time.realtimeSinceStartup;
            float auditGap = Mathf.Max(0f, now - record.LastAuditAt);
            record.LastAuditAt = now;
            if (record.MotionArmed)
            {
                record.MaximumAuditGapSec = Mathf.Max(
                    record.MaximumAuditGapSec, auditGap);
                if (auditGap > MaximumInternalAuditGapSec)
                {
                    SealMonitorFailure(record, "internal_audit_gap_exceeded");
                    return;
                }
            }
            float age = Mathf.Max(0f, now - record.IssuedAt);
            if (age > MonitorTtlSec)
            {
                SealMonitorFailure(record, "expired");
                return;
            }

            Physics.SyncTransforms();
            EnvironmentSnapshot current = CaptureEnvironment(record.Association.Target);
            if (!CameraEqual(record.Baseline.Camera, current.Camera))
            {
                SealMonitorFailure(record, "camera_changed");
                return;
            }
            if (!PoseEqual(record.Baseline.Base, current.Base))
            {
                SealMonitorFailure(record, "base_changed");
                return;
            }
            if (!GeometryEqual(record.Baseline.Environment, current.Environment))
            {
                SealMonitorFailure(record, "environment_geometry_changed");
                return;
            }
            if (!GeometryStructureEqual(record.Baseline.Target, current.Target))
            {
                SealMonitorFailure(record, "target_structure_changed");
                return;
            }

            bool attachedPresent = gripperController.AttachedObject != null;
            bool attachedMatches = attachedPresent &&
                gripperController.AttachedObject == record.Association.Target;
            if (attachedPresent && !attachedMatches)
            {
                SealMonitorFailure(record, "attached_target_mismatch");
                return;
            }
            if (attachedMatches)
            {
                string contactReason;
                if (!gripperController.ValidateAttachedContact(out contactReason))
                {
                    if(gripperController.IsQualityPendingFor(record.Association.Target))
                    {
                        record.AttachedPhase=false;record.QualityPendingPhase=true;
                        record.ContactClosingPhase=false;return;
                    }
                    SealMonitorFailure(record, "gripper_contact_lost");
                    return;
                }
                // Transition is derived solely from Unity's checked attachment;
                // no request phase or client handle can activate this exemption.
                record.AttachedPhase = true;
                record.QualityPendingPhase = false;
                record.ContactClosingPhase = false;
                return;
            }
            bool qualityPending = gripperController.IsQualityPendingFor(
                record.Association.Target);
            if (qualityPending)
            {
                record.AttachedPhase=false;
                // The server owns the frozen association, but contact is not
                // held. A no-grasp closes the stationary monitor before opening;
                // an ordinary loss after attachment may finish its frozen lift.
                // Neither state grants attachment or a new motion command.
                record.QualityPendingPhase = true;
                record.ContactClosingPhase = false;
                return;
            }
            if (record.QualityPendingPhase)
            {
                SealMonitorFailure(record, "quality_pending_lost");
                return;
            }
            if (record.AttachedPhase)
            {
                SealMonitorFailure(record, "attachment_lost");
                return;
            }
            if (gripperController.IsClosingFor(record.Association.Target))
            {
                record.ContactClosingPhase = true;
                return;
            }
            if (record.ContactClosingPhase)
            {
                SealMonitorFailure(record, "contact_closure_lost");
                return;
            }
            if (!GeometryEqual(record.Baseline.Target, current.Target))
                SealMonitorFailure(record, "target_geometry_changed");
        }

        private static void SealMonitorFailure(MonitorRecord record, string reason)
        {
            record.Active = false;
            if (string.IsNullOrEmpty(record.FailureReason))
            {
                record.FailureReason = reason;
                // One bounded first-failure record, before stop/cleanup can add
                // a longer interval. No extra scene/physics query is performed.
                Debug.LogFormat(LogType.Warning, LogOption.NoStacktrace, null,
                    "EXECUTION_MONITOR_FAILURE: monitor={0}; runtime={1}; reason={2}; " +
                    "maximum_internal_audit_gap_us={3}; limit_us=250000; " +
                    "age_sec={4:F6}; frame={5}; armed={6}",
                    record.Id, record.Association.RuntimeSessionId, reason,
                    QuantizeGapUs(record.MaximumAuditGapSec),
                    Mathf.Max(0f, Time.realtimeSinceStartup - record.IssuedAt),
                    Time.frameCount, record.MotionArmed);
            }
        }

        private void RequireNoOtherArmedMonitor(MonitorRecord requested)
        {
            foreach (MonitorRecord value in monitors.Values)
            {
                if (value != requested && value.MotionArmed && !value.Ended)
                    throw new InvalidOperationException(
                        "Another execution scene monitor is already motion-armed.");
            }
        }

        private GameObject AssociatePhysicalBody(
            Vector3 centerBase,
            Vector3 approachBase,
            Vector3 closingBase,
            float widthM)
        {
            Transform baseLink = rgbdProvider.OccupancyBaseLink;
            Vector3 centerWorld = BaseRosToWorldPoint(baseLink, centerBase);
            Vector3 approachWorld = BaseRosToWorldDirection(baseLink, approachBase);
            Vector3 closingWorld = BaseRosToWorldDirection(baseLink, closingBase);
            Vector3 binormalWorld = Vector3.Cross(approachWorld, closingWorld).normalized;
            float halfCorridor = 0.5f * widthM + AssociationJawMarginM;
            Collider[] overlaps = Physics.OverlapCapsule(
                centerWorld - closingWorld * halfCorridor,
                centerWorld + closingWorld * halfCorridor,
                AssociationRadiusM,
                ~0,
                QueryTriggerInteraction.Ignore);
            Dictionary<int, CandidateBody> unique = new Dictionary<int, CandidateBody>();
            Transform robotRoot = gripperController.RobotRoot;
            foreach (Collider collider in overlaps)
            {
                if (collider == null || !collider.enabled || collider.isTrigger) continue;
                Rigidbody body = collider.attachedRigidbody;
                if (body == null) body = collider.GetComponentInParent<Rigidbody>();
                if (body == null || body.isKinematic) continue;
                if (robotRoot != null && body.transform.IsChildOf(robotRoot)) continue;
                GameObject value = SceneObjectHandleRegistry.ResolvePhysicalObject(collider);
                if (value == null) continue;

                Vector3 closest = collider.ClosestPoint(centerWorld);
                Vector3 delta = collider.bounds.center - centerWorld;
                if (Mathf.Abs(Vector3.Dot(delta, approachWorld)) >
                        AssociationApproachMarginM ||
                    Mathf.Abs(Vector3.Dot(delta, closingWorld)) > halfCorridor ||
                    Mathf.Abs(Vector3.Dot(delta, binormalWorld)) >
                        AssociationBinormalMarginM)
                    continue;
                float distance = Vector3.Distance(centerWorld, closest);
                if (distance > AssociationRadiusM) continue;

                int key = body.gameObject.GetInstanceID();
                CandidateBody existing;
                if (!unique.TryGetValue(key, out existing) || distance < existing.Distance)
                {
                    unique[key] = new CandidateBody
                    {
                        Value = value,
                        Distance = distance,
                    };
                }
            }

            List<CandidateBody> candidates = new List<CandidateBody>(unique.Values);
            candidates.Sort((first, second) => first.Distance.CompareTo(second.Distance));
            if (candidates.Count == 0)
                throw new InvalidOperationException(
                    "Frozen grasp corridor did not contain one eligible dynamic body.");
            // The published policy says *unique*.  Do not silently choose the
            // nearest body when two different dynamic bodies satisfy the same
            // frozen corridor, regardless of their distance separation.
            if (candidates.Count > 1)
                throw new InvalidOperationException(
                    "Frozen grasp corridor association is ambiguous.");
            return candidates[0].Value;
        }

        private EnvironmentSnapshot CaptureEnvironment(GameObject target)
        {
            Camera camera = rgbdProvider.SceneTrackingCamera;
            Transform baseLink = rgbdProvider.OccupancyBaseLink;
            Transform targetRoot = target != null ? target.transform : null;
            Transform robotRoot = gripperController.RobotRoot;
            Dictionary<int, ColliderState> environment =
                new Dictionary<int, ColliderState>();
            Dictionary<int, ColliderState> targetGeometry =
                new Dictionary<int, ColliderState>();
            foreach (Collider collider in FindObjectsOfType<Collider>())
            {
                if (collider == null || !collider.enabled || collider.isTrigger ||
                    !collider.gameObject.activeInHierarchy)
                    continue;
                bool isTarget = targetRoot != null &&
                    (collider.transform == targetRoot ||
                     collider.transform.IsChildOf(targetRoot));
                if (!isTarget && robotRoot != null &&
                    collider.transform.IsChildOf(robotRoot))
                    continue;
                ColliderState state = CaptureColliderState(collider, isTarget ? targetRoot : null);
                if (isTarget) targetGeometry[collider.GetInstanceID()] = state;
                else environment[collider.GetInstanceID()] = state;
            }
            return new EnvironmentSnapshot
            {
                Camera = new CameraState
                {
                    Position = camera.transform.position,
                    Rotation = camera.transform.rotation,
                    VerticalFovDeg = camera.fieldOfView,
                    NearClipM = camera.nearClipPlane,
                    FarClipM = camera.farClipPlane,
                    Orthographic = camera.orthographic,
                    LensShift = camera.lensShift,
                },
                Base = new PoseState
                {
                    Position = baseLink.position,
                    Rotation = baseLink.rotation,
                    Scale = baseLink.lossyScale,
                },
                Environment = environment,
                Target = targetGeometry,
            };
        }

        private static ColliderState CaptureColliderState(Collider collider, Transform targetRoot)
        {
            Bounds bounds = collider.bounds;
            int shapeIdentity = collider.GetType().GetHashCode();
            MeshCollider mesh = collider as MeshCollider;
            if (mesh != null && mesh.sharedMesh != null)
                shapeIdentity = unchecked(
                    shapeIdentity * 397 ^ mesh.sharedMesh.GetInstanceID());
            if (collider is BoxCollider box)
                shapeIdentity = unchecked((shapeIdentity * 397 ^ box.center.GetHashCode()) * 397 ^ box.size.GetHashCode());
            else if (collider is SphereCollider sphere)
                shapeIdentity = unchecked((shapeIdentity * 397 ^ sphere.center.GetHashCode()) * 397 ^ sphere.radius.GetHashCode());
            else if (collider is CapsuleCollider capsule)
                shapeIdentity = unchecked(((shapeIdentity * 397 ^ capsule.center.GetHashCode()) * 397 ^
                    capsule.radius.GetHashCode()) * 397 ^ capsule.height.GetHashCode() ^ capsule.direction);
            return new ColliderState
            {
                Position = collider.transform.position,
                Rotation = collider.transform.rotation,
                Scale = collider.transform.lossyScale,
                BoundsCenter = bounds.center,
                BoundsSize = bounds.size,
                ShapeIdentity = shapeIdentity,
                TargetLocalPosition = targetRoot == null ? Vector3.zero : targetRoot.InverseTransformPoint(collider.transform.position),
                TargetLocalRotation = targetRoot == null ? Quaternion.identity : Quaternion.Inverse(targetRoot.rotation) * collider.transform.rotation,
            };
        }

        private void ResolveReferences()
        {
            if (rgbdProvider == null) rgbdProvider = GetComponent<RgbdCaptureProvider>();
            if (rgbdProvider == null) rgbdProvider = FindObjectOfType<RgbdCaptureProvider>();
            if (occupancyProvider == null)
                occupancyProvider = GetComponent<SceneOccupancyProvider>();
            if (occupancyProvider == null)
                occupancyProvider = FindObjectOfType<SceneOccupancyProvider>();
            if (tool0Provider == null)
                tool0Provider = GetComponent<Tool0CalibrationProvider>();
            if (tool0Provider == null)
                tool0Provider = FindObjectOfType<Tool0CalibrationProvider>();
            if (robotStatusProvider == null)
                robotStatusProvider = FindObjectOfType<RobotStatusProvider>();
            if (gripperController == null)
                gripperController = FindObjectOfType<RobotGripperController>();
        }

        private void RequireCurrentRuntimeSession(string value)
        {
            if (value != tool0Provider.CurrentRuntimeSessionId)
                throw new InvalidOperationException(
                    "runtime_session_id does not match the current Unity Play session.");
        }

        private AssociationRecord RequireAssociation(
            string associationId,
            string objectHandle,
            string receipt,
            string runtimeSessionId)
        {
            AssociationRecord value;
            if (!associations.TryGetValue(associationId, out value))
                throw new InvalidOperationException("Unknown frozen-grasp association.");
            GameObject resolved;
            bool handleStillResolves = SceneObjectHandleRegistry.TryResolve(
                objectHandle, out resolved);
            if (value.RuntimeSessionId != runtimeSessionId ||
                value.ObjectHandle != objectHandle ||
                value.Receipt != receipt ||
                !handleStillResolves ||
                resolved != value.Target)
                throw new InvalidOperationException(
                    "Frozen-grasp association binding does not match.");
            return value;
        }

        private MonitorRecord RequireMonitor(
            string runtimeSessionId,
            string monitorId,
            string monitorReceipt)
        {
            RequireCurrentRuntimeSession(runtimeSessionId);
            MonitorRecord value;
            if (!monitors.TryGetValue(monitorId, out value))
                throw new InvalidOperationException("Unknown execution scene monitor.");
            if (value.Association.RuntimeSessionId != runtimeSessionId ||
                value.Receipt != monitorReceipt)
                throw new InvalidOperationException(
                    "Execution scene monitor binding does not match.");
            return value;
        }

        private static void RequireRollingRequest(
            MonitorRecord record,
            long sequence,
            string previousReceipt)
        {
            if (sequence != record.LastSequence + 1)
                throw new InvalidOperationException(
                    "Execution monitor sequence must increase by exactly one.");
            if (previousReceipt != record.LastReceipt)
                throw new InvalidOperationException(
                    "Execution monitor previous receipt does not match.");
        }

        private static CaptureSceneOccupancyRequestData OccupancyRequestFrom(
            AssociateFrozenGraspRequestData value)
        {
            return new CaptureSceneOccupancyRequestData
            {
                schema_version = value.schema_version,
                lease_id = value.lease_id,
                frame_id = value.frame_id,
                scene_revision = value.scene_revision,
                lease_receipt_sha256 = value.lease_receipt_sha256,
                scene_fingerprint_sha256 = value.scene_fingerprint_sha256,
                tracked_collision_geometry_count = value.tracked_collision_geometry_count,
                profile_id = value.occupancy_profile_id,
            };
        }

        private static CaptureSceneOccupancyRequestData OccupancyRequestFrom(
            AssociationRecord value)
        {
            return new CaptureSceneOccupancyRequestData
            {
                schema_version = ProtocolSchemaVersion,
                lease_id = value.LeaseId,
                frame_id = value.FrameId,
                scene_revision = value.SceneRevision,
                lease_receipt_sha256 = value.LeaseReceipt,
                scene_fingerprint_sha256 = value.SceneFingerprint,
                tracked_collision_geometry_count = value.TrackedCount,
                profile_id = value.OccupancyProfileId,
            };
        }

        private static void ValidateAssociationRequest(
            AssociateFrozenGraspRequestData request)
        {
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("association schema_version must be 1.");
            RequireLowerHex(request.runtime_session_id, 32, "runtime_session_id");
            RequireLowerHex(request.lease_id, 32, "lease_id");
            RequireText(request.frame_id, 128, "frame_id");
            if (request.scene_revision < 0)
                throw new ArgumentException("scene_revision must be non-negative.");
            RequireLowerHex(request.lease_receipt_sha256, 64, "lease_receipt_sha256");
            RequireLowerHex(request.scene_fingerprint_sha256, 64,
                "scene_fingerprint_sha256");
            if (request.tracked_collision_geometry_count <= 0)
                throw new ArgumentException(
                    "tracked_collision_geometry_count must be positive.");
            RequireText(request.occupancy_snapshot_id, 64, "occupancy_snapshot_id");
            RequireLowerHex(request.occupancy_receipt_sha256, 64,
                "occupancy_receipt_sha256");
            RequireLowerHex(request.occupancy_sha256, 64, "occupancy_sha256");
            if (request.occupancy_profile_id != SceneOccupancyProvider.ProfileId)
                throw new ArgumentException("Unknown occupancy_profile_id.");
            RequireText(request.candidate_id, 128, "candidate_id");
        }

        private static void ValidateBeginRequest(
            BeginExecutionSceneMonitorRequestData request)
        {
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("monitor schema_version must be 1.");
            RequireLowerHex(request.runtime_session_id, 32, "runtime_session_id");
            RequireOpaqueId(request.association_id, "assoc-", "association_id");
            RequireOpaqueId(request.object_handle, "obj-", "object_handle");
            RequireLowerHex(request.association_receipt_sha256, 64,
                "association_receipt_sha256");
            if (!IsFinite(request.requested_ttl_sec) ||
                Mathf.Abs(request.requested_ttl_sec - MonitorTtlSec) > 0.0001f)
                throw new ArgumentException(
                    "execution monitor TTL must be exactly " +
                    MonitorTtlSec.ToString(CultureInfo.InvariantCulture) +
                    " seconds.");
        }

        private static void ValidateCheckRequest(
            CheckExecutionSceneMonitorRequestData request)
        {
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("monitor check schema_version must be 1.");
            RequireLowerHex(request.runtime_session_id, 32, "runtime_session_id");
            RequireOpaqueId(request.monitor_id, "mon-", "monitor_id");
            RequireLowerHex(request.monitor_receipt_sha256, 64,
                "monitor_receipt_sha256");
            RequireLowerHex(request.previous_check_receipt_sha256, 64,
                "previous_check_receipt_sha256");
            if (request.expected_sequence <= 0)
                throw new ArgumentException("expected_sequence must be positive.");
            RequirePhase(request.phase);
        }

        private static void ValidateEndRequest(
            EndExecutionSceneMonitorRequestData request)
        {
            if (request == null || request.schema_version != ProtocolSchemaVersion)
                throw new ArgumentException("monitor end schema_version must be 1.");
            RequireLowerHex(request.runtime_session_id, 32, "runtime_session_id");
            RequireOpaqueId(request.monitor_id, "mon-", "monitor_id");
            RequireLowerHex(request.monitor_receipt_sha256, 64,
                "monitor_receipt_sha256");
            RequireLowerHex(request.previous_check_receipt_sha256, 64,
                "previous_check_receipt_sha256");
            if (request.final_sequence <= 0)
                throw new ArgumentException("final_sequence must be positive.");
            RequirePhase(request.phase);
        }

        private static void RequirePhase(string value)
        {
            if (value != "approach" && value != "attached_lift")
                throw new ArgumentException(
                    "phase must be approach or attached_lift.");
        }

        private static Vector3 Vector3From(float[] value, string field)
        {
            if (value == null || value.Length != 3 ||
                !IsFinite(value[0]) || !IsFinite(value[1]) || !IsFinite(value[2]))
                throw new ArgumentException(field + " must contain three finite values.");
            Vector3 result = new Vector3(value[0], value[1], value[2]);
            if (Mathf.Abs(result.x) > 2f || Mathf.Abs(result.y) > 2f ||
                result.z < -0.5f || result.z > 2f)
                throw new ArgumentException(field + " lies outside the declared base workspace.");
            return result;
        }

        private static Vector3 UnitVectorFrom(float[] value, string field)
        {
            if (value == null || value.Length != 3 ||
                !IsFinite(value[0]) || !IsFinite(value[1]) || !IsFinite(value[2]))
                throw new ArgumentException(field + " must contain three finite values.");
            Vector3 result = new Vector3(value[0], value[1], value[2]);
            if (result.sqrMagnitude < 0.81f || result.sqrMagnitude > 1.21f)
                throw new ArgumentException(field + " must be approximately unit length.");
            return result.normalized;
        }

        private static void RequireText(string value, int maximum, string field)
        {
            if (string.IsNullOrEmpty(value) || value.Length > maximum)
                throw new ArgumentException(field + " has invalid length.");
            foreach (char item in value)
            {
                if (char.IsControl(item))
                    throw new ArgumentException(field + " contains control characters.");
            }
        }

        private static void RequireLowerHex(string value, int length, string field)
        {
            if (string.IsNullOrEmpty(value) || value.Length != length)
                throw new ArgumentException(field + " has invalid length.");
            foreach (char item in value)
            {
                if (!((item >= '0' && item <= '9') ||
                      (item >= 'a' && item <= 'f')))
                    throw new ArgumentException(field + " must be lowercase hexadecimal.");
            }
        }

        private static void RequireOpaqueId(string value, string prefix, string field)
        {
            if (string.IsNullOrEmpty(value) || !value.StartsWith(prefix,
                    StringComparison.Ordinal) || value.Length != prefix.Length + 32)
                throw new ArgumentException(field + " has invalid form.");
            RequireLowerHex(value.Substring(prefix.Length), 32, field);
        }

        private void RememberAssociation(AssociationRecord value)
        {
            associations[value.Id] = value;
            associationOrder.Enqueue(value.Id);
            while (associationOrder.Count > Mathf.Clamp(associationCapacity, 1, 64))
                associations.Remove(associationOrder.Dequeue());
        }

        private void RememberMonitor(MonitorRecord value)
        {
            int capacity = Mathf.Clamp(monitorCapacity, 1, 64);
            while (monitors.Count >= capacity)
            {
                if (!TryEvictOldestUnprotectedMonitor())
                    throw new InvalidOperationException(
                        "Execution monitor capacity is occupied by a motion-armed monitor.");
            }
            monitors[value.Id] = value;
            monitorOrder.Enqueue(value.Id);
        }

        private bool TryEvictOldestUnprotectedMonitor()
        {
            // Stale queue entries are discarded.  A live, unfinished armed
            // monitor is rotated to the tail and is never removed: losing that
            // record would silently disable the command interlock.
            int attempts = monitorOrder.Count;
            while (attempts-- > 0)
            {
                string id = monitorOrder.Dequeue();
                MonitorRecord record;
                if (!monitors.TryGetValue(id, out record)) continue;
                if (record.MotionArmed && !record.Ended)
                {
                    monitorOrder.Enqueue(id);
                    continue;
                }
                monitors.Remove(id);
                return true;
            }
            return false;
        }

        private static FrozenGraspAssociationData AssociationResponse(
            AssociationRecord value)
        {
            return new FrozenGraspAssociationData
            {
                association_id = value.Id,
                object_handle = value.ObjectHandle,
                association_receipt_sha256 = value.Receipt,
                runtime_session_id = value.RuntimeSessionId,
                lease_id = value.LeaseId,
                frame_id = value.FrameId,
                scene_revision = value.SceneRevision,
                lease_receipt_sha256 = value.LeaseReceipt,
                scene_fingerprint_sha256 = value.SceneFingerprint,
                tracked_collision_geometry_count = value.TrackedCount,
                occupancy_snapshot_id = value.OccupancySnapshotId,
                occupancy_receipt_sha256 = value.OccupancyReceipt,
                occupancy_sha256 = value.OccupancySha,
                occupancy_profile_id = value.OccupancyProfileId,
                candidate_id = value.CandidateId,
                candidate_contract_sha256 = value.CandidateContractSha,
                grasp_center_base_um = (int[])value.CenterUm.Clone(),
                approach_q1e6 = (int[])value.ApproachQ.Clone(),
                closing_q1e6 = (int[])value.ClosingQ.Clone(),
                gripper_width_um = value.WidthUm,
                geometry_source = GeometrySource,
                association_policy = AssociationPolicy,
                ambiguous = false,
            };
        }

        private static ExecutionSceneMonitorData MonitorResponse(MonitorRecord value)
        {
            AssociationRecord association = value.Association;
            return new ExecutionSceneMonitorData
            {
                monitor_id = value.Id,
                monitor_receipt_sha256 = value.Receipt,
                sequence = 0,
                active = true,
                runtime_session_id = association.RuntimeSessionId,
                association_id = association.Id,
                object_handle = association.ObjectHandle,
                association_receipt_sha256 = association.Receipt,
                lease_id = association.LeaseId,
                frame_id = association.FrameId,
                scene_revision = association.SceneRevision,
                scene_fingerprint_sha256 = association.SceneFingerprint,
                comparison_approach_baseline_fingerprint_sha256 =
                    SnapshotFingerprint(value.Baseline, true),
                comparison_target_exempt_baseline_fingerprint_sha256 =
                    SnapshotFingerprint(value.Baseline, false),
                tracked_collision_geometry_count = association.TrackedCount,
                candidate_id = association.CandidateId,
                issued_at_unity_sec = value.IssuedAt,
                ttl_sec = MonitorTtlSec,
                internal_audit_continuous = true,
                maximum_internal_audit_gap_sec = MaximumInternalAuditGapSec,
                motion_interlock_active = true,
                tracking_scope = TrackingScope,
                attached_motion_policy = AttachedMotionPolicy,
                target_excluded_occupancy = value.TargetExcludedOccupancy,
            };
        }

        private static bool CameraEqual(CameraState first, CameraState second)
        {
            return Vector3.Distance(first.Position, second.Position) <=
                    CameraPositionToleranceM &&
                Quaternion.Angle(first.Rotation, second.Rotation) <=
                    CameraRotationToleranceDeg &&
                Mathf.Abs(first.VerticalFovDeg - second.VerticalFovDeg) <= 0.0001f &&
                Mathf.Abs(first.NearClipM - second.NearClipM) <= 0.0001f &&
                Mathf.Abs(first.FarClipM - second.FarClipM) <= 0.001f &&
                first.Orthographic == second.Orthographic &&
                Vector2.Distance(first.LensShift, second.LensShift) <= 0.000001f;
        }

        private static bool PoseEqual(PoseState first, PoseState second)
        {
            return Vector3.Distance(first.Position, second.Position) <=
                    CameraPositionToleranceM &&
                Quaternion.Angle(first.Rotation, second.Rotation) <=
                    CameraRotationToleranceDeg &&
                Vector3.Distance(first.Scale, second.Scale) <= GeometrySizeToleranceM;
        }

        private static bool GeometryEqual(
            Dictionary<int, ColliderState> first,
            Dictionary<int, ColliderState> second)
        {
            if (first.Count != second.Count) return false;
            foreach (KeyValuePair<int, ColliderState> pair in first)
            {
                ColliderState other;
                if (!second.TryGetValue(pair.Key, out other)) return false;
                ColliderState value = pair.Value;
                if (value.ShapeIdentity != other.ShapeIdentity ||
                    Vector3.Distance(value.Position, other.Position) >
                        GeometryPositionToleranceM ||
                    Quaternion.Angle(value.Rotation, other.Rotation) >
                        GeometryRotationToleranceDeg ||
                    Vector3.Distance(value.Scale, other.Scale) >
                        GeometrySizeToleranceM ||
                    Vector3.Distance(value.BoundsCenter, other.BoundsCenter) >
                        GeometryPositionToleranceM ||
                    Vector3.Distance(value.BoundsSize, other.BoundsSize) >
                        GeometrySizeToleranceM)
                    return false;
            }
            return true;
        }

        private static bool GeometryStructureEqual(
            Dictionary<int, ColliderState> first,
            Dictionary<int, ColliderState> second)
        {
            if (first.Count == 0 || first.Count != second.Count) return false;
            foreach (var pair in first)
            {
                if (!second.TryGetValue(pair.Key, out var other)) return false;
                var value = pair.Value;
                if (value.ShapeIdentity != other.ShapeIdentity ||
                    Vector3.Distance(value.Scale, other.Scale) > GeometrySizeToleranceM ||
                    Vector3.Distance(value.TargetLocalPosition, other.TargetLocalPosition) > GeometryPositionToleranceM ||
                    Quaternion.Angle(value.TargetLocalRotation, other.TargetLocalRotation) > GeometryRotationToleranceDeg)
                    return false;
            }
            return true;
        }

        private static string SnapshotFingerprint(
            EnvironmentSnapshot value,
            bool includeTarget)
        {
            StringBuilder canonical = new StringBuilder(1024);
            canonical.Append(includeTarget
                ? "execution-scene-comparison-with-target-v1|"
                : "execution-scene-comparison-target-exempt-v1|");
            AppendVector(canonical, value.Camera.Position);
            AppendQuaternion(canonical, value.Camera.Rotation);
            AppendFloat(canonical, value.Camera.VerticalFovDeg);
            AppendFloat(canonical, value.Camera.NearClipM);
            AppendFloat(canonical, value.Camera.FarClipM);
            canonical.Append(value.Camera.Orthographic ? "1|" : "0|");
            AppendFloat(canonical, value.Camera.LensShift.x);
            AppendFloat(canonical, value.Camera.LensShift.y);
            AppendVector(canonical, value.Base.Position);
            AppendQuaternion(canonical, value.Base.Rotation);
            AppendVector(canonical, value.Base.Scale);
            AppendGeometry(canonical, value.Environment);
            if (includeTarget) AppendGeometry(canonical, value.Target);
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical.ToString()));
        }

        private static void AppendGeometry(
            StringBuilder builder,
            Dictionary<int, ColliderState> geometry)
        {
            List<int> keys = new List<int>(geometry.Keys);
            keys.Sort();
            foreach (int key in keys)
            {
                ColliderState value = geometry[key];
                builder.Append(key.ToString(CultureInfo.InvariantCulture)).Append('|');
                builder.Append(value.ShapeIdentity.ToString(
                    CultureInfo.InvariantCulture)).Append('|');
                AppendVector(builder, value.Position);
                AppendQuaternion(builder, value.Rotation);
                AppendVector(builder, value.Scale);
                AppendVector(builder, value.BoundsCenter);
                AppendVector(builder, value.BoundsSize);
            }
        }

        private static string CandidateContractSha256(
            string candidateId,
            int[] center,
            int[] approach,
            int[] closing,
            int width)
        {
            List<string> fields = new List<string>
            {
                "frozen-grasp-candidate-v1", candidateId,
            };
            AppendIntegers(fields, center);
            AppendIntegers(fields, approach);
            AppendIntegers(fields, closing);
            fields.Add(width.ToString(CultureInfo.InvariantCulture));
            return Sha256Hex(Encoding.UTF8.GetBytes(string.Join("\n", fields.ToArray())));
        }

        private static string AssociationReceiptSha256(
            string associationId,
            AssociateFrozenGraspRequestData request,
            string candidateContract,
            string objectHandle)
        {
            string canonical = string.Join("\n", new[]
            {
                "frozen-grasp-association-v1",
                associationId,
                request.runtime_session_id,
                request.lease_id,
                request.frame_id,
                request.scene_revision.ToString(CultureInfo.InvariantCulture),
                request.lease_receipt_sha256,
                request.scene_fingerprint_sha256,
                request.tracked_collision_geometry_count.ToString(
                    CultureInfo.InvariantCulture),
                request.occupancy_snapshot_id,
                request.occupancy_receipt_sha256,
                request.occupancy_sha256,
                request.occupancy_profile_id,
                request.candidate_id,
                candidateContract,
                objectHandle,
                GeometrySource,
                AssociationPolicy,
                "0",
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static string MonitorReceiptSha256(
            string monitorId,
            AssociationRecord association,
            EnvironmentSnapshot baseline,
            SceneOccupancyData occupancy)
        {
            string canonical = string.Join("\n", new[]
            {
                "execution-scene-monitor-v1",
                monitorId,
                association.RuntimeSessionId,
                association.Id,
                association.Receipt,
                association.ObjectHandle,
                association.LeaseId,
                association.FrameId,
                association.SceneRevision.ToString(CultureInfo.InvariantCulture),
                association.SceneFingerprint,
                SnapshotFingerprint(baseline, true),
                SnapshotFingerprint(baseline, false),
                association.TrackedCount.ToString(CultureInfo.InvariantCulture),
                association.CandidateId,
                occupancy.occupancy_snapshot_id,
                occupancy.occupancy_receipt_sha256,
                occupancy.occupancy_sha256,
                ((int)MonitorTtlSec).ToString(CultureInfo.InvariantCulture),
                "1",
                "250000",
                "1",
                TrackingScope,
                AttachedMotionPolicy,
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static string CheckReceiptSha256(
            MonitorRecord record,
            string previousReceipt,
            ExecutionSceneMonitorCheckData value)
        {
            string canonical = string.Join("\n", new[]
            {
                "execution-scene-monitor-check-v1",
                record.Id,
                record.Receipt,
                previousReceipt,
                value.sequence.ToString(CultureInfo.InvariantCulture),
                value.phase,
                Bool(value.arm_motion_requested),
                value.valid ? "1" : "0",
                value.active ? "1" : "0",
                value.reason,
                value.current_scene_revision.ToString(CultureInfo.InvariantCulture),
                value.comparison_baseline_fingerprint_sha256,
                value.comparison_current_fingerprint_sha256,
                value.baseline_target_excluded_occupancy_sha256,
                value.current_target_excluded_occupancy_sha256,
                Bool(value.camera_unchanged),
                Bool(value.base_unchanged),
                Bool(value.environment_geometry_unchanged),
                Bool(value.target_geometry_unchanged),
                Bool(value.fixed_grid_environment_occupancy_unchanged),
                Bool(value.attached_target_present),
                Bool(value.attached_target_matches_association),
                Bool(value.attached_target_motion_exempted),
                Bool(value.internal_audit_continuous),
                value.maximum_internal_audit_gap_us_observed.ToString(
                    CultureInfo.InvariantCulture),
                Bool(value.motion_interlock_armed),
                "250000",
                TrackingScope,
                AttachedMotionPolicy,
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static string EndReceiptSha256(
            ExecutionSceneMonitorEndData value,
            string finalCheckReceipt)
        {
            string canonical = string.Join("\n", new[]
            {
                "execution-scene-monitor-end-v1",
                value.monitor_id,
                value.monitor_receipt_sha256,
                finalCheckReceipt,
                value.sequence.ToString(CultureInfo.InvariantCulture),
                value.phase,
                value.valid ? "1" : "0",
                value.reason,
                value.current_scene_revision.ToString(CultureInfo.InvariantCulture),
                value.comparison_baseline_fingerprint_sha256,
                value.comparison_current_fingerprint_sha256,
                value.baseline_target_excluded_occupancy_sha256,
                value.current_target_excluded_occupancy_sha256,
                Bool(value.camera_unchanged),
                Bool(value.base_unchanged),
                Bool(value.environment_geometry_unchanged),
                Bool(value.target_geometry_unchanged),
                Bool(value.fixed_grid_environment_occupancy_unchanged),
                Bool(value.attached_target_present),
                Bool(value.attached_target_matches_association),
                Bool(value.attached_target_motion_exempted),
                Bool(value.internal_audit_continuous),
                value.maximum_internal_audit_gap_us_observed.ToString(
                    CultureInfo.InvariantCulture),
                Bool(value.motion_interlock_armed),
                "250000",
            });
            return Sha256Hex(Encoding.UTF8.GetBytes(canonical));
        }

        private static void AppendIntegers(List<string> fields, int[] values)
        {
            foreach (int value in values)
                fields.Add(value.ToString(CultureInfo.InvariantCulture));
        }

        private static int[] Quantize(Vector3 value)
        {
            return new[] { Quantize(value.x), Quantize(value.y), Quantize(value.z) };
        }

        private static int Quantize(float value)
        {
            return checked((int)Math.Round(
                value * 1000000.0,
                MidpointRounding.AwayFromZero));
        }

        private static int QuantizeGapUs(float value)
        {
            return Mathf.Max(0, Quantize(value));
        }

        private static string Bool(bool value) { return value ? "1" : "0"; }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        private static Vector3 BaseRosToWorldPoint(Transform baseLink, Vector3 value)
        {
            return baseLink.TransformPoint(new Vector3(-value.y, value.z, value.x));
        }

        private static Vector3 BaseRosToWorldDirection(Transform baseLink, Vector3 value)
        {
            return baseLink.TransformDirection(
                new Vector3(-value.y, value.z, value.x)).normalized;
        }

        private static void AppendFloat(StringBuilder builder, float value)
        {
            builder.Append(value.ToString("R", CultureInfo.InvariantCulture)).Append('|');
        }

        private static void AppendVector(StringBuilder builder, Vector3 value)
        {
            AppendFloat(builder, value.x);
            AppendFloat(builder, value.y);
            AppendFloat(builder, value.z);
        }

        private static void AppendQuaternion(StringBuilder builder, Quaternion value)
        {
            AppendFloat(builder, value.x);
            AppendFloat(builder, value.y);
            AppendFloat(builder, value.z);
            AppendFloat(builder, value.w);
        }

        private static string Sha256Hex(byte[] value)
        {
            using (SHA256 sha = SHA256.Create())
            {
                byte[] digest = sha.ComputeHash(value);
                StringBuilder text = new StringBuilder(digest.Length * 2);
                foreach (byte item in digest) text.Append(item.ToString("x2"));
                return text.ToString();
            }
        }
    }
}
