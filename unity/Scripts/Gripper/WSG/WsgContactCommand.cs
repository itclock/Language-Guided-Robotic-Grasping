using System;
using System.Collections.Generic;
using UnityEngine;
using WsgTargetSurfaces;
using VLA.RobotPlatform.Core;

namespace VLA.RobotPlatform.Controllers
{
    public enum WsgContactCommandState { Closing, QualityPendingLift, Held, Released, Cancelled, Faulted, NoGrasp }

    // A command owns discovery, the slow-close episode and the one-use hold.
    // It does not move an arm or follow a tool. Its caller supplies the real
    // arm stop callback; a callback error must never prevent jaw stop/revoke.
    // Runtime collision aborts are optional; bilateral attachment proof is not.
    public sealed class WsgContactCommand : IDisposable
    {
        readonly WsgJointPair pair;
        readonly WsgContactSessionCoordinator contact;
        readonly WsgAsymmetricClosureGuard closure;
        readonly string expectedHandle;
        readonly Func<GameObject, string> attachmentValidator;
        readonly Action stopArm;
        readonly WsgCarryContext carryContext;
        WsgAuxiliaryCarry carry;
        bool disposed, stepOpen, qualityAfterHoldLoss;
        long sequence = -1;

        public WsgContactCommandState State { get; private set; } = WsgContactCommandState.Closing;
        public string FaultReason { get; private set; } = "";
        public string StopError { get; private set; } = "";
        public string RevokeError { get; private set; } = "";
        public string LastObservation { get; private set; } = "not sampled";
        public long AttachSequence { get; private set; } = -1;
        public long StopSequence { get; private set; } = -1;
        public float StopLeftMeasuredM { get; private set; }
        public float StopRightMeasuredM { get; private set; }
        public float StopLeftTargetM { get; private set; }
        public float StopRightTargetM { get; private set; }
        public int ArmStopAttempts { get; private set; }
        public int RevokeAttempts { get; private set; }
        public int ConsecutiveContactSteps => contact.ConsecutiveContactSteps;
        public CompoundProof CurrentProof => contact.CurrentProof;
        public bool Held => contact.Held;
        public bool QualityPendingLift => State == WsgContactCommandState.QualityPendingLift;
        public bool IsClosingFor(GameObject value) => State == WsgContactCommandState.Closing && MatchesExpectedTarget(value);
        public bool IsQualityPendingFor(GameObject value) => QualityPendingLift && MatchesExpectedTarget(value);
        bool MatchesExpectedTarget(GameObject value)
        {
            // Equality against an already frozen association, never a target
            // lookup for contact discovery or an attachment permit. Empty
            // closure has no native Target and must still finish its lift.
            return value != null && SceneObjectHandleRegistry.TryResolve(expectedHandle, out var expected) &&
                expected == value && (contact.Target == null || contact.Target == value);
        }
        public GameObject Target => contact.Target;
        public bool Terminal => State == WsgContactCommandState.Released ||
            State == WsgContactCommandState.Cancelled || State == WsgContactCommandState.Faulted ||
            State == WsgContactCommandState.NoGrasp;
        internal WsgAsymmetricClosureGuard Closure => closure;
        internal WsgContactSessionCoordinator Coordinator => contact;
        internal WsgAuxiliaryCarry Carry => carry;

        public WsgContactCommand(WsgJointPair joints, BoxCollider left, BoxCollider right,
            Collider palm, IEnumerable<Collider> backing, IEnumerable<Collider> environment,
            Mesh visiblePad, ArticulationBody root, IWsgTargetSurfaceResolver resolver,
            float goalM, string frozenExpectedHandle, Func<GameObject, string> sceneValidator,
            Action stopArmAndHold,WsgCarryContext payloadCarry=null,
            WsgContactEnvironment sceneEnvironmentContext=null,bool collisionAbortEnabled=true)
        {
            WsgJointPair.Need(joints != null && resolver != null && root != null &&
                !string.IsNullOrWhiteSpace(frozenExpectedHandle) && sceneValidator != null &&
                stopArmAndHold != null, "WSG_CONTACT_COMMAND_CONTEXT_REQUIRED");
            pair = joints; expectedHandle = frozenExpectedHandle;
            attachmentValidator = sceneValidator; stopArm = stopArmAndHold;
            carryContext=payloadCarry;
            WsgNativeContactDiscovery discovery = null;
            try
            {
                discovery = new WsgNativeContactDiscovery(left, right, root);
                contact = new WsgContactSessionCoordinator(discovery, resolver, left, right,
                    palm, backing, environment, visiblePad, true,sceneEnvironmentContext,collisionAbortEnabled);
                closure = new WsgAsymmetricClosureGuard(pair, contact, left, right, goalM);
            }
            catch
            {
                // No command has been accepted and no drive written yet.
                if (contact != null) contact.Dispose(); else discovery?.Dispose();
                throw;
            }
        }

        public void BeginPhysicsStep(long measurementSequence)
        {
            Live();
            try
            {
                WsgJointPair.Need(!Terminal && !stepOpen && measurementSequence > sequence &&
                    (sequence < 0 || measurementSequence == sequence + 1), "WSG_CONTACT_COMMAND_CURSOR");
                sequence = measurementSequence;
                if (State == WsgContactCommandState.Closing) closure.BeginPhysicsStep(sequence);
                else if (State == WsgContactCommandState.Held) contact.BeginPhysicsStep(sequence);
                else if (QualityPendingLift)
                {
                    if(qualityAfterHoldLoss)
                    {
                        contact.ValidateResolvedLayout();stepOpen=true;return;
                    }
                    // Stop jaw advancement, but keep actual collision and
                    // target/layout observations alive throughout the lift.
                    contact.ValidateBeforeClosingAdvance();
                    contact.BeginPhysicsStep(sequence);
                }
                stepOpen = true;
            }
            catch (Exception error) { Abort(error.Message); throw; }
        }

        public void CompletePhysicsStep()
        {
            Live();
            try
            {
                WsgJointPair.Need(!Terminal && stepOpen, "WSG_CONTACT_COMMAND_NO_OPEN_STEP");
                stepOpen = false;
                if (State == WsgContactCommandState.Closing)
                {
                    bool bilateral = closure.CompletePhysicsStep(out var reason);
                    LastObservation = reason;
                    WsgJointPair.Need(closure.FaultReason == "", "WSG_CLOSE_FAILED: " + closure.FaultReason);
                    if(closure.NoGrasp)
                    {
                        // Quality failure is resolved after the frozen arm
                        // lift. This state grants no attachment permit.
                        State=WsgContactCommandState.QualityPendingLift;
                        LastObservation="WSG_NO_GRASP: "+closure.NoGraspReason;
                        try { Debug.Log("WSG_QUALITY_PENDING_LIFT_DIAGNOSTIC: "+closure.FaultSnapshotJson()); }
                        catch { }
                        return;
                    }
                    if (bilateral && contact.ConsecutiveContactSteps >= CompoundContactGate.RequiredDwell)
                    {
                        WsgJointPair.Need(contact.TryAttach(expectedHandle, attachmentValidator, out var why),
                            "WSG_CONTACT_ATTACH_REJECTED: " + why);
                        // Discard old load bias; retain only the bounded
                        // real actuator take-up, never a gap epsilon.
                        WsgContactTakeup.Apply(pair,CurrentProof);
                        if(carryContext!=null)carry=new WsgAuxiliaryCarry(contact.Target.GetComponent<Rigidbody>(),carryContext);
                        State = WsgContactCommandState.Held; AttachSequence = sequence;
                        LastObservation = "real_bilateral_contact_then_auxiliary_hold";
                        var proved=CurrentProof;
                        Debug.Log("WSG_CONTACT_ESTABLISHED: sequence="+AttachSequence+
                            ";dwell_steps="+contact.ConsecutiveContactSteps+
                            ";left_gap_m="+proved.left_gap.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+
                            ";right_gap_m="+proved.right_gap.ToString("R",System.Globalization.CultureInfo.InvariantCulture));
                    }
                }
                else if (State == WsgContactCommandState.Held)
                {
                    carry?.FollowAfterPhysics();
                    bool valid=contact.CompletePhysicsStep(out var reason);
                    if(!valid&&!CompleteOrdinaryContactLoss())
                        WsgJointPair.Need(false,"WSG_HELD_CONTACT_INVALID: "+reason);
                    if(valid)LastObservation = "auxiliary_hold_checked";
                }
                else
                {
                    if(qualityAfterHoldLoss){contact.ValidateResolvedLayout();return;}
                    contact.CompletePhysicsStep(out _);
                    WsgJointPair.Need(contact.FaultReason == "", "WSG_QUALITY_LIFT_COLLISION: " + contact.FaultReason);
                }
            }
            catch (Exception error) { Abort(error.Message); }
        }

        public void CheckWallDeadline()
        {
            if (disposed || Terminal || State != WsgContactCommandState.Closing) return;
            closure.CheckWallDeadline();
            if (closure.FaultReason != "") Abort(closure.FaultReason);
        }

        public bool ValidateHeld(out string reason)
        {
            if (disposed || State != WsgContactCommandState.Held)
            { reason = "WSG_CONTACT_COMMAND_NOT_HELD"; return false; }
            if (contact.ValidateHeld(out reason)) return true;
            try { if(CompleteOrdinaryContactLoss())return false; }
            catch(Exception error){reason=error.Message;Abort(reason);return false;}
            Abort("WSG_HELD_CONTACT_INVALID: " + reason); return false;
        }

        bool CompleteOrdinaryContactLoss()
        {
            if(!contact.OrdinaryHeldContactLost||!contact.Held)return false;
            WsgJointPair.Need(pair.StopBestEffort()=="","WSG_CONTACT_LOSS_JAW_STOP_FAILED");
            contact.Revoke(carry?.LinearVelocity??Vector3.zero,carry?.AngularVelocity??Vector3.zero);
            carry=null;qualityAfterHoldLoss=true;State=WsgContactCommandState.QualityPendingLift;
            LastObservation="WSG_NO_GRASP: CONTACT_LOST_AFTER_ATTACHMENT";
            return true;
        }

        public void ResolveQualityAfterLift(bool attached, string reason)
        {
            Live();
            WsgJointPair.Need(State == WsgContactCommandState.QualityPendingLift,
                "WSG_QUALITY_LIFT_RESULT_NOT_PENDING");
            if (attached)
            {
                WsgJointPair.Need(contact.Held, "WSG_QUALITY_LIFT_CANNOT_CLAIM_ATTACHMENT");
                State = WsgContactCommandState.Held;
                LastObservation = "quality_lift_verified_attached";
            }
            else
            {
                State = WsgContactCommandState.NoGrasp;
                LastObservation = "WSG_NO_GRASP: " + (string.IsNullOrWhiteSpace(reason) ? "LIFT_END_NOT_ATTACHED" : reason);
            }
        }

        public void Release()
        {
            Live();
            WsgJointPair.Need(State == WsgContactCommandState.Held, "WSG_CONTACT_COMMAND_NOT_HELD");
            try
            {
                contact.Release(); State = WsgContactCommandState.Released;
                LastObservation = "released_dynamic_collision_pairs_restored";
            }
            catch (Exception error) { Abort("WSG_CONTACT_RELEASE_FAILED: " + error.Message); throw; }
        }

        // All error paths perform actual stops first, even if the target,
        // geometry, dynamics or a stop callback is already invalid.
        public void Abort(string reason)
        {
            if (disposed || State == WsgContactCommandState.Faulted) return;
            StopAndRevoke(); stepOpen = false;
            FaultReason = reason; State = WsgContactCommandState.Faulted;
            contact.MarkClosureAborted(reason); LastObservation = "faulted: " + reason;

            // StopAndRevoke above has already attempted both jaw/arm stops.
            // Diagnostics must never throw into, delay or veto that action.
            try
            {
                string detail = contact.NativeDiscovery.ClosingOverpenetrationJson();
                if (detail != "")
                    Debug.LogWarning("WSG_CLOSING_OVERPENETRATION_DETAIL: " + detail);
            }
            catch { }
            if(closure.FaultReason!="" || AttachSequence>=0)
            {
                try { Debug.LogWarning("WSG_CLOSURE_DIAGNOSTIC: "+closure.FaultSnapshotJson()); }
                catch { }
            }
        }

        public void Cancel()
        {
            if (disposed || Terminal) return;
            StopAndRevoke(); stepOpen = false;
            if (StopError != "" || RevokeError != "")
            { FaultReason = "WSG_CONTACT_CANCEL_INCOMPLETE"; State = WsgContactCommandState.Faulted; }
            else State = WsgContactCommandState.Cancelled;
            contact.MarkClosureAborted("command cancelled"); LastObservation = "cancelled; no old hold permission";
        }

        void StopAndRevoke()
        {
            StopError += pair.StopBestEffort();
            // Receipt reads are diagnostic only, AFTER the stop submission.
            try
            {
                StopSequence = sequence;
                StopLeftMeasuredM = pair.Left.jointPosition[0]; StopRightMeasuredM = pair.Right.jointPosition[0];
                StopLeftTargetM = pair.Left.xDrive.target; StopRightTargetM = pair.Right.xDrive.target;
            }
            catch (Exception error) { StopError += "receipt=" + error.Message + ";"; }
            ArmStopAttempts++;
            try { stopArm(); } catch (Exception error) { StopError += "arm=" + error.Message + ";"; }
            if (contact.Held)
            {
                RevokeAttempts++;
                // Preserve last sampled carry motion for a kinematic payload;
                // the gate preserves existing external velocity if it was
                // already changed back to dynamic by the failing actor.
                try { contact.Revoke(carry?.LinearVelocity??Vector3.zero, carry?.AngularVelocity??Vector3.zero); }
                catch (Exception error) { RevokeError += error.Message + ";"; }
            }
        }

        void Live() => WsgJointPair.Need(!disposed, "WSG_CONTACT_COMMAND_DISPOSED");
        public void Dispose()
        {
            if (disposed) return;
            if (!Terminal) Cancel();
            WsgJointPair.Need(!contact.Held, "WSG_CONTACT_COMMAND_REVOKE_REQUIRED_BEFORE_DISPOSE");
            closure.Dispose(); contact.Dispose(); disposed = true;
        }
    }
}
