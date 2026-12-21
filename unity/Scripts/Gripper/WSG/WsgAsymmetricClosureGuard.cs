using System;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Owns a bounded slow-close episode, never an attachment or a full-arm stop.
    // First raw contact stops that jaw immediately. From the following step,
    // a frozen visible-surface/native proof is required to retain the hold.
    // The coordinator alone owns discovery/gate physics cursors.
    public sealed class WsgAsymmetricClosureGuard : IDisposable
    {
        const float HoldExcursionM=.00002f;
        // During a bounded contact recovery the actuator may settle outside
        // the ordinary hold window. This is measured jaw tracking error,
        // never permission for a positive surface gap or deeper penetration.
        const float MaximumRecoveryTrackingErrorM=.001f;
        const float RecoverySpeedMPerSec=.002f;
        // Bounded actuator preload, not an allowed geometric penetration.
        // Actual zero-positive-gap/0.8mm proofs still gate every native step.
        public const float MaximumContactDriveCompensationM=.0001f;
        readonly WsgJointPair pair;
        readonly WsgContactSessionCoordinator coordinator;
        readonly Collider leftPad,rightPad;
        readonly float goal;
        readonly double deadline;
        float leftCommand,rightCommand,leftHold,rightHold;
        float leftCompensation,rightCompensation;
        Rigidbody leftBody,rightBody;
        bool leftProvisional,rightProvisional,disposed,stepOpen;
        long sequence=-1;
        double previousWall;
        long recoveryStep=-1;
        double recoveryWall=-1;
        public bool LeftHeld { get; private set; }
        public bool RightHeld { get; private set; }
        public bool LeftStopped => LeftHeld || leftProvisional;
        public bool RightStopped => RightHeld || rightProvisional;
        public bool BilateralSameBody => LeftHeld && RightHeld && leftBody!=null && leftBody==rightBody;
        public string FaultReason { get; private set; }="";
        public bool NoGrasp { get; private set; }
        public string NoGraspReason { get; private set; }="";
        public float LeftHoldPositionM => leftHold;
        public float RightHoldPositionM => rightHold;
        public float LeftDriveCompensationM => leftCompensation;
        public float RightDriveCompensationM => rightCompensation;
        public float LeftHoldTargetM => leftHold-leftCompensation;
        public float RightHoldTargetM => rightHold-rightCompensation;
        public float GoalM => goal;
        public float SpeedMPerSec => WsgGripperController.ClosureSpeedMPerSec;
        public string StopError { get; private set; }="";
        public bool ContactRecoveryActive => recoveryStep>=0;
        public float FaultStopLeftMeasuredM { get; private set; }
        public float FaultStopRightMeasuredM { get; private set; }
        public float FaultStopLeftTargetM { get; private set; }
        public float FaultStopRightTargetM { get; private set; }
        public long FaultStopSequence { get; private set; } = -1;

        public WsgAsymmetricClosureGuard(WsgJointPair joints, WsgContactSessionCoordinator contact,
                                         Collider leftVisiblePad, Collider rightVisiblePad,
                                         float closingGoalM)
        {
            Need(joints!=null && contact!=null && contact.BindFromFirstSide &&
                 !contact.Held && !contact.SessionBound && contact.FaultReason=="" &&
                 leftVisiblePad!=null && rightVisiblePad!=null && leftVisiblePad!=rightVisiblePad,
                 "WSG_CLOSURE_FRESH_FIRST_SIDE_SESSION_REQUIRED");
            Need(leftVisiblePad.GetComponentInParent<ArticulationBody>()==joints.Left &&
                 rightVisiblePad.GetComponentInParent<ArticulationBody>()==joints.Right,
                 "WSG_CLOSURE_PAD_BINDING_MISMATCH");
            goal=WsgJointPair.Metres(closingGoalM);
            pair=joints;coordinator=contact;leftPad=leftVisiblePad;rightPad=rightVisiblePad;
            pair.Read(out leftCommand,out rightCommand);
            Need(goal<=leftCommand && goal<=rightCommand,"WSG_CLOSURE_CANNOT_COMMAND_OPENING");
            previousWall=Time.realtimeSinceStartupAsDouble;
            deadline=previousWall+Math.Max(leftCommand-goal,rightCommand-goal)/SpeedMPerSec+2.5;
        }

        static void Need(bool ok,string reason){if(!ok)throw new InvalidOperationException(reason);}
        void Live()
        {Need(!disposed,"WSG_CLOSURE_DISPOSED");Need(FaultReason=="","WSG_CLOSURE_FAULTED: "+FaultReason);}

        public void BeginPhysicsStep(long measurementSequence)
        {
            Live();
            try
            {
                Need(!stepOpen && measurementSequence>sequence &&
                    (sequence<0 || measurementSequence==sequence+1),"WSG_CLOSURE_PHYSICS_CURSOR");
                Need(Time.fixedDeltaTime==.005f,"WSG_CLOSURE_NATIVE_5MS_REQUIRED");
                double wall=Time.realtimeSinceStartupAsDouble;
                Need(wall>=previousWall && wall-previousWall<=.25,"WSG_CLOSURE_STALE_OR_REVERSED_SAMPLE");
                Need(wall<=deadline,"WSG_CLOSURE_DEADLINE_EXCEEDED");
                Need(coordinator.FaultReason=="","WSG_CLOSURE_CONTACT_FAULT: "+coordinator.FaultReason);
                pair.Read(out var measuredLeft,out var measuredRight);
                coordinator.ValidateBeforeClosingAdvance();
                coordinator.BeginPhysicsStep(measurementSequence);
                // Retained preload must leave tracking headroom even while
                // proof is valid: the following native step can lose proof.
                // Supported jaws may only relieve preload, never advance it.
                // Only an already contacted, missing-proof side may take up.
                if(leftBody!=null && LeftStopped)
                    UpdateContactPreload(measuredLeft,leftHold,ref leftCompensation,ContactRecoveryActive&&!LeftHeld);
                if(rightBody!=null && RightStopped)
                    UpdateContactPreload(measuredRight,rightHold,ref rightCompensation,ContactRecoveryActive&&!RightHeld);
                float l=LeftStopped?LeftHoldTargetM:Mathf.MoveTowards(leftCommand,goal,SpeedMPerSec*.005f);
                float r=RightStopped?RightHoldTargetM:Mathf.MoveTowards(rightCommand,goal,SpeedMPerSec*.005f);
                pair.WriteTargets(l,r);
                leftCommand=l;rightCommand=r;sequence=measurementSequence;previousWall=wall;stepOpen=true;
            }
            catch(Exception error){Fault(error.Message);throw;}
        }

        public bool CompletePhysicsStep(out string reason)
        {
            Live();
            try
            {
                Need(stepOpen,"WSG_CLOSURE_NO_OPEN_STEP");stepOpen=false;
                bool bilateral=coordinator.CompletePhysicsStep(out var contactReason);
                Need(coordinator.FaultReason=="","WSG_CLOSURE_CONTACT_FAULT: "+coordinator.FaultReason);
                pair.Read(out var left,out var right);
                if(coordinator.Held)
                {
                    Need(bilateral && BilateralSameBody,"WSG_CLOSURE_HELD_GEOMETRY_INVALID: "+contactReason);
                    CheckHeld(left,right);reason="held_contact_checked";return true;
                }
                ObserveSide(leftPad,coordinator.CurrentLeftSupport,left,ref leftProvisional,ref leftHold,ref leftBody,true);
                ObserveSide(rightPad,coordinator.CurrentRightSupport,right,ref rightProvisional,ref rightHold,ref rightBody,false);
                Need(leftBody==null || rightBody==null || leftBody==rightBody,"WSG_CLOSURE_DIFFERENT_CONTACT_TARGETS");
                bool missingStoppedProof=(LeftStopped&&!LeftHeld)||(RightStopped&&!RightHeld);
                if(missingStoppedProof && sequence>coordinator.BoundAtSequence)
                {
                    // Current native settling can momentarily separate an old
                    // contact when the second finger arrives. Stop all further
                    // free close advance. Any later recovery is limited to
                    // the bounded slow correction on the missing-proof side.
                    if(!LeftStopped){leftHold=left;leftProvisional=true;}
                    if(!RightStopped){rightHold=right;rightProvisional=true;}
                    if(!ContactRecoveryActive){recoveryStep=sequence;recoveryWall=Time.realtimeSinceStartupAsDouble;}
                }
                // A paused jaw that has NEVER contacted a body is not
                // a lost contact needing bounded actuator take-up. Once every
                // actually contacted side is proved again, resume the
                // still-free side at the unchanged slow close speed.
                if(ContactRecoveryActive && (leftBody!=null||rightBody!=null) &&
                    (leftBody==null||LeftHeld) && (rightBody==null||RightHeld))
                {
                    if(leftBody==null){leftProvisional=false;leftCompensation=0;leftCommand=left;}
                    if(rightBody==null){rightProvisional=false;rightCompensation=0;rightCommand=right;}
                    recoveryStep=-1;recoveryWall=-1;
                }
                CheckHeld(left,right);
                if(NoGrasp){reason=NoGraspReason;return false;}
                // Retain the recovery budget, but distinguish unsuccessful
                // contact from a safety fault. This grants no attachment.
                if(ContactRecoveryActive && (sequence-recoveryStep>=200 ||
                    Time.realtimeSinceStartupAsDouble-recoveryWall>=1.0))
                { EndWithoutGrasp("CONTACT_NOT_STABLE");reason=NoGraspReason;return false; }
                bool leftFreeAtEnd=!LeftStopped && leftCommand==goal &&
                    Mathf.Abs(left-goal)<=WsgGripperController.PositionToleranceM;
                bool rightFreeAtEnd=!RightStopped && rightCommand==goal &&
                    Mathf.Abs(right-goal)<=WsgGripperController.PositionToleranceM;
                // Two provisional first callbacks are NOT a completed empty
                // stroke. Let the next native steps establish their proofs.
                if(!ContactRecoveryActive && !BilateralSameBody && (leftFreeAtEnd||rightFreeAtEnd) &&
                    (LeftStopped||leftFreeAtEnd) && (RightStopped||rightFreeAtEnd))
                { EndWithoutGrasp("NO_BILATERAL_CONTACT_AT_END_OF_STROKE");reason=NoGraspReason;return false; }
                // First contact stops the free stroke. Bounded correction
                // never advances a side while its current proof is valid.
                float l=LeftStopped?LeftHoldTargetM:leftCommand,r=RightStopped?RightHoldTargetM:rightCommand;
                pair.WriteTargets(l,r);leftCommand=l;rightCommand=r;
                reason=ContactRecoveryActive?"contact_recovery_bounded_reacquire":
                    BilateralSameBody?"bilateral_verified_measured_hold":
                    LeftHeld||RightHeld?"one_side_verified_measured_hold":
                    LeftStopped||RightStopped?"first_callback_provisional_stop":"slow_closing";
                return bilateral && BilateralSameBody;
            }
            catch(Exception error){Fault(error.Message);reason=FaultReason;return false;}
        }

        void UpdateContactPreload(float measured,float measuredFirstHold,ref float compensation,bool reacquire)
        {
            float ceiling=Mathf.Min(MaximumContactDriveCompensationM,Mathf.Max(0,measuredFirstHold-goal));
            // Anti-windup: a rigid object can prevent the previous take-up
            // target being reached. Do not keep adding actuator error when
            // its measured tracking budget is already used. Retain the
            // normal 20um settling reserve; CheckStoppedSide still enforces
            // the full 1mm recovery bound after the native step.
            float trackingCeiling=Mathf.Max(0,measuredFirstHold-measured+
                MaximumRecoveryTrackingErrorM-HoldExcursionM);
            float next=Mathf.Min(ceiling,compensation+(reacquire?RecoverySpeedMPerSec*.005f:0));
            compensation=Mathf.Min(next,trackingCeiling);
        }

        void ObserveSide(Collider pad,WsgSideContactProof support,float measured,
                         ref bool provisional,ref float hold,ref Rigidbody body,bool isLeft)
        {
            bool held=isLeft?LeftHeld:RightHeld;
            if(held || provisional)
            {
                if(support==null)
                {if(isLeft)LeftHeld=false;else RightHeld=false;provisional=true;return;}
                Need(support.physicsSequence==sequence && (body==null || support.body==body),
                     "WSG_CLOSURE_VERIFIED_SIDE_TARGET_CHANGED");
                Need(SurfaceAllowed(support.physicalGapM) && SurfaceAllowed(support.visibleGapM),
                     "WSG_CLOSURE_SIDE_STRICT_GAP_REJECTED");
                if(isLeft)LeftHeld=true;else RightHeld=true;
                body=support.body;provisional=false;return;
            }
            if(coordinator.NativeDiscovery.TryGetSideContact(pad,out var raw,out _))
            {
                Need(raw.physicsSequence==sequence && raw.body!=null,"WSG_CLOSURE_STALE_SIDE_CALLBACK");
                hold=measured;body=raw.body;provisional=true;
                if(support!=null && support.physicsSequence==sequence && support.body==body &&
                   SurfaceAllowed(support.physicalGapM) && SurfaceAllowed(support.visibleGapM))
                {if(isLeft)LeftHeld=true;else RightHeld=true;provisional=false;}
            }
        }

        static bool SurfaceAllowed(double gap)=>!double.IsNaN(gap) && !double.IsInfinity(gap) && gap<=0 && gap>=-.0008;

        void EndWithoutGrasp(string reason)
        {
            Need(!coordinator.Held,"WSG_CANNOT_DOWNGRADE_ATTACHED_CONTACT_LOSS");
            // Stop jaws before publishing quality completion; a failed stop
            // must still enter the ordinary safety-fault path.
            string error=pair.StopBestEffort();
            Need(error=="","WSG_NO_GRASP_JAW_STOP_FAILED: "+error);
            NoGrasp=true;NoGraspReason=reason;
            FaultStopSequence=sequence;
            try
            {
                FaultStopLeftMeasuredM=pair.Left.jointPosition[0];FaultStopRightMeasuredM=pair.Right.jointPosition[0];
                FaultStopLeftTargetM=pair.Left.xDrive.target;FaultStopRightTargetM=pair.Right.xDrive.target;
            }
            catch { }
        }

        [Serializable] public struct CloseSample
        {
            public long sequence;
            public double wall_sec;
            public float left_m,right_m,left_hold_m,right_hold_m;
            public float left_compensation_m,right_compensation_m;
            public float left_min_m,left_max_m,right_min_m,right_max_m;
            public float left_drive_target_m,right_drive_target_m;
            public float left_recovery_tracking_error_m,right_recovery_tracking_error_m,recovery_tracking_limit_m;
            public bool left_stopped,right_stopped,left_held,right_held,recovery_active;
            public bool left_support_present,right_support_present;
            public long left_support_sequence,right_support_sequence;
            public double left_physical_gap_m,left_visible_gap_m,right_physical_gap_m,right_visible_gap_m;
            public string contact_query;
        }
        [Serializable] public sealed class CloseFaultSnapshot
        {
            public string reason;
            public int capacity,total_samples;
            public long stop_sequence;
            public float stop_left_m,stop_right_m;
            public CloseSample[] samples;
        }
        const int CloseSampleCapacity=64;
        readonly CloseSample[] closeSamples=new CloseSample[CloseSampleCapacity];
        int closeSampleCount;

        // Values already read by the controller; no query, allocation or IO.
        void ObserveClose(float left,float right)
        {
            var l=coordinator.CurrentLeftSupport;var r=coordinator.CurrentRightSupport;
            closeSamples[closeSampleCount%CloseSampleCapacity]=new CloseSample {
                sequence=sequence,wall_sec=Time.realtimeSinceStartupAsDouble,
                left_m=left,right_m=right,left_hold_m=leftHold,right_hold_m=rightHold,
                left_compensation_m=leftCompensation,right_compensation_m=rightCompensation,
                left_min_m=leftHold-leftCompensation-HoldExcursionM,left_max_m=leftHold+HoldExcursionM,
                right_min_m=rightHold-rightCompensation-HoldExcursionM,right_max_m=rightHold+HoldExcursionM,
                left_drive_target_m=leftCommand,right_drive_target_m=rightCommand,
                left_recovery_tracking_error_m=LeftStopped?left-(leftHold-leftCompensation):0,
                right_recovery_tracking_error_m=RightStopped?right-(rightHold-rightCompensation):0,
                recovery_tracking_limit_m=ContactRecoveryActive?MaximumRecoveryTrackingErrorM:0,
                left_stopped=LeftStopped,right_stopped=RightStopped,left_held=LeftHeld,right_held=RightHeld,
                recovery_active=ContactRecoveryActive,left_support_present=l!=null,right_support_present=r!=null,
                left_support_sequence=l==null?-1:l.physicsSequence,right_support_sequence=r==null?-1:r.physicsSequence,
                left_physical_gap_m=l==null?0:l.physicalGapM,left_visible_gap_m=l==null?0:l.visibleGapM,
                right_physical_gap_m=r==null?0:r.physicalGapM,right_visible_gap_m=r==null?0:r.visibleGapM,
                contact_query=coordinator.QueryDiagnostic,
            };
            closeSampleCount++;
        }

        // Caller invokes this only after StopAndRevoke has attempted jaw AND
        // arm stop. No geometric query and no policy change occur here.
        public string FaultSnapshotJson()
        {
            int n=Math.Min(closeSampleCount,CloseSampleCapacity);
            var copy=new CloseSample[n];
            for(int i=0;i<n;i++)copy[i]=closeSamples[(closeSampleCount-n+i)%CloseSampleCapacity];
            return JsonUtility.ToJson(new CloseFaultSnapshot {reason=FaultReason!=""?FaultReason:NoGraspReason,capacity=CloseSampleCapacity,
                total_samples=closeSampleCount,stop_sequence=FaultStopSequence,
                stop_left_m=FaultStopLeftMeasuredM,stop_right_m=FaultStopRightMeasuredM,samples=copy});
        }

        void CheckHeld(float left,float right)
        {
            ObserveClose(left,right);
            if(!CheckStoppedSide(LeftStopped,LeftHeld,coordinator.CurrentLeftSupport,leftBody,sequence,
                left,leftHold,leftCompensation,ContactRecoveryActive,"WSG_CLOSURE_LEFT_HOLD_EXCURSION") ||
               !CheckStoppedSide(RightStopped,RightHeld,coordinator.CurrentRightSupport,rightBody,sequence,
                right,rightHold,rightCompensation,ContactRecoveryActive,"WSG_CLOSURE_RIGHT_HOLD_EXCURSION"))
                EndWithoutGrasp("UNSUPPORTED_HOLD_EXCURSION");
        }

        // Current physical AND visible support already passed discovery,
        // finite-face, body/layout, backing and environment checks upstream.
        // A first-touch q is not the object's current contact surface. Never
        // advance a supported jaw or manufacture dwell. Excess actuator
        // preload may be relieved while leaving these contact gates intact.
        static bool CheckStoppedSide(bool stopped,bool held,WsgSideContactProof support,Rigidbody body,
                                     long step,float measured,float firstHold,float compensation,bool recovering,string reason)
        {
            if(!stopped)return true;
            bool insideOldPositionWindow=measured>=firstHold-compensation-HoldExcursionM &&
                                         measured<=firstHold+HoldExcursionM;
            bool currentStrictSupport=held && support!=null && body!=null && support.body==body &&
                support.physicsSequence==step && SurfaceAllowed(support.physicalGapM) && SurfaceAllowed(support.visibleGapM);
            Need(WsgJointPair.Finite(measured) && measured>=0 && measured<=WsgJointPair.TravelM,reason);
            bool boundedRecoveryTracking=recovering &&
                Mathf.Abs(measured-(firstHold-compensation))<=MaximumRecoveryTrackingErrorM;
            return currentStrictSupport || (recovering?boundedRecoveryTracking:insideOldPositionWindow);
        }

        public void CheckWallDeadline()
        {
            if(disposed || FaultReason!="")return;
            double wall=Time.realtimeSinceStartupAsDouble;
            if(wall>deadline)Fault("WSG_CLOSURE_DEADLINE_EXCEEDED");
        }
        void Fault(string reason)
        {
            StopError=pair.StopBestEffort();stepOpen=false;
            if(FaultReason=="")FaultReason=reason;
            coordinator.MarkClosureAborted(FaultReason);
            // Diagnostics follow the actual stop, never gate it. The next
            // native physics step may move q, so later q is not this receipt.
            try
            {
                FaultStopLeftMeasuredM=pair.Left.jointPosition[0];FaultStopRightMeasuredM=pair.Right.jointPosition[0];
                FaultStopLeftTargetM=pair.Left.xDrive.target;FaultStopRightTargetM=pair.Right.xDrive.target;
                FaultStopSequence=sequence;
            }
            catch { }
        }
        public void Dispose()
        {if(disposed)return;StopError=pair.StopBestEffort();stepOpen=false;disposed=true;}
    }
}
