using System;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // The caller supplies collision checks for this already prepared scene.
    // This does not select a target or infer a model grasp.
    public sealed class WsgCarryContext
    {
        public readonly Transform Tool;
        public readonly Action<Rigidbody,Vector3,Quaternion> CheckPayloadPose;
        public readonly bool CollisionSweepEnabled;
        public WsgCarryContext(Transform tool,Action<Rigidbody,Vector3,Quaternion> checkPayloadPose,
                               bool collisionSweepEnabled=true)
        {
            WsgJointPair.Need(tool!=null&&checkPayloadPose!=null,"WSG_CARRY_CONTEXT_REQUIRED");
            Tool=tool;CheckPayloadPose=checkPayloadPose;CollisionSweepEnabled=collisionSweepEnabled;
        }
    }

    // Created ONLY after the command's native bilateral gate grants its hold.
    // Freeze the actual relative pose: no recentering, scaling or reparenting.
    // This remains simulation assistance, not friction-based load support.
    public sealed class WsgAuxiliaryCarry
    {
        readonly WsgCarryContext context;
        readonly Rigidbody body;
        readonly Vector3 localPosition;
        readonly Quaternion localRotation;
        Vector3 previousPosition;
        Quaternion previousRotation;
        public Vector3 LinearVelocity {get;private set;}
        public Vector3 AngularVelocity {get;private set;}
        public int Updates {get;private set;}
        public int SweepSamples {get;private set;}
        public WsgAuxiliaryCarry(Rigidbody authenticatedHeldTarget,WsgCarryContext carry)
        {
            WsgJointPair.Need(authenticatedHeldTarget!=null&&authenticatedHeldTarget.isKinematic&&carry!=null,
                "WSG_GATE_OWNED_KINEMATIC_CARRY_REQUIRED");
            body=authenticatedHeldTarget;context=carry;
            localPosition=context.Tool.InverseTransformPoint(body.position);
            localRotation=Quaternion.Inverse(context.Tool.rotation)*body.rotation;
            previousPosition=body.position;previousRotation=body.rotation;
        }

        public void FollowAfterPhysics()
        {
            WsgJointPair.Need(body!=null&&body.isKinematic&&context.Tool!=null,"WSG_CARRIED_TARGET_STATE_CHANGED");
            var next=context.Tool.TransformPoint(localPosition);
            var rotation=context.Tool.rotation*localRotation;
            var dq=rotation*Quaternion.Inverse(previousRotation);
            dq.ToAngleAxis(out var angle,out var axis);if(angle>180)angle-=360;
            LinearVelocity=(next-previousPosition)/Time.fixedDeltaTime;
            AngularVelocity=Mathf.Abs(angle)<.000001f?Vector3.zero:axis*(angle*Mathf.Deg2Rad/Time.fixedDeltaTime);
            int count=Mathf.Max(1,Mathf.CeilToInt(Vector3.Distance(previousPosition,next)/.0005f),
                Mathf.CeilToInt(Quaternion.Angle(previousRotation,rotation)/.5f));
            WsgJointPair.Need(count<=100,"WSG_PAYLOAD_SWEEP_STEP_TOO_LARGE");
            // Query the complete bounded step before writing its destination.
            for(int n=1;context.CollisionSweepEnabled&&n<=count;n++)
            {
                context.CheckPayloadPose(body,Vector3.Lerp(previousPosition,next,(float)n/count),
                    Quaternion.Slerp(previousRotation,rotation,(float)n/count));SweepSamples++;
            }
            if(!context.CollisionSweepEnabled)context.CheckPayloadPose(body,next,rotation);
            body.position=next;body.rotation=rotation;
            body.transform.SetPositionAndRotation(next,rotation);Physics.SyncTransforms();
            previousPosition=body.position;previousRotation=body.rotation;Updates++;
        }
    }
}
