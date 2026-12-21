using System;
using System.Linq;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Local wiring, not a perception backend or target selector. The caller
    // must supply the actual arm stop and the existing scene permission gate.
    public sealed class WsgRuntimeContactBinding
    {
        readonly Transform root,tool;
        readonly BoxCollider left,right;
        readonly Collider palm;
        readonly Collider[] backing,hand;
        readonly Mesh visible;
        readonly Action stopArm,motionPermission;
        readonly bool collisionAbortEnabled;
        public WsgContactEnvironment CurrentEnvironment {get;private set;}
        public WsgPayloadSweep CurrentPayloadSweep {get;private set;}

        WsgRuntimeContactBinding(Transform robotRoot,Transform tool0,BoxCollider leftPad,BoxCollider rightPad,
            Collider body,Collider[] backs,Mesh padMesh,Action actualArmStop,Action sceneMotionPermission,
            bool collisionAbortEnabled)
        {
            root=robotRoot;tool=tool0;left=leftPad;right=rightPad;palm=body;
            backing=backs;visible=padMesh;stopArm=actualArmStop;motionPermission=sceneMotionPermission;
            this.collisionAbortEnabled=collisionAbortEnabled;
            hand=new Collider[]{left,right}.Concat(backing).ToArray();
        }

        public static int PrimeNativeCallbacks(BoxCollider left,BoxCollider right)
        {
            WsgJointPair.Need(left!=null&&right!=null,"WSG_REAL_PADS_REQUIRED_FOR_CALLBACK_PRIMING");
            var leftOwner=left.GetComponentInParent<ArticulationBody>();var rightOwner=right.GetComponentInParent<ArticulationBody>();
            var palm=leftOwner.transform.parent.GetComponentInParent<ArticulationBody>();
            var owners=new[]{leftOwner,rightOwner,palm};
            var receivers=owners.SelectMany(owner=>owner.GetComponentsInChildren<Collider>(true)
                .Where(member=>member.GetComponentInParent<ArticulationBody>()==owner).Select(member=>member.gameObject))
                .Concat(owners.Select(owner=>owner.gameObject)).Distinct().ToArray();
            foreach(var value in receivers)
            {
                var recorder=value.GetComponent<WsgNativeContactRecorder>();
                if(recorder==null)recorder=value.AddComponent<WsgNativeContactRecorder>();
                WsgJointPair.Need(recorder.owner==null,"WSG_CANNOT_PRIME_OWNED_RECORDER");
            }
            return receivers.Length;
        }

        public static WsgRuntimeContactBinding Create(Transform root,Transform tool,
            BoxCollider left,BoxCollider right,Action stopArm,Action motionPermission,
            bool collisionAbortEnabled=false)
        {
            WsgJointPair.Need(root!=null&&tool!=null&&left!=null&&right!=null&&left!=right&&
                stopArm!=null&&motionPermission!=null,"WSG_COMPLETE_RUNTIME_CALLBACKS_REQUIRED");
            WsgToolAxisEvidence.Inspect(root,tool,left,right);
            var leftBody=left.GetComponentInParent<ArticulationBody>();
            var rightBody=right.GetComponentInParent<ArticulationBody>();
            WsgJointPair.Need(leftBody!=null&&rightBody!=null&&leftBody!=rightBody&&
                leftBody.transform.IsChildOf(root)&&rightBody.transform.IsChildOf(root),"WSG_RUNTIME_PAD_OWNERS_REQUIRED");
            var palmOwner=leftBody.transform.parent.GetComponentInParent<ArticulationBody>();
            WsgJointPair.Need(palmOwner!=null&&rightBody.transform.parent.GetComponentInParent<ArticulationBody>()==palmOwner,
                "WSG_COMMON_PALM_OWNER_REQUIRED");
            var palm=palmOwner.GetComponentsInChildren<Collider>(true)
                .Single(value=>value.GetComponentInParent<ArticulationBody>()==palmOwner);
            var backs=new[]{leftBody,rightBody}.SelectMany(body=>body.GetComponentsInChildren<Collider>(true))
                .Where(value=>value!=left&&value!=right).ToArray();
            WsgJointPair.Need(backs.Length==8&&backs.All(value=>value is MeshCollider mesh&&mesh.convex),
                "WSG_EIGHT_REAL_BACKING_MEMBERS_REQUIRED");
            var visible=leftBody.GetComponentsInChildren<MeshFilter>(true).Single().sharedMesh;
            WsgJointPair.Need(visible!=null,"WSG_REAL_VISIBLE_PAD_REQUIRED");
            return new WsgRuntimeContactBinding(root,tool,left,right,palm,backs,visible,stopArm,motionPermission,
                collisionAbortEnabled);
        }

        public void Begin(WsgGripperController controller,float position,long id,string expectedHandle)
        {
            WsgJointPair.Need(controller!=null&&controller.RobotRoot==root,"WSG_RUNTIME_CONTROLLER_BINDING_CHANGED");
            motionPermission();
            WsgToolAxisEvidence.Inspect(root,tool,left,right);
            // No exclusion or handle lookup before the actual native callback.
            var environment=WsgContactEnvironment.Capture(root,collisionAbortEnabled);
            var sweep=collisionAbortEnabled?new WsgPayloadSweep(root,environment,hand):null;
            Action<Rigidbody,Vector3,Quaternion> checkPayload=(body,position,rotation)=>environment.ValidateInventory();
            if(sweep!=null)checkPayload=sweep.Check;
            controller.BeginContactCommand(position,id,expectedHandle,new WsgTargetSurfaceResolver(),
                palm,backing,environment.AllMembers,visible,stopArm,
                new WsgCarryContext(tool,checkPayload,collisionAbortEnabled),environment,collisionAbortEnabled);
            CurrentEnvironment=environment;CurrentPayloadSweep=sweep;
        }
    }
}
