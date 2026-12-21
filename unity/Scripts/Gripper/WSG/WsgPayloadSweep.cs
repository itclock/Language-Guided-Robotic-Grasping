using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Sweep the callback-proven payload, not a requested handle. Every member
    // follows its frozen rigid pose. Original finger contact remains checked by
    // the contact gate; palm/arm and every non-target scene member stay solid.
    public sealed class WsgPayloadSweep
    {
        public const float SupportQueryToleranceM=.000002f;
        readonly Transform root;
        readonly WsgContactEnvironment environment;
        readonly Collider[] fingers;
        sealed class SupportSeal
        {
            public readonly Rigidbody Owner;
            public readonly Matrix4x4 Pose;
            public SupportSeal(Collider value){Owner=value.attachedRigidbody;Pose=value.transform.localToWorldMatrix;}
            public bool Matches(Collider value)
            {
                if(value==null||value.attachedRigidbody!=Owner||!Immovable(value))return false;
                var current=value.transform.localToWorldMatrix;
                for(int i=0;i<16;i++)if(Pose[i]!=current[i])return false;
                return true;
            }
        }
        readonly Dictionary<Collider,SupportSeal> initialSupports=new Dictionary<Collider,SupportSeal>();
        Rigidbody target;
        Collider[] members;
        Vector3 initialPosition;
        public int Checks {get;private set;}
        public int SupportMembers=>initialSupports.Count;
        public Collider RejectedObstacle {get;private set;}
        public float RejectedDepthM {get;private set;}
        public Vector3 RejectedDirection {get;private set;}
        public Vector3 RejectedPosition {get;private set;}
        public bool RejectedInitialSupport {get;private set;}
        public Vector3 InitialPosition=>initialPosition;
        public float MaximumAcceptedSupportDepthM {get;private set;}

        static bool Immovable(Collider value)=>value.attachedRigidbody==null||value.attachedRigidbody.isKinematic;

        public WsgPayloadSweep(Transform robotRoot,WsgContactEnvironment context,IEnumerable<Collider> ownedFingerMembers)
        {
            WsgJointPair.Need(robotRoot!=null&&context!=null&&ownedFingerMembers!=null,"WSG_PAYLOAD_SWEEP_CONTEXT_REQUIRED");
            root=robotRoot;environment=context;fingers=ownedFingerMembers.ToArray();
            WsgJointPair.Need(fingers.Length==10&&fingers.Distinct().Count()==10,"WSG_EXACT_OWNED_FINGER_MEMBERS_REQUIRED");
        }

        void Bind(Rigidbody body)
        {
            WsgJointPair.Need(environment.NativeTargetBound&&body!=null&&body.isKinematic,"WSG_NATIVE_HELD_PAYLOAD_REQUIRED");
            members=body.GetComponentsInChildren<Collider>(true);
            WsgJointPair.Need(members.Length==environment.ExcludedTargetMembers&&members.Length>0&&
                members.All(value=>value.attachedRigidbody==body&&value.enabled&&!value.isTrigger&&
                    (value is BoxCollider||value is MeshCollider mesh&&mesh.convex)),"WSG_FROZEN_PAYLOAD_MEMBERS_REQUIRED");
            target=body;initialPosition=body.position;
            // A 2um downward QUERY (never a body move) recognizes an initial
            // gravity support. A fixed kinematic Rigidbody is also immovable
            // (the actual scene table has one); seal owner and exact pose so
            // moving/replaced/dynamic supports never acquire an exemption.
            // Only that initial support, with upward normal,
            // retains the existing 2um support-query allowance on placement.
            foreach(var member in members)
            foreach(var obstacle in environment.NonTargetMembers)
                if(Immovable(obstacle)&&Physics.ComputePenetration(member,
                    member.transform.position-Vector3.up*SupportQueryToleranceM,member.transform.rotation,
                    obstacle,obstacle.transform.position,obstacle.transform.rotation,out var direction,out var depth)&&
                    depth<=SupportQueryToleranceM*2&&Vector3.Dot(direction,Vector3.up)>=.95f)
                    initialSupports[obstacle]=new SupportSeal(obstacle);
            Debug.Log("WSG_PAYLOAD_SUPPORT_BOUND: count="+initialSupports.Count+
                ";kinematic="+initialSupports.Count(row=>row.Value.Owner!=null)+
                ";tolerance_m="+SupportQueryToleranceM.ToString("R",System.Globalization.CultureInfo.InvariantCulture));
        }

        public void Check(Rigidbody body,Vector3 position,Quaternion rotation)
        {
            environment.ValidateInventory();
            if(target==null)Bind(body);
            WsgJointPair.Need(body==target&&body.isKinematic&&environment.NativeTargetBound,"WSG_PAYLOAD_BINDING_CHANGED");
            var robot=root.GetComponentsInChildren<Collider>(true).Where(value=>value.enabled&&!value.isTrigger&&
                value.gameObject.activeInHierarchy&&!fingers.Contains(value)).ToArray();
            foreach(var member in members)
            {
                WsgJointPair.Need(member!=null&&member.attachedRigidbody==body&&member.enabled&&!member.isTrigger,
                    "WSG_PAYLOAD_MEMBER_CHANGED");
                var relative=Quaternion.Inverse(body.rotation)*(member.transform.position-body.position);
                var localRotation=Quaternion.Inverse(body.rotation)*member.transform.rotation;
                var nextPosition=position+rotation*relative;
                var nextRotation=rotation*localRotation;
                foreach(var obstacle in environment.NonTargetMembers)
                {
                    if(!Physics.ComputePenetration(member,nextPosition,nextRotation,obstacle,
                        obstacle.transform.position,obstacle.transform.rotation,out var direction,out var depth))continue;
                    bool support=initialSupports.TryGetValue(obstacle,out var seal)&&seal.Matches(obstacle)&&
                        depth<=SupportQueryToleranceM&&Vector3.Dot(direction,Vector3.up)>=.95f&&
                        position.y>=initialPosition.y-SupportQueryToleranceM;
                    if(support)MaximumAcceptedSupportDepthM=Mathf.Max(MaximumAcceptedSupportDepthM,depth);
                    if(!support){RejectedObstacle=obstacle;RejectedDepthM=depth;RejectedDirection=direction;
                        RejectedPosition=position;RejectedInitialSupport=initialSupports.ContainsKey(obstacle);
                    throw new InvalidOperationException("WSG_PAYLOAD_ENVIRONMENT_COLLISION;depth_m="+
                        depth.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+
                        ";up_dot="+Vector3.Dot(direction,Vector3.up).ToString("R",System.Globalization.CultureInfo.InvariantCulture)+
                        ";initial_support="+RejectedInitialSupport);}
                }
                foreach(var obstacle in robot)
                    WsgJointPair.Need(!Physics.ComputePenetration(member,nextPosition,nextRotation,obstacle,
                        obstacle.transform.position,obstacle.transform.rotation,out _,out _),"WSG_PAYLOAD_ROBOT_COLLISION");
            }
            Checks++;
        }
    }
}
