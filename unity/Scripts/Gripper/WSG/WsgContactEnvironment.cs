using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using WsgGeneralContact;
using WsgTargetSurfaces;

namespace VLA.RobotPlatform.Controllers
{
    // Contact-role classification shared by the pre-callback inventory guard,
    // native callback veto and target gate. A same-finger backing member may
    // overlap the target's front plane within the existing penetration limit;
    // it never proves contact and never grants attachment.
    internal static class WsgContactRolePolicy
    {
        internal const float MaximumPenetrationM = .0008f;
        internal const float MinimumNormalDot = .95f;

        internal static BoxCollider PadForMember(Collider member, BoxCollider left, BoxCollider right)
        {
            if (member == null || left == null || right == null) return null;
            ArticulationBody owner = member.GetComponentInParent<ArticulationBody>();
            if (owner == null) return null;
            if (owner == left.GetComponentInParent<ArticulationBody>()) return left;
            if (owner == right.GetComponentInParent<ArticulationBody>()) return right;
            return null;
        }

        internal static bool IsAdjacentBacking(Collider member, BoxCollider left, BoxCollider right,
                                               Vector3 normal, float penetrationM)
        {
            BoxCollider pad = PadForMember(member, left, right);
            if (pad == null || member == pad || !(member is MeshCollider mesh) || !mesh.convex ||
                mesh.sharedMesh == null || member.transform != pad.transform || float.IsNaN(penetrationM) ||
                float.IsInfinity(penetrationM) || penetrationM < 0f ||
                penetrationM > MaximumPenetrationM ||
                float.IsNaN(normal.x) || float.IsNaN(normal.y) || float.IsNaN(normal.z) ||
                float.IsInfinity(normal.x) || float.IsInfinity(normal.y) || float.IsInfinity(normal.z) ||
                normal.sqrMagnitude <= 1e-8f)
                return false;
            double front=(double)pad.center.z-(double)pad.size.z*.5;
            return Math.Abs(mesh.sharedMesh.bounds.min.z-front)<=.000002 &&
                Vector3.Dot(normal.normalized, pad.transform.forward.normalized) >= MinimumNormalDot;
        }

        internal static bool IsAdjacentBacking(Collider member, BoxCollider left, BoxCollider right,
                                               Vector3 normal, float penetrationM, Vector3 contactPoint)
        {
            if (!IsAdjacentBacking(member,left,right,normal,penetrationM) ||
                float.IsNaN(contactPoint.x) || float.IsNaN(contactPoint.y) || float.IsNaN(contactPoint.z) ||
                float.IsInfinity(contactPoint.x) || float.IsInfinity(contactPoint.y) || float.IsInfinity(contactPoint.z))
                return false;
            BoxCollider pad=PadForMember(member,left,right);
            if (pad==null) return false;
            D3 local=new Frame(pad.transform).Local(new D3(contactPoint));
            // The backing exemption is only for the same front plane as the
            // visible pad. A front-facing normal alone must not release a
            // rear/side mesh member.
            double front=(double)pad.center.z-(double)pad.size.z*.5;
            return Math.Abs(local.z-front)<=MaximumPenetrationM+.000002;
        }
    }

    // Local scene-collision roles only, not perception or target selection.
    // Begin with ALL physical scene members. Only the coordinator, after a
    // current native callback and visible-member resolution, can partition a
    // target; the contact gate still checks every target member separately.
    public sealed class WsgContactEnvironment
    {
        readonly Collider[] all;
        readonly Dictionary<Collider,Rigidbody> owners;
        readonly Func<Collider[]> readInventory;
        readonly bool collisionAbortEnabled;
        public bool CollisionAbortEnabled=>collisionAbortEnabled;
        readonly List<PenetrationHit> hits=new List<PenetrationHit>(11);
        Collider[] excluded=new Collider[0],nonTarget;
        Rigidbody target;
        public Collider[] AllMembers=>(Collider[])all.Clone();
        public Collider[] NonTargetMembers=>(Collider[])nonTarget.Clone();
        public bool NativeTargetBound=>target!=null;
        public int ExcludedTargetMembers=>excluded.Length;
        public int InventoryChecks{get;private set;}
        public int PreAdvanceChecks{get;private set;}
        public int ProvisionalPadIntersections{get;private set;}
        public int NativeBindCount{get;private set;}
        public Collider RejectedHand {get;private set;}
        public Collider RejectedObstacle {get;private set;}
        public float RejectedDepthM {get;private set;}
        public Vector3 RejectedDirection {get;private set;}

        struct PenetrationHit
        {
            public Collider member;
            public Vector3 direction;
            public float depth;
        }

        public WsgContactEnvironment(IEnumerable<Collider> completeSceneMembers,Func<Collider[]> currentInventory,
                                     bool collisionAbortEnabled=true)
        {
            this.collisionAbortEnabled=collisionAbortEnabled;
            WsgJointPair.Need(completeSceneMembers!=null&&currentInventory!=null,"WSG_SCENE_INVENTORY_REQUIRED");
            all=completeSceneMembers.ToArray();
            WsgJointPair.Need(all.All(value=>value!=null)&&all.Distinct().Count()==all.Length,
                             "WSG_UNIQUE_SCENE_COLLIDERS_REQUIRED");
            owners=all.ToDictionary(value=>value,value=>value.attachedRigidbody);
            nonTarget=all;readInventory=currentInventory;ValidateInventory();
        }

        public static WsgContactEnvironment Capture(Transform robotRoot,bool collisionAbortEnabled=true)
        {
            WsgJointPair.Need(robotRoot!=null,"WSG_ROBOT_ROOT_REQUIRED");
            Func<Collider[]> read=()=>UnityEngine.Object.FindObjectsOfType<Collider>()
                .Where(value=>value.enabled&&!value.isTrigger&&value.gameObject.activeInHierarchy&&
                    !value.transform.IsChildOf(robotRoot)&&value.transform!=robotRoot).ToArray();
            return new WsgContactEnvironment(read(),read,collisionAbortEnabled);
        }

        public void ValidateInventory()
        {
            var now=readInventory();InventoryChecks++;
            WsgJointPair.Need(now!=null&&now.Length==all.Length&&now.Distinct().Count()==now.Length&&
                now.All(value=>value!=null&&owners.ContainsKey(value)&&value.enabled&&!value.isTrigger&&
                    value.gameObject.activeInHierarchy&&value.attachedRigidbody==owners[value]),
                "WSG_SCENE_COLLIDER_INVENTORY_CHANGED");
            WsgJointPair.Need(all.All(value=>value!=null),"WSG_SCENE_COLLIDER_REMOVED");
            if(excluded.Length>0)
                WsgJointPair.Need(target!=null&&excluded.All(value=>value.attachedRigidbody==target),
                                 "WSG_NATIVE_TARGET_OWNER_CHANGED");
        }

        internal void BindNativeTarget(Rigidbody nativeBody,IReadOnlyCollection<Collider> nativeMembers,
                                       FrozenTargetSurfaces surfaces)
        {
            ValidateInventory();
            WsgJointPair.Need(target==null&&NativeBindCount==0&&nativeBody!=null&&!nativeBody.isKinematic&&
                surfaces!=null&&surfaces.Body==nativeBody&&nativeMembers!=null&&nativeMembers.Count>0,
                "WSG_FRESH_NATIVE_SCENE_TARGET_REQUIRED");
            var members=surfaces.MemberColliders;
            WsgJointPair.Need(members.Length>0&&members.All(value=>owners.ContainsKey(value)&&
                owners[value]==nativeBody)&&nativeMembers.All(members.Contains)&&
                all.Where(value=>owners[value]==nativeBody).All(members.Contains),
                "WSG_NATIVE_TARGET_NOT_IN_COMPLETE_INVENTORY");
            target=nativeBody;excluded=members;nonTarget=all.Where(value=>!excluded.Contains(value)).ToArray();
            NativeBindCount++;
        }

        public void ValidateBeforeAdvance(IReadOnlyCollection<Collider> hand,BoxCollider left,BoxCollider right)
        {
            ValidateInventory();PreAdvanceChecks++;
            // Collision opt-out does not disable inventory or target identity.
            if(!collisionAbortEnabled)return;
            foreach(var obstacle in all)
            {
                // Exclusion applies ONLY after callback binding; target/hand
                // overlap remains subject to the original strict target gate.
                if(excluded.Contains(obstacle))continue;
                hits.Clear();
                foreach(var member in hand)
                {
                    if(!Physics.ComputePenetration(member,member.transform.position,member.transform.rotation,
                        obstacle,obstacle.transform.position,obstacle.transform.rotation,out var direction,out var depth))continue;
                    hits.Add(new PenetrationHit{member=member,direction=direction,depth=depth});
                }
                bool leftValid=false,rightValid=false;
                foreach(var hit in hits)
                {
                    if(hit.member!=left&&hit.member!=right)continue;
                    var valid=WsgJointPair.Finite(hit.depth)&&hit.depth>=0f&&hit.depth<=.0008f&&
                        WsgJointPair.Finite(hit.direction.sqrMagnitude)&&hit.direction.sqrMagnitude>1e-8f&&
                        Vector3.Dot(hit.direction.normalized,hit.member.transform.forward.normalized)>=.95f;
                    if(!valid)
                    {
                        RejectedHand=hit.member;RejectedObstacle=obstacle;RejectedDepthM=hit.depth;RejectedDirection=hit.direction;
                        throw new InvalidOperationException("WSG_CLOSING_ENVIRONMENT_CONTACT");
                    }
                    if(hit.member==left)leftValid=true;else rightValid=true;
                }
                foreach(var hit in hits)
                {
                    var member=hit.member;var direction=hit.direction;var depth=hit.depth;
                    var body=obstacle.attachedRigidbody;
                    BoxCollider pad=member==left||member==right?(BoxCollider)member:
                        WsgContactRolePolicy.PadForMember(member,left,right);
                    bool possiblePadContact=target==null&&body!=null&&!body.isKinematic&&pad!=null&&
                        (pad==left?leftValid:rightValid)&&
                        (member==left||member==right||WsgContactRolePolicy.IsAdjacentBacking(
                            member,left,right,direction,depth));
                    // Before native discovery there is no target exemption.
                    // A bounded inner-pad intersection may produce a native
                    // callback in this tick; it grants neither dwell nor hold.
                    if(possiblePadContact)
                    {
                        if (member==left || member==right) ProvisionalPadIntersections++;
                        continue;
                    }
                    RejectedHand=member;RejectedObstacle=obstacle;RejectedDepthM=depth;RejectedDirection=direction;
                    throw new InvalidOperationException("WSG_CLOSING_ENVIRONMENT_CONTACT");
                }
            }
        }
    }
}
