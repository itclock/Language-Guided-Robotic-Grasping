using System;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Explicit physical-member pairs only. Descendant finger members must not
    // be mistaken for palm members and disable finger-to-finger collisions.
    public sealed class WsgSelfCollisionFilter : MonoBehaviour
    {
        [SerializeField] private Collider palm;
        [SerializeField] private Collider[] fingerMembers;
        void Awake() { Apply(); }
        public int Apply()
        {
            WsgJointPair.Need(palm != null && fingerMembers != null && fingerMembers.Length == 10,
                             "WSG_PHYSICAL_SELF_COLLISION_BINDINGS_REQUIRED");
            var owner = palm.GetComponentInParent<ArticulationBody>();
            foreach(var member in fingerMembers)
                WsgJointPair.Need(member != null && !member.isTrigger &&
                    member.GetComponentInParent<ArticulationBody>() != owner,
                    "WSG_PALM_FINGER_PHYSICAL_OWNERSHIP_REQUIRED");
            foreach(var member in fingerMembers) Physics.IgnoreCollision(palm,member,true);
            return fingerMembers.Length;
        }
    }
}
