using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using WsgTargetSurfaces;

namespace VLA.RobotPlatform.Controllers
{
    public interface IWsgResolvedSurfaceGuard
    {
        void ValidateResolved(FrozenTargetSurfaces surfaces);
    }

    // Called only AFTER native contact has established the Rigidbody. The
    // component layout, not object names, prompts, handles or nearest-object
    // heuristics, binds each physical member to its co-located visible mesh.
    // This class never creates/replaces geometry, moves a body or grants hold.
    public sealed class WsgTargetSurfaceResolver : IWsgTargetSurfaceResolver, IWsgResolvedSurfaceGuard
    {
        sealed class VisualState
        {
            public MeshFilter filter;
            public MeshRenderer renderer;
            public Mesh mesh;
            public bool enabled, active, forcedOff;
        }
        Rigidbody resolvedBody;
        FrozenTargetSurfaces resolved;
        VisualState[] layout;
        static void Need(bool ok,string why)=>WsgJointPair.Need(ok,why);

        static VisualState[] ReadLayout(Rigidbody body)
        {
            var filters=body.GetComponentsInChildren<MeshFilter>(true);
            var renderers=body.GetComponentsInChildren<Renderer>(true);
            Need(renderers.All(value=>value is MeshRenderer) && renderers.Length==filters.Length,
                 "WSG_STATIC_MESH_RENDERER_LAYOUT_REQUIRED");
            var entries=new List<VisualState>();
            foreach(var filter in filters)
            {
                var own=filter.GetComponents<MeshRenderer>();
                Need(filter.GetComponents<MeshFilter>().Length==1 && own.Length==1 &&
                     filter.GetComponentInParent<Rigidbody>()==body,"WSG_COLOCATED_UNIQUE_VISIBLE_LAYOUT_REQUIRED");
                entries.Add(new VisualState{filter=filter,renderer=own[0],mesh=filter.sharedMesh,
                    enabled=own[0].enabled,active=filter.gameObject.activeInHierarchy,forcedOff=own[0].forceRenderingOff});
            }
            return entries.ToArray();
        }

        public bool TryResolve(Rigidbody body,IReadOnlyCollection<Collider> touchedMembers,
                               out FrozenTargetSurfaces surfaces,out string reason)
        {
            surfaces=null;reason="";
            try
            {
                Need(resolved==null,"WSG_RESOLVER_ALREADY_BOUND");
                Need(body!=null && !body.isKinematic && body.gameObject.activeInHierarchy &&
                     body.detectCollisions,"WSG_DISCOVERED_DYNAMIC_BODY_REQUIRED");
                Need(touchedMembers!=null && touchedMembers.Count>=1 && touchedMembers.Count<=2,
                     "WSG_CURRENT_NATIVE_MEMBERS_REQUIRED");
                var members=body.GetComponentsInChildren<Collider>(true);
                Need(members.Length>=1 && members.Length<=32 && touchedMembers.All(members.Contains),
                     "WSG_FOREIGN_OR_UNSUPPORTED_MEMBER_SET");
                Need(members.All(value=>value.enabled && !value.isTrigger &&
                    value.gameObject.activeInHierarchy && value.attachedRigidbody==body),
                    "WSG_INACTIVE_TRIGGER_OR_NESTED_MEMBER");
                var visual=ReadLayout(body);
                var bindings=new List<MemberBinding>();
                foreach(var member in members)
                {
                    Need(member is BoxCollider || member is MeshCollider mesh && mesh.convex,
                         "WSG_MATCHED_BOX_OR_CONVEX_PROXY_REQUIRED");
                    var entry=visual.SingleOrDefault(value=>value.filter.gameObject==member.gameObject);
                    bool visible=entry!=null && entry.enabled && entry.active && !entry.forcedOff;
                    bindings.Add(new MemberBinding(member,visible?entry.filter:null,
                        visible?MemberRole.VisibleGripSurface:MemberRole.SupportOnly));
                }
                Need(visual.Where(value=>value.enabled && value.active && !value.forcedOff)
                    .All(value=>bindings.Any(binding=>binding.visible==value.filter)),
                    "WSG_VISIBLE_MESH_WITHOUT_PHYSICAL_MEMBER");
                Need(touchedMembers.All(member=>bindings.Any(binding=>binding.collider==member &&
                    binding.role==MemberRole.VisibleGripSurface)),"WSG_DISCOVERED_MEMBER_NOT_VISIBLE");
                var frozen=new FrozenTargetSurfaces(body,bindings);
                // Failed construction leaves this resolver reusable and does
                // not claim a target, alter colliders or cache partial proof.
                resolvedBody=body;resolved=frozen;layout=visual;surfaces=frozen;return true;
            }
            catch(Exception error){reason=error.Message;return false;}
        }

        public void ValidateResolved(FrozenTargetSurfaces surfaces)
        {
            Need(resolved!=null && ReferenceEquals(resolved,surfaces) && resolvedBody!=null &&
                 surfaces.Body==resolvedBody,"WSG_RESOLVED_LAYOUT_BINDING_CHANGED");
            var current=ReadLayout(resolvedBody);
            Need(current.Length==layout.Length && current.All(now=>layout.Any(old=>
                old.filter==now.filter && old.renderer==now.renderer && old.mesh==now.mesh &&
                old.enabled==now.enabled && old.active==now.active && old.forcedOff==now.forcedOff)),
                "WSG_RESOLVED_VISIBLE_LAYOUT_CHANGED");
            // The existing FrozenTargetSurfaces validates all physical members,
            // parent chains, bound visible frames and periodic mesh contents.
            // This guard adds the previously unbound renderer/filter inventory.
        }
    }
}
