using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using WsgTargetSurfaces;

namespace VLA.RobotPlatform.Controllers
{
    // Runtime-specific scene code must resolve the callback-proven Rigidbody
    // into explicit member bindings.  It may inspect the current target's
    // collider/visible-mesh structure, but it cannot select by object name,
    // prompt, Unity handle, or model truth.
    public interface IWsgTargetSurfaceResolver
    {
        bool TryResolve(Rigidbody body, IReadOnlyCollection<Collider> touchedMembers,
                        out FrozenTargetSurfaces surfaces, out string reason);
    }

    public sealed class WsgContactSessionCoordinator : IDisposable
    {
        readonly WsgNativeContactDiscovery discovery;
        readonly IWsgTargetSurfaceResolver resolver;
        readonly BoxCollider leftPad, rightPad;
        readonly Collider palm;
        readonly IEnumerable<Collider> backing, environment;
        readonly Mesh visiblePad;
        readonly WsgContactEnvironment sceneContext;
        readonly bool collisionAbortEnabled;
        public bool BindFromFirstSide { get; }
        WsgContactSession session;
        FrozenTargetSurfaces resolvedSurfaces;
        bool disposed;
        string faultReason = "";

        internal string Diagnostic => session==null?"unbound":session.Diagnostic;
        public bool SessionBound => session != null;
        public bool Held => session != null && session.Held;
        public bool OrdinaryHeldContactLost => session != null && session.OrdinaryHeldContactLost;
        public int ConsecutiveContactSteps => session == null ? 0 : session.ConsecutiveContactSteps;
        public WsgNativeContactCandidate LastCandidate { get; private set; }
        public string FaultReason => faultReason;
        public CompoundProof CurrentProof => session == null ? null : session.CurrentProof;
        public WsgSideContactProof CurrentLeftSupport => session == null ? null : session.CurrentLeftSupport;
        public WsgSideContactProof CurrentRightSupport => session == null ? null : session.CurrentRightSupport;
        internal string QueryDiagnostic => session == null ? "session_not_bound" : session.QueryDiagnostic;
        public GameObject Target => session == null ? null : session.Target;
        public long BoundAtSequence { get; private set; } = -1;
        internal WsgNativeContactDiscovery NativeDiscovery => discovery;

        public WsgContactSessionCoordinator(WsgNativeContactDiscovery nativeDiscovery,
            IWsgTargetSurfaceResolver targetResolver, BoxCollider left, BoxCollider right,
            Collider handPalm, IEnumerable<Collider> handBacking,
            IEnumerable<Collider> sceneEnvironment, Mesh padMesh, bool bindFromFirstSide=false,
            WsgContactEnvironment sceneEnvironmentContext=null,bool collisionAbortEnabled=true)
        {
            Need(nativeDiscovery != null && targetResolver != null && left != null && right != null &&
                 handPalm != null && handBacking != null && sceneEnvironment != null && padMesh != null,
                 "WSG_COORDINATOR_BINDINGS_REQUIRED");
            discovery = nativeDiscovery; resolver = targetResolver; leftPad = left; rightPad = right;
            palm = handPalm; backing = handBacking.ToArray(); environment = sceneEnvironment.ToArray(); visiblePad = padMesh;
            sceneContext=sceneEnvironmentContext;
            this.collisionAbortEnabled=collisionAbortEnabled;
            if(sceneContext!=null)
                Need(sceneContext.AllMembers.SequenceEqual(environment)&&
                     sceneContext.CollisionAbortEnabled==collisionAbortEnabled,"WSG_COMPLETE_SCENE_CONTEXT_REQUIRED");
            BindFromFirstSide = bindFromFirstSide;
            if(BindFromFirstSide)discovery.EnableClosingSafety(palm,backing,visiblePad,collisionAbortEnabled);
        }

        internal void ValidateBeforeClosingAdvance()
        {
            Live();Need(BindFromFirstSide,"WSG_FIRST_SIDE_CLOSURE_REQUIRED");
            ValidateResolvedLayout();
            var members=new Collider[]{leftPad,rightPad,palm}.Concat(backing).ToArray();
            foreach(var member in members)
                Need(member!=null && member.enabled && !member.isTrigger && member.gameObject.activeInHierarchy,
                     "WSG_CLOSING_HAND_MEMBER_CHANGED");
            foreach(var owner in members.Select(value=>value.GetComponentInParent<ArticulationBody>()).Distinct())
            {
                Need(owner!=null,"WSG_CLOSING_HAND_OWNER_CHANGED");
                var actual=owner.GetComponentsInChildren<Collider>(true)
                    .Where(value=>value.GetComponentInParent<ArticulationBody>()==owner && !value.isTrigger).ToArray();
                var expected=members.Where(value=>value.GetComponentInParent<ArticulationBody>()==owner).ToArray();
                Need(actual.Length==expected.Length && actual.All(expected.Contains),"WSG_CLOSING_HAND_MEMBERSHIP_CHANGED");
            }
            if(sceneContext!=null)
            {sceneContext.ValidateBeforeAdvance(members,leftPad,rightPad);return;}
            if(!collisionAbortEnabled)return;
            foreach(var obstacle in environment)
            {
                Need(obstacle!=null && obstacle.enabled && !obstacle.isTrigger && obstacle.gameObject.activeInHierarchy,
                     "WSG_CLOSING_ENVIRONMENT_MEMBER_CHANGED");
                foreach(var member in members)
                    Need(!Physics.ComputePenetration(member,member.transform.position,member.transform.rotation,
                        obstacle,obstacle.transform.position,obstacle.transform.rotation,out _,out _),
                        "WSG_CLOSING_ENVIRONMENT_CONTACT");
            }
        }

        internal void MarkClosureAborted(string reason)
        { if(faultReason=="")faultReason="WSG_CLOSURE_ABORTED: "+reason; }

        internal void ValidateResolvedLayout()
        {
            sceneContext?.ValidateInventory();
            if(resolvedSurfaces!=null && resolver is IWsgResolvedSurfaceGuard guard)
                guard.ValidateResolved(resolvedSurfaces);
        }

        public void BeginPhysicsStep(long measurementSequence)
        {
            Live(); ValidateResolvedLayout(); discovery.BeginPhysicsStep(measurementSequence);
            if (session != null) session.BeginPhysicsStep(measurementSequence);
        }

        // The first bilateral callback only establishes a target candidate.
        // The contact gate starts on the next physics step, so its dwell count
        // never includes evidence collected before its own relay was installed.
        public bool CompletePhysicsStep(out string reason)
        {
            Live(); discovery.EndPhysicsStep();
            if(BindFromFirstSide && discovery.ClosingContactVeto!="")
            { reason=faultReason=discovery.ClosingContactVeto;return false; }
            if (session != null)
            {
                bool valid = session.CompletePhysicsStep(out reason);
                if (!valid && !OrdinaryHeldContactLost && reason != "MISSING_SAME_STEP_BILATERAL_CONTACT" && faultReason == "")
                    faultReason = reason;
                if (faultReason != "") { reason = faultReason; return false; }
                return valid;
            }
            if (faultReason != "") { reason = faultReason; return false; }
            try
            {
                bool bilateral=discovery.TryGetBilateralCandidate(out var candidate, out reason);
                Rigidbody body; Collider[] touched;
                if (bilateral)
                {
                    LastCandidate=candidate;body=candidate.body;
                    touched=new[] {candidate.leftMember,candidate.rightMember};
                }
                else
                {
                    if (!BindFromFirstSide) return false;
                    bool hasLeft=discovery.TryGetSideContact(leftPad,out var left,out _);
                    bool hasRight=discovery.TryGetSideContact(rightPad,out var right,out _);
                    if (!hasLeft && !hasRight) return false;
                    Need(!hasLeft || !hasRight || left.body==right.body,"WSG_FIRST_SIDE_DIFFERENT_TARGETS");
                    body=hasLeft?left.body:right.body;
                    touched=hasLeft&&hasRight?new[]{left.member,right.member}:new[]{hasLeft?left.member:right.member};
                }
                if (!resolver.TryResolve(body, touched, out var surfaces, out reason))
                { reason = faultReason = reason == "" ? "WSG_TARGET_SURFACE_RESOLUTION_FAILED" : reason; return false; }
                Need(surfaces != null && surfaces.Body == body,
                     "WSG_RESOLVED_SURFACES_BODY_MISMATCH");
                // This body comes from this step's native callback,
                // never from the client handle or a scene lookup.
                sceneContext?.BindNativeTarget(body,touched,surfaces);
                resolvedSurfaces=surfaces;
                session = new WsgContactSession(leftPad, rightPad, palm, backing,
                                                sceneContext==null?environment:sceneContext.NonTargetMembers,
                                                visiblePad, surfaces,ValidateResolvedLayout,collisionAbortEnabled);
                BoundAtSequence = discovery.PhysicsSequence;
                reason = "candidate_bound_next_physics_step"; return false;
            }
            catch (Exception error)
            {
                reason = faultReason = error.Message; session = null; return false;
            }
        }

        public bool TryAttach(string expectedHandle, Func<GameObject, string> sceneValidator,
                              out string reason)
        {
            Live();
            if (faultReason != "") { reason = "WSG_CONTACT_SESSION_FAULTED: " + faultReason; return false; }
            if (session == null) { reason = "WSG_CONTACT_SESSION_NOT_BOUND"; return false; }
            try { session.Attach(expectedHandle, sceneValidator); reason = ""; return true; }
            catch (Exception error) { reason = error.Message; return false; }
        }

        public bool ValidateHeld(out string reason)
        {
            Live();
            if (faultReason != "") { reason = faultReason; return false; }
            if (session == null) { reason = "WSG_CONTACT_SESSION_NOT_BOUND"; return false; }
            bool valid = session.ValidateHeld(out reason);
            if (!valid && !OrdinaryHeldContactLost) faultReason = reason;
            return valid;
        }

        public void Release() { Live(); Need(session != null, "WSG_CONTACT_SESSION_NOT_BOUND"); session.Release(); }
        public void Revoke(Vector3 carriedVelocity, Vector3 carriedAngularVelocity)
        { Live(); Need(session != null, "WSG_CONTACT_SESSION_NOT_BOUND"); session.Revoke(carriedVelocity, carriedAngularVelocity); }

        static void Need(bool ok, string reason) { if (!ok) throw new InvalidOperationException(reason); }
        void Live() { Need(!disposed, "WSG_COORDINATOR_DISPOSED"); }

        public void Dispose()
        {
            if (disposed) return;
            if (session != null && session.Held)
                throw new InvalidOperationException("WSG_HELD_SESSION_MUST_RELEASE_OR_REVOKE_FIRST");
            session?.Dispose(); session = null; disposed = true; discovery.Dispose();
        }
    }
}
