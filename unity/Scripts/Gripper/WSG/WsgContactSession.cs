using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using VLA.RobotPlatform.Core;
using WsgTargetSurfaces;
using WsgGeneralContact;
using G = WsgInstalledGrip.InstalledGripGeometry;

namespace VLA.RobotPlatform.Controllers
{
    public sealed class WsgSideContactProof
    {
        public readonly long physicsSequence;
        public readonly Rigidbody body;
        public readonly Collider member;
        public readonly double physicalGapM, visibleGapM;
        internal WsgSideContactProof(long sequence, Rigidbody target, Collider collider,
                                     double physical, double visible)
        { physicsSequence=sequence;body=target;member=collider;physicalGapM=physical;visibleGapM=visible; }
    }

    // This session only wraps the already checked contact gate. It does NOT
    // discover/select a model target or resolve an expected handle to choose it.
    public interface IWsgContactSession : IDisposable
    {
        bool Held { get; }
        GameObject Target { get; }
        int ConsecutiveContactSteps { get; }
        void BeginPhysicsStep(long measurementSequence);
        bool CompletePhysicsStep(out string reason);
        void Attach(string expectedHandle, Func<GameObject, string> sceneValidator);
        bool ValidateHeld(out string reason);
        void Release();
        void Revoke(Vector3 carriedVelocity, Vector3 carriedAngularVelocity);
    }

    public sealed class WsgContactSession : IWsgContactSession
    {
        readonly CompoundContactGate gate;
        readonly Rigidbody target;
        readonly CompoundContactRelay[] relays;
        readonly FrozenTargetSurfaces surfaces;
        readonly Action validateResolvedLayout;
        readonly List<Vector3[]> padTriangles = new List<Vector3[]>();
        long lastSequence = -1;
        bool stepPending, disposed;
        internal string Diagnostic => "callbacks="+gate.CallbackCount+" left="+gate.NativeLeft+" right="+gate.NativeRight+" "+gate.LastQueries;
        // Already evaluated by the gate in this step; no extra geometry query.
        internal string QueryDiagnostic => gate.LastQueries;
        public bool Held => !disposed && gate.Held;
        public bool OrdinaryHeldContactLost => gate.OrdinaryHeldContactLost;
        public GameObject Target => target == null ? null : target.gameObject;
        public int ConsecutiveContactSteps => gate.ContactStreak;
        public CompoundProof CurrentProof { get; private set; }
        public WsgSideContactProof CurrentLeftSupport { get; private set; }
        public WsgSideContactProof CurrentRightSupport { get; private set; }

        public WsgContactSession(BoxCollider left, BoxCollider right, Collider palm,
            IEnumerable<Collider> backing, IEnumerable<Collider> environment,
            Mesh visiblePad, FrozenTargetSurfaces surfaces, Action layoutValidator=null,bool collisionAbortEnabled=true)
        {
            WsgJointPair.Need(left != null && right != null && palm != null && surfaces != null,
                             "WSG_CONTACT_BINDINGS_REQUIRED");
            target = surfaces.Body;
            this.surfaces = surfaces;
            validateResolvedLayout = layoutValidator;
            var vertices = visiblePad.vertices; var indices = visiblePad.triangles;
            for (int i=0;i<indices.Length;i+=3)
                if (vertices[indices[i]].z==-.009f && vertices[indices[i+1]].z==-.009f && vertices[indices[i+2]].z==-.009f)
                    padTriangles.Add(new[] { vertices[indices[i]], vertices[indices[i+1]], vertices[indices[i+2]] });
            WsgJointPair.Need(padTriangles.Count==2, "WSG_TWO_VISIBLE_INNER_PAD_TRIANGLES_REQUIRED");
            var backings = backing.ToArray();
            var colliders = new Collider[] { left, right, palm }.Concat(backings).ToArray();
            WsgJointPair.Need(colliders.All(value => value != null), "WSG_HAND_MEMBER_UNAVAILABLE");
            var objects = colliders.Select(value => value.gameObject).Concat(
                colliders.Select(value => value.GetComponentInParent<ArticulationBody>())
                         .Where(value => value != null).Select(value => value.gameObject)).Distinct().ToArray();
            foreach (var value in objects)
            {
                var relay = value.GetComponent<CompoundContactRelay>();
                WsgJointPair.Need(relay == null || relay.owner == null, "WSG_CONTACT_RELAY_STILL_OWNED");
            }
            try
            {
                gate = new CompoundContactGate(left, right, palm, backings, environment, visiblePad, surfaces,
                    collisionAbortEnabled);
                // Local, opt-in diagnostics reuse the gate's existing query
                // trace. This flag never supplies support, dwell or a permit.
                gate.CaptureQueryDiagnostic = System.IO.File.Exists(System.IO.Path.Combine(
                    Application.dataPath, "..", "Library", "RobotPlatformControl", "contact_query_diagnostics.enabled"));
                relays = objects.Select(value => value.GetComponent<CompoundContactRelay>())
                                .Where(value => value != null).ToArray();
            }
            catch
            {
                // Constructor failure can happen after a relay was claimed.
                // All owners were null above; Unity main-thread construction
                // cannot interleave another session. Release only that scope.
                foreach (var value in objects)
                {
                    var relay = value.GetComponent<CompoundContactRelay>();
                    if (relay != null) relay.owner = null;
                }
                throw;
            }
        }

        void Live() => WsgJointPair.Need(!disposed, "WSG_CONTACT_SESSION_DISPOSED");
        public void BeginPhysicsStep(long measurementSequence)
        {
            Live();
            validateResolvedLayout?.Invoke();
            WsgJointPair.Need(!stepPending && measurementSequence > lastSequence &&
                             (lastSequence < 0 || measurementSequence == lastSequence + 1),
                             "WSG_CONTACT_PHYSICS_CURSOR");
            lastSequence = measurementSequence; stepPending = true;
            CurrentProof = null; CurrentLeftSupport = CurrentRightSupport = null; gate.BeginStep();
        }

        public bool CompletePhysicsStep(out string reason)
        {
            Live(); WsgJointPair.Need(stepPending, "WSG_NO_COMPLETED_PHYSICS_STEP");
            validateResolvedLayout?.Invoke();
            stepPending = false;
            if (Held) return ValidateHeld(out reason);
            bool valid = gate.Observe(out reason, out var proof);
            CurrentProof = valid ? proof : null;
            if (valid || reason=="MISSING_SAME_STEP_BILATERAL_CONTACT")
            {
                // Observe has already checked ALL hand/target/environment
                // bindings and every callback veto before its bilateral test.
                // Side support only holds a jaw; it grants no attachment.
                CurrentLeftSupport = SideSupport(gate.Left);
                CurrentRightSupport = SideSupport(gate.Right);
            }
            return valid;
        }

        WsgSideContactProof SideSupport(BoxCollider pad)
        {
            var normal = new Frame(pad.transform).InwardNormal.Float;
            foreach (var contact in gate.SnapshotContacts())
            {
                if (contact.step!=gate.Step || contact.separation>0 || (contact.a!=pad && contact.b!=pad)) continue;
                var other=contact.a==pad?contact.b:contact.a;
                if (other==null || other.attachedRigidbody!=target || !surfaces.CanProve(other)) continue;
                var local=new Frame(pad.transform).Local(new D3(contact.point));
                if (Math.Abs(local.z+(double).009f)>SurfaceRules.MaximumPenetrationM+.000002 ||
                    Math.Abs(Vector3.Dot(contact.normal,pad.transform.forward))<.95f ||
                    !G.OnPad(local.Float,padTriangles)) continue;
                double physical=double.MaxValue, visible=double.MaxValue; bool proved=false;
                foreach (var triangle in padTriangles)
                {
                    var patch=triangle.Select(value=>pad.transform.TransformPoint(value)).ToArray();
                    var query=surfaces.QueryForGate(other,normal,patch,false,gate.Step);
                    WsgJointPair.Need(query.physical_gap_m>=-SurfaceRules.MaximumPenetrationM &&
                        query.visible_gap_m>=-SurfaceRules.MaximumPenetrationM, "WSG_SIDE_FINITE_PAD_OVERPENETRATION");
                    physical=Math.Min(physical,query.physical_gap_m);visible=Math.Min(visible,query.visible_gap_m);
                    proved|=query.proved;
                }
                if (proved) return new WsgSideContactProof(lastSequence,target,other,physical,visible);
            }
            return null;
        }

        public void Attach(string expectedHandle, Func<GameObject, string> sceneValidator)
        {
            Live();
            WsgJointPair.Need(!stepPending && !Held && target != null &&
                             gate.ContactStreak >= CompoundContactGate.RequiredDwell,
                             "WSG_REAL_BILATERAL_DWELL_REQUIRED");
            // The target was already established by the native-contact session;
            // the expected handle is an equality assertion, never a selector.
            WsgJointPair.Need(!string.IsNullOrEmpty(expectedHandle) &&
                             SceneObjectHandleRegistry.GetOrCreate(Target) == expectedHandle,
                             "WSG_FROZEN_ANONYMOUS_TARGET_MISMATCH");
            WsgJointPair.Need(sceneValidator != null, "WSG_SCENE_ATTACHMENT_VALIDATOR_REQUIRED");
            var reason = sceneValidator(Target);
            validateResolvedLayout?.Invoke();
            WsgJointPair.Need(string.IsNullOrEmpty(reason), "WSG_SCENE_ATTACHMENT_REJECTED: " + reason);
            var permit = gate.Issue(); // Rechecks native/shape state after scene audit.
            gate.BeginAuxiliaryHold(permit);
        }

        public bool ValidateHeld(out string reason)
        {
            try { Live(); validateResolvedLayout?.Invoke(); gate.ValidateHeld(out _, out _); reason = ""; return true; }
            catch (Exception error) { reason = error.Message; return false; }
        }

        public void Release() { Live(); validateResolvedLayout?.Invoke(); gate.EndAuxiliaryHold(); }
        public void Revoke(Vector3 carriedVelocity, Vector3 carriedAngularVelocity)
        {
            Live();
            if (!gate.Held) return;
            var result = gate.RevokeAuxiliaryHold(carriedVelocity, carriedAngularVelocity);
            WsgJointPair.Need(result.error == "" && result.now_dynamic &&
                             result.pairs_attempted == result.pairs_restored,
                             "WSG_AUXILIARY_REVOKE_INCOMPLETE: " + result.error);
        }

        public void Dispose()
        {
            if (disposed) return;
            WsgJointPair.Need(!gate.Held, "WSG_HELD_SESSION_MUST_RELEASE_OR_REVOKE_FIRST");
            foreach (var relay in relays)
                if (relay != null && ReferenceEquals(relay.owner, gate)) relay.owner = null;
            disposed = true;
        }
    }
}
