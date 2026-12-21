using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using WsgGeneralContact;
using G = WsgInstalledGrip.InstalledGripGeometry;

namespace VLA.RobotPlatform.Controllers
{
    public sealed class WsgNativeSideContact
    {
        public readonly long physicsSequence;
        public readonly Collider pad;
        public readonly Collider member;
        public readonly Rigidbody body;
        public readonly Vector3 point;
        internal WsgNativeSideContact(long sequence, Collider source, Collider other,
                                       Rigidbody value, Vector3 witness)
        { physicsSequence=sequence;pad=source;member=other;body=value;point=witness; }
    }

    // A candidate is created only from native Collision callbacks observed in
    // one physics step.  It is not a handle lookup and it is not a query-only
    // geometric guess.
    public sealed class WsgNativeContactCandidate
    {
        public readonly long physicsSequence;
        public readonly Rigidbody body;
        public readonly Collider leftMember;
        public readonly Collider rightMember;
        public readonly Vector3 leftPoint;
        public readonly Vector3 rightPoint;

        internal WsgNativeContactCandidate(long sequence, Rigidbody value,
                                            Collider left, Collider right,
                                            Vector3 leftWitness, Vector3 rightWitness)
        {
            physicsSequence = sequence; body = value; leftMember = left;
            rightMember = right; leftPoint = leftWitness; rightPoint = rightWitness;
        }
    }

    // Observe both the collider and its native articulation owner. Some Unity
    // collision messages arrive only at the owner of a compound collider.
    // The identical callback receiver now has its own serializable MonoScript.

    public sealed class WsgNativeContactDiscovery : IDisposable
    {
        const float MaximumPenetrationM = .0008f;
        const string ClosingCallbackOverpenetration = "WSG_CLOSING_CALLBACK_OVERPENETRATION";
        readonly Collider leftPad, rightPad;
        readonly ArticulationBody handOwner;
        readonly ArticulationBody leftOwner, rightOwner;
        readonly Dictionary<GameObject, WsgNativeContactRecorder> recorders =
            new Dictionary<GameObject, WsgNativeContactRecorder>();
        readonly List<Observation> observations = new List<Observation>();
        readonly HashSet<KeyValuePair<Collider,Rigidbody>> backingContacts = new HashSet<KeyValuePair<Collider,Rigidbody>>();
        Collider[] closingHand;
        Collider closingPalm;
        List<Vector3[]> closingTriangles;
        ContactPoint? closingOverpenetration;
        bool collisionAbortEnabled=true;
        long sequence = -1;
        bool stepOpen, disposed;
        public int NativeCallbacks { get; private set; }
        public int EligibleContacts { get; private set; }
        internal long PhysicsSequence => sequence;
        internal string ClosingContactVeto { get; private set; } = "";

        sealed class Observation
        {
            public long sequence;
            public Collider source, other;
            public Rigidbody body;
            public Vector3 point;
        }

        [Serializable]
        sealed class ClosingOverpenetrationDetail
        {
            public long physics_sequence;
            public string finger;
            public bool inner_pad;
            public string source_collider, other_collider, other_body;
            public float penetration_m, limit_m;
            public Vector3 point_world_unity_m, normal_world_unity;
            public Vector3 point_source_frame_m;
            public float normal_dot_source_forward;
        }

        public WsgNativeContactDiscovery(Collider leftVisiblePad, Collider rightVisiblePad,
                                         ArticulationBody owner)
        {
            Need(leftVisiblePad != null && rightVisiblePad != null &&
                 leftVisiblePad != rightVisiblePad && owner != null,
                 "WSG_DISCOVERY_BINDINGS_REQUIRED");
            leftPad = leftVisiblePad; rightPad = rightVisiblePad; handOwner = owner;
            leftOwner = leftPad.GetComponentInParent<ArticulationBody>();
            rightOwner = rightPad.GetComponentInParent<ArticulationBody>();
            var pads = new[] { leftPad, rightPad };
            foreach (var pad in pads)
                Need(pad.GetComponentInParent<ArticulationBody>() != null &&
                     pad.transform.IsChildOf(handOwner.transform), "WSG_DISCOVERY_PAD_OWNER_MISMATCH");
            var objects = pads.Select(pad => pad.gameObject).Concat(pads.Select(
                pad => pad.GetComponentInParent<ArticulationBody>().gameObject)).Distinct().ToArray();
            // Validate both sides before claiming either recorder.
            foreach (var value in objects)
                Need(value.GetComponent<WsgNativeContactRecorder>() == null ||
                     value.GetComponent<WsgNativeContactRecorder>().owner == null,
                     "WSG_DISCOVERY_RECORDER_ALREADY_BOUND");
            try { foreach (var value in objects) AddRecorder(value); }
            catch { Dispose(); throw; }
        }

        static void Need(bool ok, string reason)
        { if (!ok) throw new InvalidOperationException(reason); }

        void AddRecorder(GameObject value)
        {
            var recorder = value.GetComponent<WsgNativeContactRecorder>();
            if (recorder == null) recorder = value.AddComponent<WsgNativeContactRecorder>();
            recorder.owner = this; recorders.Add(value, recorder);
        }

        internal void EnableClosingSafety(Collider palm, IEnumerable<Collider> backing, Mesh visiblePad,
                                          bool collisionAbortEnabled=true)
        {
            this.collisionAbortEnabled=collisionAbortEnabled;
            Live();Need(!stepOpen && sequence<0 && closingHand==null,"WSG_CLOSING_SAFETY_BIND_ONCE_BEFORE_PHYSICS");
            var members=new[]{leftPad,rightPad,palm}.Concat(backing).ToArray();
            Need(members.Length==11 && members.Distinct().Count()==11 && members.All(value=>value!=null),
                 "WSG_CLOSING_EXACT_HAND_MEMBERS_REQUIRED");
            var vertices=visiblePad.vertices;var indices=visiblePad.triangles;
            var triangles=new List<Vector3[]>();
            for(int i=0;i<indices.Length;i+=3)
                if(vertices[indices[i]].z==-.009f && vertices[indices[i+1]].z==-.009f && vertices[indices[i+2]].z==-.009f)
                    triangles.Add(new[]{vertices[indices[i]],vertices[indices[i+1]],vertices[indices[i+2]]});
            Need(triangles.Count==2,"WSG_CLOSING_VISIBLE_PAD_TRIANGLES_REQUIRED");
            var objects=members.Select(value=>value.gameObject).Concat(members.Select(value=>
                value.GetComponentInParent<ArticulationBody>().gameObject)).Distinct().ToArray();
            foreach(var value in objects)
            {
                var recorder=value.GetComponent<WsgNativeContactRecorder>();
                Need(recorder==null || recorder.owner==null || ReferenceEquals(recorder.owner,this),
                     "WSG_DISCOVERY_RECORDER_ALREADY_BOUND");
            }
            foreach(var value in objects)if(!recorders.ContainsKey(value))AddRecorder(value);
            closingHand=members;closingPalm=palm;closingTriangles=triangles;
        }

        public void BeginPhysicsStep(long measurementSequence)
        {
            Live();
            Need(!stepOpen && measurementSequence > sequence &&
                 (sequence < 0 || measurementSequence == sequence + 1),
                 "WSG_DISCOVERY_PHYSICS_CURSOR");
            Need(leftPad != null && rightPad != null && handOwner != null &&
                 leftPad.enabled && rightPad.enabled && !leftPad.isTrigger && !rightPad.isTrigger &&
                 leftPad.gameObject.activeInHierarchy && rightPad.gameObject.activeInHierarchy &&
                 leftPad.GetComponentInParent<ArticulationBody>() == leftOwner &&
                 rightPad.GetComponentInParent<ArticulationBody>() == rightOwner &&
                 leftPad.transform.IsChildOf(handOwner.transform) && rightPad.transform.IsChildOf(handOwner.transform),
                 "WSG_DISCOVERY_PAD_BINDING_CHANGED");
            sequence = measurementSequence; observations.Clear(); backingContacts.Clear(); NativeCallbacks = EligibleContacts = 0;
            ClosingContactVeto = "";
            closingOverpenetration = null;
            stepOpen = true;
        }

        public bool TryGetBilateralCandidate(out WsgNativeContactCandidate candidate,
                                             out string reason)
        {
            Live(); Need(stepOpen == false, "WSG_DISCOVERY_STEP_STILL_OPEN");
            candidate = null; reason = "NO_BILATERAL_NATIVE_CONTACT";
            var groups = observations.Where(value => value.sequence == sequence)
                .GroupBy(value => value.body).Where(group => group.Key != null).ToArray();
            var matches = new List<WsgNativeContactCandidate>();
            foreach (var group in groups)
            {
                var left = group.FirstOrDefault(value => value.source == leftPad);
                var right = group.FirstOrDefault(value => value.source == rightPad);
                if (left == null || right == null) continue;
                matches.Add(new WsgNativeContactCandidate(sequence, group.Key,
                    left.other, right.other, left.point, right.point));
            }
            Need(matches.Count <= 1, "WSG_DISCOVERY_AMBIGUOUS_BILATERAL_TARGET");
            if (matches.Count == 1)
            {
                candidate = matches[0]; reason = "native_same_body_bilateral_callback"; return true;
            }
            return false;
        }

        public bool TryGetSideContact(Collider pad, out WsgNativeSideContact contact,
                                      out string reason)
        {
            Live(); Need(!stepOpen, "WSG_DISCOVERY_STEP_STILL_OPEN");
            Need(pad == leftPad || pad == rightPad, "WSG_DISCOVERY_UNKNOWN_PAD");
            var values = observations.Where(value => value.sequence == sequence && value.source == pad)
                .OrderBy(value => value.body == null ? 0 : value.body.GetInstanceID())
                .ThenBy(value => value.other == null ? 0 : value.other.GetInstanceID()).ToArray();
            if (values.Length == 0)
            { contact=null; reason="NO_NATIVE_SIDE_CONTACT"; return false; }
            var bodies = values.Select(value => value.body).Distinct().ToArray();
            Need(bodies.Length == 1, "WSG_DISCOVERY_AMBIGUOUS_SIDE_TARGET");
            var first = values[0];
            contact = new WsgNativeSideContact(sequence, pad, first.other, first.body, first.point);
            reason = "native_side_contact"; return true;
        }

        internal void Record(GameObject receiver, Collision collision)
        {
            if (disposed || !stepOpen || !recorders.ContainsKey(receiver) || collision == null) return;
            NativeCallbacks++;
            for (int i = 0; i < collision.contactCount; i++)
            {
                var contact = collision.GetContact(i);
                var source = contact.thisCollider;
                if(closingHand!=null && closingHand.Contains(source) && contact.otherCollider!=null &&
                   !contact.otherCollider.transform.IsChildOf(handOwner.transform))
                {
                    string veto="";
                    if(float.IsNaN(contact.separation)||float.IsInfinity(contact.separation)||!Finite(contact.point)||!Finite(contact.normal))
                        veto="WSG_CLOSING_NONFINITE_CONTACT";
                    else if(contact.separation<=0)
                    {
                        var otherBody=contact.otherCollider.attachedRigidbody;
                        if(source==closingPalm)
                        {if(collisionAbortEnabled)veto="WSG_CLOSING_PALM_CONTACT";}
                        else if(otherBody==null || otherBody.isKinematic)
                        {if(collisionAbortEnabled)veto="WSG_CLOSING_STATIC_OR_KINEMATIC_CONTACT";}
                        else
                        {
                            try
                            {
                                var local=new Frame(source.transform).Local(new D3(contact.point));
                                bool visiblePad = source == leftPad || source == rightPad;
                                float penetration = Mathf.Max(0f, -contact.separation);
                                if (!visiblePad)
                                {
                                    if(!collisionAbortEnabled)continue;
                                    if(contact.separation < -MaximumPenetrationM)veto=ClosingCallbackOverpenetration;
                                    else if(WsgContactRolePolicy.IsAdjacentBacking(
                                        source,(BoxCollider)leftPad,(BoxCollider)rightPad,contact.normal,penetration,contact.point))
                                        backingContacts.Add(new KeyValuePair<Collider,Rigidbody>(
                                            WsgContactRolePolicy.PadForMember(source,(BoxCollider)leftPad,(BoxCollider)rightPad),otherBody));
                                    else veto="WSG_CLOSING_NON_INNER_PAD_CONTACT";
                                }
                                else if(Math.Abs(local.z+(double).009f)>MaximumPenetrationM+.000002 ||
                                   Math.Abs(Vector3.Dot(contact.normal,source.transform.forward))<.95f)
                                {if(collisionAbortEnabled)veto="WSG_CLOSING_NON_INNER_PAD_CONTACT";}
                                else if(contact.separation < -MaximumPenetrationM)
                                    veto=ClosingCallbackOverpenetration;
                            }
                            catch(Exception error){veto="WSG_CLOSING_CONTACT_FRAME_INVALID: "+error.Message;}
                        }
                    }
                    if (ClosingContactVeto == "" && veto != "")
                    {
                        ClosingContactVeto = veto;
                        // Copy the first veto's contact value. Names and JSON
                        // are resolved only after the arm and jaw stop.
                        if (veto == ClosingCallbackOverpenetration)
                            closingOverpenetration = contact;
                    }
                }
                if ((source != leftPad && source != rightPad) || contact.otherCollider == null ||
                    float.IsNaN(contact.separation) || float.IsInfinity(contact.separation) ||
                    contact.separation > 0f || contact.separation < -MaximumPenetrationM ||
                    !Finite(contact.point) || !Finite(contact.normal)) continue;
                var body = contact.otherCollider.attachedRigidbody;
                if (body == null || body.isKinematic || contact.otherCollider.transform.IsChildOf(handOwner.transform)) continue;
                if(!collisionAbortEnabled)
                {
                    var local=new Frame(source.transform).Local(new D3(contact.point));
                    if(Math.Abs(local.z+(double).009f)>MaximumPenetrationM+.000002 ||
                       Math.Abs(Vector3.Dot(contact.normal,source.transform.forward))<.95f ||
                       closingTriangles==null || !G.OnPad(local.Float,closingTriangles))continue;
                }
                EligibleContacts++;
                observations.Add(new Observation { sequence = sequence, source = source,
                    other = contact.otherCollider, body = body, point = contact.point });
            }
        }

        public void EndPhysicsStep()
        {
            Live(); Need(stepOpen, "WSG_DISCOVERY_NO_OPEN_PHYSICS_STEP"); stepOpen = false;
            if(collisionAbortEnabled)foreach (var backing in backingContacts)
                if (!observations.Any(value => value.sequence == sequence && value.body == backing.Value && value.source == backing.Key))
                    if (ClosingContactVeto == "")
                        ClosingContactVeto = "WSG_CLOSING_BACKING_WITHOUT_PAD_CONTACT";
        }

        internal string ClosingOverpenetrationJson()
        {
            if (!closingOverpenetration.HasValue)
                return "";

            var sample = closingOverpenetration.Value;
            var source = sample.thisCollider;
            var other = sample.otherCollider;
            var body = other != null ? other.attachedRigidbody : null;
            var owner = source != null ? source.GetComponentInParent<ArticulationBody>() : null;
            return JsonUtility.ToJson(new ClosingOverpenetrationDetail {
                physics_sequence = sequence,
                finger = owner == null ? "unknown" :
                    owner == leftOwner ? "left" : owner == rightOwner ? "right" : "other",
                inner_pad = source != null && (source == leftPad || source == rightPad),
                source_collider = source != null ? source.name : "",
                other_collider = other != null ? other.name : "",
                other_body = body != null ? body.name : "",
                penetration_m = -sample.separation,
                limit_m = MaximumPenetrationM,
                point_world_unity_m = sample.point,
                normal_world_unity = sample.normal,
                point_source_frame_m = source != null ? new Frame(source.transform).Local(new D3(sample.point)).Float : Vector3.zero,
                normal_dot_source_forward = source != null ? Vector3.Dot(sample.normal, source.transform.forward) : 0f
            });
        }

        static bool Finite(Vector3 value) =>
            !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) &&
            !float.IsNaN(value.z) && !float.IsInfinity(value.z);

        void Live() { Need(!disposed, "WSG_DISCOVERY_DISPOSED"); }

        public void Dispose()
        {
            if (disposed) return;
            disposed = true; stepOpen = false; observations.Clear();
            foreach (var recorder in recorders.Values)
            {
                if (recorder == null) continue;
                recorder.owner = null;
#if UNITY_EDITOR
                if (!Application.isPlaying) UnityEngine.Object.DestroyImmediate(recorder);
#endif
                // In Play, retain an unowned recorder for the next session.
                // Deferred Destroy would prevent safe same-frame rebinding.
            }
            recorders.Clear();
        }
    }
}
