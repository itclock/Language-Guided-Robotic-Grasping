using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using UnityEngine;
using WsgGeneralContact;
using VLA.RobotPlatform.Controllers;
using G=WsgInstalledGrip.InstalledGripGeometry;

namespace WsgTargetSurfaces
{
    // Independent simulation gate. No model-selection, network, monitor-reset,
    // drive or target-following API. Only actual callbacks can create evidence.
    internal sealed class CompoundContactRelay:MonoBehaviour
    {
        internal CompoundContactGate owner;
        void OnCollisionEnter(Collision c){Record(c);}
        void OnCollisionStay(Collision c){Record(c);}
        void Record(Collision c)
        {
            if(owner==null)return;
            for(int i=0;i<c.contactCount;i++)
            {
                var p=c.GetContact(i);
                owner.Record(new SurfaceContact{step=owner.Step,a=p.thisCollider,b=p.otherCollider,point=p.point,normal=p.normal,separation=p.separation,
                    a_matrix=p.thisCollider.transform.localToWorldMatrix,b_matrix=p.otherCollider.transform.localToWorldMatrix});
            }
        }
    }
    [Serializable] public sealed class CompoundProof
    {
        public int step,target_id,left_member_id,right_member_id;
        public double left_gap,right_gap,left_visible_gap,right_visible_gap;
        public Vector3 left_local_witness,right_local_witness;
        internal Collider leftMember,rightMember;
    }
    [Serializable] public sealed class CompoundRevocation
    {
        public bool revoked,was_kinematic,now_dynamic,pose_unchanged,external_velocity_preserved,inherited_carried_velocity;
        public int pairs_attempted,pairs_restored;
        public string error="";
        public Vector3 position_before,position_after,linear_before,linear_after,angular_before,angular_after;
    }
    // Counts only distinct adjacent native steps with bilateral proof for the
    // frozen body. The providing visible member can legitimately change.
    public sealed class ContactStabilityWindow
    {
        readonly int targetId;int previous=-1;
        public int Count {get;private set;}
        public ContactStabilityWindow(int bodyId){targetId=bodyId;}
        public void Observe(int step,bool bilateral,int bodyId)
        {
            SurfaceRules.Need(step>previous,"DUPLICATE_OR_OLD_DWELL_STEP");
            bool valid=bilateral&&bodyId==targetId;
            Count=valid?(step==previous+1?Count+1:1):0;previous=step;
        }
    }
    public sealed class CompoundContactGate
    {
        public const int RequiredDwell=20;
        public const int FullGeometryInterval=20;
        // Diagnostic only. NOT a minimum negative gap needed for permission.
        public const double ReserveM=.0000002;
        public readonly BoxCollider Left,Right;
        public readonly Collider Palm;
        readonly Collider[] backings,fingers,environment,members;
        readonly FrozenTargetSurfaces surfaces;
        readonly Mesh visiblePad;
        readonly bool collisionAbortEnabled;
        readonly List<Vector3[]> triangles;
        readonly List<SurfaceContact> contacts=new List<SurfaceContact>();
        readonly string physicsBinding;
        readonly string handBinding;
        readonly string handFastBinding;
        readonly ContactStabilityWindow stability;
        readonly Vector3 automaticCentre;
        readonly Matrix4x4 automaticInertia;
        int observedStep=-1,streakLeft,streakRight;
        public int Step {get;private set;}
        public int ReservedStreak {get;private set;}
        public int ContactStreak=>stability.Count;
        public int TargetFullGeometryChecks=>surfaces.FullGeometryChecks;
        public int HandFullGeometryChecks {get;private set;}
        public bool CaptureQueryDiagnostic;
        public string LastQueries="";
        public int NativeLeft {get;private set;}
        public int NativeRight {get;private set;}
        public int CallbackCount=>contacts.Count;
        public bool Held=>active!=null;
        public bool Revoked {get;private set;}
        public bool OrdinaryHeldContactLost {get;private set;}
        public int SuppressedPairs {get;private set;}
        public int RestoredPairs {get;private set;}
        public double CheckMilliseconds {get;private set;}
        public double MaxCheckMilliseconds {get;private set;}
        public double TotalCheckMilliseconds {get;private set;}
        public int Checks {get;private set;}
        AuxiliaryPermit issued,active;
        readonly List<KeyValuePair<Collider,Collider>> ownedPairs=new List<KeyValuePair<Collider,Collider>>();
        CompoundRevocation revokedResult;
        public sealed class AuxiliaryPermit
        {
            internal readonly CompoundContactGate owner;
            internal readonly CompoundProof proof;
            internal readonly Matrix4x4 leftFrame,rightFrame,rootFrame,leftMemberFrame,rightMemberFrame;
            internal bool consumed;
            internal AuxiliaryPermit(CompoundContactGate gate,CompoundProof p)
            {
                owner=gate;proof=p;leftFrame=gate.Left.transform.localToWorldMatrix;rightFrame=gate.Right.transform.localToWorldMatrix;
                rootFrame=gate.surfaces.Body.transform.localToWorldMatrix;leftMemberFrame=p.leftMember.transform.localToWorldMatrix;rightMemberFrame=p.rightMember.transform.localToWorldMatrix;
            }
        }
        public CompoundContactGate(BoxCollider left,BoxCollider right,Collider palm,IEnumerable<Collider> backing,IEnumerable<Collider> env,Mesh visiblePad,FrozenTargetSurfaces target,bool collisionAbortEnabled=true)
        {
            this.collisionAbortEnabled=collisionAbortEnabled;
            Need(left!=null&&right!=null&&left!=right&&palm!=null&&target!=null,"EXPLICIT_GATE_BINDINGS_REQUIRED");
            Left=left;Right=right;Palm=palm;backings=backing.ToArray();environment=env.ToArray();surfaces=target;members=target.MemberColliders;this.visiblePad=visiblePad;
            fingers=new Collider[]{left,right}.Concat(backings).ToArray();
            Need(fingers.Length==10&&backings.Length==8&&fingers.Distinct().Count()==10&&fingers.All(c=>c!=null),"EXACT_TEN_FINGER_SHAPES_REQUIRED");
            Need(!fingers.Contains(palm)&&environment.All(c=>c!=null&&!members.Contains(c)&&!fingers.Contains(c)&&c!=palm),"FOREIGN_ENVIRONMENT_BINDING");
            foreach(var cap in new[]{left,right})Need((double)cap.center.z-(double)cap.size.z*.5==(double)(-.009f),"ACTUAL_CAP_FRONT_CHANGED");
            triangles=new List<Vector3[]>();var v=visiblePad.vertices;var f=visiblePad.triangles;
            for(int i=0;i<f.Length;i+=3)if(v[f[i]].z==-.009f&&v[f[i+1]].z==-.009f&&v[f[i+2]].z==-.009f)triangles.Add(new[]{v[f[i]],v[f[i+1]],v[f[i+2]]});
            Need(triangles.Count==2,"TWO_FROZEN_VISIBLE_PAD_TRIANGLES_REQUIRED");
            foreach(var c in fingers.Concat(new[]{palm}))
            {
                Relay(c.gameObject);var body=c.GetComponentInParent<ArticulationBody>();Need(body!=null,"ACTUAL_ARTICULATION_OWNER_REQUIRED");Relay(body.gameObject);
            }
            physicsBinding=BodyPhysics(surfaces.Body);
            automaticCentre=surfaces.Body.centerOfMass;automaticInertia=PhysicalInertia(surfaces.Body);
            handBinding=HandShape();handFastBinding=HandShape(false);stability=new ContactStabilityWindow(surfaces.targetId);
        }
        static void Need(bool ok,string reason)=>SurfaceRules.Need(ok,reason);
        void Relay(GameObject go)
        {var relay=go.GetComponent<CompoundContactRelay>();if(relay==null)relay=go.AddComponent<CompoundContactRelay>();Need(relay.owner==null||ReferenceEquals(relay.owner,this),"COLLISION_RELAY_ALREADY_OWNED");relay.owner=this;}
        internal void Record(SurfaceContact contact){contacts.Add(contact);}
        public void BeginStep(){Step++;contacts.Clear();issued=null;}
        static bool Same(Matrix4x4 a,Matrix4x4 b){for(int i=0;i<16;i++)if(a[i]!=b[i])return false;return true;}
        static bool Finite(Vector3 v)=>SurfaceRules.Finite(new Point3(v));
        static bool Overlap(Collider a,Collider b)=>a!=null&&b!=null&&Physics.ComputePenetration(a,a.transform.position,a.transform.rotation,b,b.transform.position,b.transform.rotation,out _,out _);
        static string BodyPhysics(Rigidbody body)
        {
            // isKinematic is deliberately separate: only BeginHold owns that
            // transition. All other authored dynamics stay frozen while held.
            return JsonUtility.ToJson(new PhysicsState{mass=body.mass,drag=body.drag,angular_drag=body.angularDrag,use_gravity=body.useGravity,detect_collisions=body.detectCollisions,
                constraints=(int)body.constraints,collision_mode=(int)body.collisionDetectionMode,interpolation=(int)body.interpolation,solver=body.solverIterations,velocity_solver=body.solverVelocityIterations,
                automatic_centre=body.automaticCenterOfMass,automatic_tensor=body.automaticInertiaTensor,
                centre=body.automaticCenterOfMass?Vector3.zero:body.centerOfMass,tensor=body.automaticInertiaTensor?Vector3.zero:body.inertiaTensor,tensor_rotation=body.automaticInertiaTensor?Quaternion.identity:body.inertiaTensorRotation});
        }
        [Serializable] sealed class PhysicsState
        {public float mass,drag,angular_drag;public bool use_gravity,detect_collisions,automatic_centre,automatic_tensor;public int constraints,collision_mode,interpolation,solver,velocity_solver;public Vector3 centre,tensor;public Quaternion tensor_rotation;}
        static Matrix4x4 PhysicalInertia(Rigidbody b)
        {var rotation=Matrix4x4.Rotate(b.inertiaTensorRotation);return rotation*Matrix4x4.Scale(b.inertiaTensor)*rotation.transpose;}
        void CheckAutomaticDynamics()
        {
            var body=surfaces.Body;
            // Frozen geometry/mass/automatic flags remain exact. These are
            // automatic OUTPUT readbacks, not authored shape or contact gaps.
            // An explicit COM/tensor write changes the automatic flag and is
            // rejected by BodyPhysics, even when the number is unchanged.
            if(body.automaticCenterOfMass)Need(Finite(body.centerOfMass)&&(new Point3(body.centerOfMass)-new Point3(automaticCentre)).Length<=SurfaceRules.RegistrationAgreementM,"AUTOMATIC_CENTRE_READBACK_CHANGED");
            if(body.automaticInertiaTensor)
            {
                var now=PhysicalInertia(body);double magnitude=0;
                for(int i=0;i<3;i++)for(int j=0;j<3;j++)magnitude=Math.Max(magnitude,Math.Abs(automaticInertia[i,j]));
                // Physical tensor, not an arbitrary principal-axis quaternion:
                // symmetric bodies can use different equivalent eigenbases.
                double bound=1e-12+16*1.1920928955078125e-7*magnitude;
                for(int i=0;i<3;i++)for(int j=0;j<3;j++)Need(SurfaceRules.Finite(now[i,j])&&Math.Abs((double)now[i,j]-automaticInertia[i,j])<=bound,"AUTOMATIC_INERTIA_READBACK_CHANGED");
            }
        }
        static void MeshShape(System.IO.BinaryWriter w,Mesh mesh,bool content)
        {
            Need(mesh!=null&&mesh.isReadable,"HAND_MESH_CHANGED");w.Write(mesh.GetInstanceID());w.Write(mesh.vertexCount);w.Write(mesh.subMeshCount);
            var b=mesh.bounds;foreach(float v in new[]{b.center.x,b.center.y,b.center.z,b.size.x,b.size.y,b.size.z})w.Write(v);
            for(int i=0;i<mesh.subMeshCount;i++)w.Write(mesh.GetIndexCount(i));
            if(content){foreach(var v in mesh.vertices){w.Write(v.x);w.Write(v.y);w.Write(v.z);}foreach(int i in mesh.triangles)w.Write(i);}
        }
        string HandShape(bool content=true)
        {
            using(var stream=new System.IO.MemoryStream())using(var w=new System.IO.BinaryWriter(stream))
            {
                var expected=fingers.Concat(new[]{Palm}).ToArray();
                Need(expected.All(c=>c!=null),"HAND_MEMBER_DESTROYED");
                foreach(var owner in expected.Select(c=>c.GetComponentInParent<ArticulationBody>()).Distinct())
                {
                    Need(owner!=null,"HAND_ARTICULATION_OWNER_CHANGED");
                    var actual=owner.GetComponentsInChildren<Collider>(true).Where(c=>c.GetComponentInParent<ArticulationBody>()==owner&&!c.isTrigger).ToArray();
                    var bound=expected.Where(c=>c.GetComponentInParent<ArticulationBody>()==owner).ToArray();
                    Need(actual.Length==bound.Length&&actual.All(bound.Contains),"HAND_PHYSICAL_MEMBERSHIP_CHANGED");
                }
                Need(visiblePad!=null&&visiblePad.isReadable,"VISIBLE_PAD_MESH_CHANGED");MeshShape(w,visiblePad,content);
                foreach(var cap in new[]{Left,Right})
                {
                    var filter=cap.GetComponent<MeshFilter>();var renderer=cap.GetComponent<Renderer>();
                    Need(filter!=null&&filter.sharedMesh==visiblePad&&renderer!=null&&renderer.enabled&&renderer.gameObject.activeInHierarchy,"VISIBLE_PAD_BINDING_CHANGED");
                    w.Write(filter.GetInstanceID());w.Write(renderer.GetInstanceID());
                }
                foreach(var c in expected)
                {
                    Need(c!=null,"HAND_MEMBER_DESTROYED");w.Write(c.GetInstanceID());w.Write(c.enabled);w.Write(c.isTrigger);w.Write(c.gameObject.activeInHierarchy);w.Write(c.contactOffset);
                    var owner=c.GetComponentInParent<ArticulationBody>();Need(owner!=null,"HAND_ARTICULATION_OWNER_CHANGED");w.Write(owner.GetInstanceID());
                    for(var p=c.transform;p!=owner.transform;p=p.parent){Need(p!=null&&p.localScale==Vector3.one,"HAND_SHAPE_HIERARCHY_CHANGED");w.Write(p.GetInstanceID());foreach(float v in new[]{p.localPosition.x,p.localPosition.y,p.localPosition.z,p.localRotation.x,p.localRotation.y,p.localRotation.z,p.localRotation.w})w.Write(v);}
                    new Frame(c.transform); // rejects scaling of any pad ancestor
                    if(c is BoxCollider b){w.Write(1);foreach(float v in new[]{b.center.x,b.center.y,b.center.z,b.size.x,b.size.y,b.size.z})w.Write(v);}
                    else if(c is MeshCollider m)
                    {Need(m.convex&&m.sharedMesh!=null&&m.sharedMesh.isReadable,"HAND_MESH_CHANGED");w.Write(2);w.Write((int)m.cookingOptions);MeshShape(w,m.sharedMesh,content);}
                    else Need(false,"UNSUPPORTED_HAND_MEMBER");
                    var mat=c.sharedMaterial;w.Write(mat==null?0:mat.GetInstanceID());if(mat!=null){w.Write(mat.staticFriction);w.Write(mat.dynamicFriction);w.Write(mat.bounciness);w.Write((int)mat.frictionCombine);w.Write((int)mat.bounceCombine);}
                }
                w.Flush();using(var sha=System.Security.Cryptography.SHA256.Create())return BitConverter.ToString(sha.ComputeHash(stream.ToArray())).Replace("-","");
            }
        }
        int lastFullGeometryStep=-1;
        void GeometryAndPhysics(bool held,bool full=false)
        {
            bool content=full||(Step%FullGeometryInterval==0&&lastFullGeometryStep!=Step);
            surfaces.ValidateForStep(Step,held,content);
            Need(surfaces.Body.isKinematic==held,"TARGET_DYNAMIC_STATE_CHANGED");Need(BodyPhysics(surfaces.Body)==physicsBinding,"TARGET_PHYSICS_CHANGED: expected="+physicsBinding+" actual="+BodyPhysics(surfaces.Body));CheckAutomaticDynamics();
            Need(HandShape(false)==handFastBinding,"HAND_SHAPE_BINDING_CHANGED");
            if(content){HandFullGeometryChecks++;Need(HandShape()==handBinding,"HAND_SHAPE_BINDING_CHANGED");lastFullGeometryStep=Step;}
            Need(fingers.All(c=>c!=null&&c.enabled&&!c.isTrigger&&c.gameObject.activeInHierarchy)&&Palm!=null&&Palm.enabled&&!Palm.isTrigger,"FINGER_OR_PALM_DISABLED");
            Need(environment.All(c=>c!=null&&c.enabled&&!c.isTrigger&&c.gameObject.activeInHierarchy),"ENVIRONMENT_MEMBER_CHANGED");
            if(collisionAbortEnabled)
            {
                foreach(var e in environment)Need(!fingers.Any(c=>Overlap(c,e))&&!Overlap(Palm,e),"FINGER_OR_PALM_ENVIRONMENT_CONTACT");
                foreach(var m in members)Need(!Overlap(Palm,m),"PALM_TARGET_CONTACT");
            }
            Need(Vector3.Angle(Left.transform.forward,-Right.transform.forward)<=.05f,"NONPARALLEL_FINGERS");
        }
        bool OnInnerPlane(Collider collider,SurfaceContact contact)
        {
            var local=new Frame(collider.transform).Local(new D3(contact.point));
            return Math.Abs(local.z+(double).009f)<=SurfaceRules.MaximumPenetrationM+.000002&&Math.Abs(Vector3.Dot(contact.normal,collider.transform.forward))>=.95f;
        }
        bool OnFootprint(Collider collider,SurfaceContact contact)=>G.OnPad(new Frame(collider.transform).Local(new D3(contact.point)).Float,triangles);
        SurfaceQuery Query(Collider pad,Collider member,bool held)
        {
            // Unit plane normal from the actual affine pad frame, not
            // an accumulated quaternion forward readback. No gap
            // or penetration tolerance is changed.
            var normal=new Frame(pad.transform).InwardNormal.Float;SurfaceQuery rejected=null,proved=null;
            double physical=double.MaxValue,visible=double.MaxValue;
            foreach(var triangle in triangles)
            {
                var patch=triangle.Select(p=>pad.transform.TransformPoint(p)).ToArray();
                var q=surfaces.QueryForGate(member,normal,patch,held,Step);
                // Every part of the finite cap is checked, not just the first
                // triangle which happened to supply a witness.
                if(q.physical_gap_m < -SurfaceRules.MaximumPenetrationM||q.visible_gap_m < -SurfaceRules.MaximumPenetrationM)return q;
                physical=Math.Min(physical,q.physical_gap_m);visible=Math.Min(visible,q.visible_gap_m);
                if(q.proved&&proved==null)proved=q;rejected=q;
            }
            if(proved!=null){proved.physical_gap_m=physical;proved.visible_gap_m=visible;}return proved??rejected;
        }
        public bool Check(out string reason,out CompoundProof proof)
        {
            var clock=CaptureQueryDiagnostic?Stopwatch.StartNew():null;proof=null;reason="";NativeLeft=NativeRight=0;LastQueries="";
            try
            {
                Need(!Revoked&&!Held,"GATE_REVOKED_OR_HELD");GeometryAndPhysics(false);
                var candidate=new CompoundProof{step=Step,target_id=surfaces.targetId};
                var queries=new Dictionary<KeyValuePair<Collider,Collider>,SurfaceQuery>();
                var diagnosedPositiveSides=new HashSet<Collider>();
                var diagnosedOutside=CaptureQueryDiagnostic?new HashSet<Collider>():null;
                // Stable preference while still valid; otherwise deterministic
                // current member order, never native callback arrival order.
                foreach(var c in contacts.OrderBy(c=>members.Contains(c.a)?c.a.GetInstanceID():c.b==null?0:c.b.GetInstanceID()))
                {
                    if(c.step!=Step)continue;
                    Need(SurfaceRules.Finite(c.separation)&&Finite(c.point)&&Finite(c.normal),"NONFINITE_CONTACT");
                    if(c.separation>0)
                    {
                        // Observe the current finite-pad query alongside the
                        // native separation. This diagnostic NEVER creates a
                        // native proof, side support, dwell or permission.
                        var diagnosticPad=c.a==Left||c.a==Right?c.a:c.b==Left||c.b==Right?c.b:null;
                        var diagnosticMember=c.a==diagnosticPad?c.b:c.a;
                        if(CaptureQueryDiagnostic&&diagnosticPad!=null&&members.Contains(diagnosticMember)&&
                           surfaces.CanProve(diagnosticMember)&&diagnosedPositiveSides.Add(diagnosticPad))
                        {
                            string side=diagnosticPad==Left?"left":"right";
                            try
                            {
                                var diagnosticQuery=Query(diagnosticPad,diagnosticMember,false);
                                LastQueries+=side+"_native_positive separation="+c.separation.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+
                                    " current="+diagnosticQuery.reason+" physical="+diagnosticQuery.physical_gap_m.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+
                                    " visible="+diagnosticQuery.visible_gap_m.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+";";
                            }
                            catch(Exception diagnosticError){LastQueries+=side+"_native_positive diagnostic_error="+diagnosticError.Message+";";}
                        }
                        continue;
                    }
                    Need(c.a!=null&&c.b!=null&&Same(c.a_matrix,c.a.transform.localToWorldMatrix)&&Same(c.b_matrix,c.b.transform.localToWorldMatrix),"CALLBACK_FRAME_CHANGED");
                    var finger=fingers.FirstOrDefault(x=>x==c.a||x==c.b);
                    if(c.a==Palm||c.b==Palm){if(collisionAbortEnabled)Need(false,"PALM_CONTACT");continue;}
                    if(finger==null)continue;
                    var other=c.a==finger?c.b:c.a;
                    if(!members.Contains(other)||other.attachedRigidbody!=surfaces.Body)
                    {if(collisionAbortEnabled)Need(false,"FOREIGN_CONTACT");continue;}
                    if(!collisionAbortEnabled&&finger!=Left&&finger!=Right)continue;
                    if(!collisionAbortEnabled&&!OnInnerPlane(finger,c))continue;
                    Need(c.separation>=-SurfaceRules.MaximumPenetrationM,"CALLBACK_OVERPENETRATION");
                    // A same-finger front backing member may overlap within the
                    // existing limit, but it can never prove a side or count
                    // toward dwell. Palm, foreign, rear and side contacts still
                    // fail closed.
                    if(finger!=Left&&finger!=Right)
                    {
                        BoxCollider pad=WsgContactRolePolicy.PadForMember(finger,Left,Right);
                        Need(pad!=null&&WsgContactRolePolicy.IsAdjacentBacking(
                            finger,Left,Right,c.a==finger?c.normal:-c.normal,Mathf.Max(0f,-c.separation),c.point),"NON_INNER_PAD_FACE");
                        continue;
                    }
                    if(!OnInnerPlane(finger,c))
                    {if(collisionAbortEnabled)Need(false,"NON_INNER_PAD_FACE");continue;}
                    Need(surfaces.CanProve(other),"HIDDEN_SUPPORT_CANNOT_PROVE");
                    var key=new KeyValuePair<Collider,Collider>(finger,other);
                    if(!queries.TryGetValue(key,out var q)){q=Query(finger,other,false);queries.Add(key,q);if(CaptureQueryDiagnostic)LastQueries+=(finger==Left?"left:":"right:")+q.reason+" physical="+q.physical_gap_m.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+" visible="+q.visible_gap_m.ToString("R",System.Globalization.CultureInfo.InvariantCulture)+";";}
                    // Another visible member providing a valid witness must
                    // not hide this member's excessive local penetration.
                    Need(q.physical_gap_m>=-SurfaceRules.MaximumPenetrationM&&q.visible_gap_m>=-SurfaceRules.MaximumPenetrationM,"FINITE_PAD_OVERPENETRATION");
                    // A coplanar peripheral callback is non-proving, not
                    // a whole-manifold veto. No footprint epsilon: the
                    // original point must actually lie on the pad to
                    // prove contact. All plane/normal, hidden-member,
                    // foreign and penetration vetoes already ran.
                    if(!OnFootprint(finger,c))
                    {
                        if(CaptureQueryDiagnostic&&diagnosedOutside.Add(finger))
                        {
                            var local=new Frame(finger.transform).Local(new D3(c.point));
                            double minX=triangles.Min(t=>t.Min(p=>p.x)),maxX=triangles.Max(t=>t.Max(p=>p.x));
                            double minY=triangles.Min(t=>t.Min(p=>p.y)),maxY=triangles.Max(t=>t.Max(p=>p.y));
                            double outside=Math.Max(Math.Max(minX-local.x,local.x-maxX),Math.Max(minY-local.y,local.y-maxY));
                            var format=System.Globalization.CultureInfo.InvariantCulture;
                            LastQueries+=(finger==Left?"left":"right")+"_native_outside_footprint local_x="+local.x.ToString("R",format)+
                                " local_y="+local.y.ToString("R",format)+" local_z="+local.z.ToString("R",format)+
                                " outside_rect_m="+outside.ToString("R",format)+";";
                        }
                        continue;
                    }
                    if(finger==Left)NativeLeft++;else NativeRight++;
                    if(!q.proved)continue;
                    if(finger==Left&&(candidate.leftMember==null||other.GetInstanceID()==streakLeft)){candidate.leftMember=other;candidate.left_member_id=other.GetInstanceID();candidate.left_gap=q.physical_gap_m;candidate.left_visible_gap=q.visible_gap_m;candidate.left_local_witness=finger.transform.InverseTransformPoint(q.world_witness);}
                    if(finger==Right&&(candidate.rightMember==null||other.GetInstanceID()==streakRight)){candidate.rightMember=other;candidate.right_member_id=other.GetInstanceID();candidate.right_gap=q.physical_gap_m;candidate.right_visible_gap=q.visible_gap_m;candidate.right_local_witness=finger.transform.InverseTransformPoint(q.world_witness);}
                }
                Need(Step>=2&&candidate.leftMember!=null&&candidate.rightMember!=null,"MISSING_SAME_STEP_BILATERAL_CONTACT");
                proof=candidate;reason="native_same_body_visible_bilateral";return true;
            }
            catch(InvalidOperationException e){reason=e.Message;return false;}
            finally{if(clock!=null){clock.Stop();CheckMilliseconds=clock.Elapsed.TotalMilliseconds;MaxCheckMilliseconds=Math.Max(MaxCheckMilliseconds,CheckMilliseconds);TotalCheckMilliseconds+=CheckMilliseconds;}Checks++;}
        }
        static bool Reserved(CompoundProof p)=>p.left_gap<=-ReserveM&&p.right_gap<=-ReserveM&&p.left_visible_gap<=-ReserveM&&p.right_visible_gap<=-ReserveM;
        public bool Observe(out string reason,out CompoundProof proof)
        {
            Need(observedStep!=Step,"DUPLICATE_DWELL_STEP");bool valid=Check(out reason,out proof);
            bool reserved=valid&&Reserved(proof);
            stability.Observe(Step,valid,proof?.target_id??0);
            ReservedStreak=reserved?(observedStep==Step-1?ReservedStreak+1:1):0;observedStep=Step;
            streakLeft=valid?proof.left_member_id:0;streakRight=valid?proof.right_member_id:0;return valid;
        }
        public AuxiliaryPermit Issue()
        {
            Need(issued==null&&!Held&&!Revoked&&observedStep==Step&&ContactStreak>=RequiredDwell,"FRESH_CONSECUTIVE_DWELL_REQUIRED");
            GeometryAndPhysics(false,true);Need(Check(out var why,out var proof),"CURRENT_NATIVE_PROOF_REJECTED: "+why);
            issued=new AuxiliaryPermit(this,proof);return issued;
        }
        void ValidatePermit(AuxiliaryPermit permit)
        {
            Need(!Held&&!Revoked&&permit!=null&&ReferenceEquals(permit,issued)&&ReferenceEquals(permit.owner,this)&&!permit.consumed,"UNISSUED_FOREIGN_OR_CONSUMED_PERMIT");
            Need(permit.proof.step==Step&&observedStep==Step&&ContactStreak>=RequiredDwell,"STALE_PERMIT_OR_DWELL");
            Need(Same(permit.leftFrame,Left.transform.localToWorldMatrix)&&Same(permit.rightFrame,Right.transform.localToWorldMatrix)&&Same(permit.rootFrame,surfaces.Body.transform.localToWorldMatrix)&&
                Same(permit.leftMemberFrame,permit.proof.leftMember.transform.localToWorldMatrix)&&Same(permit.rightMemberFrame,permit.proof.rightMember.transform.localToWorldMatrix),"PERMIT_FRAME_CHANGED");
            GeometryAndPhysics(false,true);
            Need(Check(out var why,out var proof)&&proof.leftMember==permit.proof.leftMember&&proof.rightMember==permit.proof.rightMember,"PERMIT_NATIVE_PROOF_CHANGED: "+why);
            Need(fingers.All(f=>members.All(m=>!Physics.GetIgnoreCollision(f,m))),"PREEXISTING_IGNORED_PAIR_NOT_OWNED");
        }
        public int BeginAuxiliaryHold(AuxiliaryPermit permit)
        {
            ValidatePermit(permit);permit.consumed=true;
            try
            {
                foreach(var f in fingers)foreach(var m in members){Physics.IgnoreCollision(f,m,true);ownedPairs.Add(new KeyValuePair<Collider,Collider>(f,m));}
                surfaces.Body.isKinematic=true;active=permit;SuppressedPairs=ownedPairs.Count;
                Need(SuppressedPairs==10*members.Length&&ownedPairs.All(p=>Physics.GetIgnoreCollision(p.Key,p.Value)),"INCOMPLETE_COMPOUND_PAIR_ACQUISITION");return SuppressedPairs;
            }
            catch
            {
                // Partial acquisition is terminal; never offer the same token.
                active=permit;RevokeAuxiliaryHold(Vector3.zero,Vector3.zero);throw;
            }
        }
        public void ValidateHeld(out double leftGap,out double rightGap)
        {
            OrdinaryHeldContactLost=false;
            Need(Held&&active.consumed&&ReferenceEquals(active.owner,this),"NO_GATE_OWNED_ACTIVE_HOLD");GeometryAndPhysics(true);
            Need(ownedPairs.Count==10*members.Length&&ownedPairs.All(p=>p.Key!=null&&p.Value!=null&&Physics.GetIgnoreCollision(p.Key,p.Value)),"AUXILIARY_PAIR_SET_CHANGED");
            var l=Query(Left,active.proof.leftMember,true);var r=Query(Right,active.proof.rightMember,true);
            leftGap=l.physical_gap_m;rightGap=r.physical_gap_m;
            // Finite separation is a quality loss, not an arm safety fault.
            // Overpenetration, missing geometry and invalid bindings are not.
            var queries=new[]{l,r};
            OrdinaryHeldContactLost=queries.All(q=>SurfaceRules.Finite(q.physical_gap_m)&&
                SurfaceRules.Finite(q.visible_gap_m)&&q.physical_gap_m>=-SurfaceRules.MaximumPenetrationM&&
                q.visible_gap_m>=-SurfaceRules.MaximumPenetrationM&&
                (q.proved||q.reason=="STRICT_GAP_OR_PENETRATION_REJECTED"))&&
                queries.Any(q=>q.physical_gap_m>0||q.visible_gap_m>0);
            Need(l.proved&&r.proved,"HELD_VISIBLE_OR_STRICT_GAP_LOST: "+l.reason+" / "+r.reason);
            // The current strict finite-pad queries, not one permanent initial point,
            // prove continued contact on the same frozen visible members.
            Need(surfaces.ContainsOriginalWitness(active.proof.leftMember,l.world_witness)&&surfaces.ContainsOriginalWitness(active.proof.rightMember,r.world_witness),"HELD_CURRENT_WITNESS_LOST");
            if(collisionAbortEnabled)foreach(var backing in backings)foreach(var member in members)
            {
                if(!Physics.ComputePenetration(backing,backing.transform.position,backing.transform.rotation,
                    member,member.transform.position,member.transform.rotation,out var direction,out var depth))continue;
                // Both current pad queries already proved real contact above.
                // The same bounded front-rim role used during closure remains
                // non-proving during hold; palm, side, rear and overdepth reject.
                Need(WsgContactRolePolicy.IsAdjacentBacking(backing,Left,Right,direction,depth),
                    "HELD_BACKING_TARGET_OVERLAP");
            }
        }
        public int EndAuxiliaryHold()
        {
            GeometryAndPhysics(true,true);ValidateHeld(out _,out _);var body=surfaces.Body;
            var result=RevokeAuxiliaryHold(Vector3.zero,Vector3.zero);
            Need(result.error==""&&result.pairs_restored==10*members.Length&&result.now_dynamic,"RELEASE_CLEANUP_FAILED");
            // A successfully released gate is also terminal. A new logical
            // plan must create a new gate rather than revive old evidence.
            Need(body.velocity==Vector3.zero&&body.angularVelocity==Vector3.zero,"RELEASE_VELOCITY_NOT_ZERO");return result.pairs_restored;
        }
        public CompoundRevocation RevokeAuxiliaryHold(Vector3 carriedVelocity,Vector3 carriedAngularVelocity)
        {
            if(Revoked)return revokedResult;Need(Held,"NO_OWNED_HOLD_TO_REVOKE");var body=surfaces.Body;
            var r=new CompoundRevocation{revoked=true,was_kinematic=body!=null&&body.isKinematic};revokedResult=r;Revoked=true;active=null;issued=null;ReservedStreak=0;
            if(body!=null){r.position_before=body.position;r.linear_before=body.velocity;r.angular_before=body.angularVelocity;}
            foreach(var p in ownedPairs)
            {
                r.pairs_attempted++;
                try{Need(p.Key!=null&&p.Value!=null,"OWNED_COLLISION_MEMBER_DESTROYED");Physics.IgnoreCollision(p.Key,p.Value,false);if(!Physics.GetIgnoreCollision(p.Key,p.Value))r.pairs_restored++;}
                catch(Exception e){r.error+=e.GetType().Name+":"+e.Message+";";}
            }
            try
            {
                Need(body!=null,"TARGET_DESTROYED_DURING_REVOKE");
                if(r.was_kinematic)
                {
                    // Even invalid carried velocity must not prevent release.
                    bool finite=Finite(carriedVelocity)&&Finite(carriedAngularVelocity);body.isKinematic=false;
                    body.velocity=finite?carriedVelocity:Vector3.zero;body.angularVelocity=finite?carriedAngularVelocity:Vector3.zero;
                    if(!finite)r.error+="NONFINITE_CARRIED_VELOCITY;";
                    r.inherited_carried_velocity=finite&&body.velocity.Equals(carriedVelocity)&&body.angularVelocity.Equals(carriedAngularVelocity);
                }
                r.now_dynamic=!body.isKinematic;r.position_after=body.position;r.pose_unchanged=r.position_before.Equals(r.position_after);r.linear_after=body.velocity;r.angular_after=body.angularVelocity;
                r.external_velocity_preserved=!r.was_kinematic&&r.linear_before.Equals(r.linear_after)&&r.angular_before.Equals(r.angular_after);if(!body.isKinematic)body.WakeUp();
            }
            catch(Exception e){r.error+=e.GetType().Name+":"+e.Message+";";}
            RestoredPairs=r.pairs_restored;return r;
        }
        internal SurfaceContact[] SnapshotContacts()=>contacts.Select(Clone).ToArray();
        internal void ReplaceContactsForNegativeTest(IEnumerable<SurfaceContact> values){contacts.Clear();contacts.AddRange(values.Select(Clone));}
        internal void AssertPermitForNegativeTest(AuxiliaryPermit permit){ValidatePermit(permit);}
        internal void AssertFullGeometryForNegativeTest(){GeometryAndPhysics(Held,true);}
        static SurfaceContact Clone(SurfaceContact c)=>new SurfaceContact{step=c.step,a=c.a,b=c.b,point=c.point,normal=c.normal,separation=c.separation,a_matrix=c.a_matrix,b_matrix=c.b_matrix};
    }
}
