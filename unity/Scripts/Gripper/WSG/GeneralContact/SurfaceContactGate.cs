using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using G=WsgInstalledGrip.InstalledGripGeometry;

namespace WsgGeneralContact
{
    public sealed class SurfaceContact
    {public int step;public Collider a,b;public Vector3 point,normal;public float separation;public Matrix4x4 a_matrix,b_matrix;}
    public sealed class SurfaceRelay:MonoBehaviour
    {
        public SurfaceContactGate owner;
        void OnCollisionEnter(Collision c){Record(c);}void OnCollisionStay(Collision c){Record(c);}
        void Record(Collision c){if(owner==null)return;foreach(var p in c.contacts)owner.contacts.Add(new SurfaceContact{step=owner.step,a=p.thisCollider,b=p.otherCollider,point=p.point,normal=p.normal,separation=p.separation,a_matrix=p.thisCollider.transform.localToWorldMatrix,b_matrix=p.otherCollider.transform.localToWorldMatrix});}
    }
    public sealed class SurfaceProof
    {
        public int step,target_id;public Rigidbody target;public Collider left_member,right_member;
        public Vector3 left_witness,right_witness;public double left_gap,right_gap;public float callback_penetration;
    }
    public sealed class SurfaceContactGate
    {
        public int step;public readonly List<SurfaceContact> contacts=new List<SurfaceContact>();
        public readonly Collider left,right,palm;readonly Collider[] environment,backing;readonly List<Vector3[]> triangles;
        public double last_left_gap,last_right_gap;public int current_left_native,current_right_native,visible_rejections;
        public SurfaceContactGate(Collider l,Collider r,Collider p,Collider[] env,Mesh original,List<Vector3[]> explicitPhysicalFace=null,Collider[] nonProofBacking=null)
        {
            left=l;right=r;palm=p;environment=env;triangles=explicitPhysicalFace??G.PadTriangles(original);backing=nonProofBacking??new Collider[0];
            G.Check(triangles.Count>0,"Physical face triangles required");
            foreach(var pad in new[]{left,right})pad.gameObject.AddComponent<SurfaceRelay>().owner=this;
        }
        public void BeginStep()
        {step++;contacts.Clear();}
        static bool Overlap(Collider a,Collider b){return Physics.ComputePenetration(a,a.transform.position,a.transform.rotation,b,b.transform.position,b.transform.rotation,out _,out _);}
        public static bool Unsafe(string r){return r=="finger_environment_contact"||r=="palm_contact"||r=="overpenetration"||r=="non_pad_face"||r=="nonfinite_contact"||r=="foreign_contact"||r=="contact_frame_changed";}
        static bool ExactMatrix(Matrix4x4 a,Matrix4x4 b)
        {for(int i=0;i<16;i++)if(a[i]!=b[i])return false;return true;}
        static bool CurrentFrame(SurfaceContact c)
        {return c.a!=null&&c.b!=null&&ExactMatrix(c.a_matrix,c.a.transform.localToWorldMatrix)&&ExactMatrix(c.b_matrix,c.b.transform.localToWorldMatrix);}
        public bool Check(Rigidbody target,out string reason,out SurfaceProof proof)
        {
            proof=null;reason="";current_left_native=current_right_native=visible_rejections=0;
            List<Collider> members;try{members=SurfaceGeometry.Members(target);}catch(InvalidOperationException e){reason="unsupported_target: "+e.Message;return false;}
            foreach(var obstacle in environment)if(Overlap(left,obstacle)||Overlap(right,obstacle)||backing.Any(c=>Overlap(c,obstacle))){reason="finger_environment_contact";return false;}
            foreach(var member in members)if(Overlap(palm,member)){reason="palm_contact";return false;}
            if(Vector3.Angle(left.transform.forward,-right.transform.forward)>.05f){reason="nonparallel_fingers";return false;}
            SurfaceProof candidate=new SurfaceProof{step=step,target_id=target.GetInstanceID(),target=target};bool l=false,r=false;
            foreach(var contact in contacts)
            {
                if(contact.step!=step||contact.separation>0)continue;
                Collider pad=contact.a==left||contact.b==left?left:contact.a==right||contact.b==right?right:null;
                // Backing may veto unsafe contact, but cannot supply a cap proof.
                if(pad==null)
                {
                    var support=backing.FirstOrDefault(c=>contact.a==c||contact.b==c);if(support==null)continue;
                    var touched=contact.a==support?contact.b:contact.a;
                    if(!members.Contains(touched)){reason="foreign_contact";return false;}
                    if(!SurfaceGeometry.Finite(contact.separation)||!Finite(contact.point)||!Finite(contact.normal)){reason="nonfinite_contact";return false;}
                    if(contact.separation < -SurfaceGeometry.Cap){reason="overpenetration";return false;}
                    // A world-space native point must be compared with its
                    // callback-time collider frame, not a frame cached before
                    // Physics.Simulate. Any intervening shape motion rejects.
                    if(!CurrentFrame(contact)){reason="contact_frame_changed";return false;}
                    var localSupport=new Frame(support.transform).Local(new D3(contact.point));
                    if(Math.Abs(localSupport.z+(double).009f)>SurfaceGeometry.Cap+.000002||Math.Abs(Vector3.Dot(contact.normal,support.transform.forward))<.95f||!G.OnPad(localSupport.Float,triangles))
                    {reason="non_pad_face";return false;}
                    continue;
                }
                var other=contact.a==pad?contact.b:contact.a;
                if(!SurfaceGeometry.Finite(contact.separation)||!Finite(contact.point)||!Finite(contact.normal)){reason="nonfinite_contact";return false;}
                if(contact.separation < -SurfaceGeometry.Cap){reason="overpenetration";return false;}
                if(!members.Contains(other)){reason="foreign_contact";return false;}
                if(!CurrentFrame(contact)){reason="contact_frame_changed";return false;}
                var local=new Frame(pad.transform).Local(new D3(contact.point));
                if(Math.Abs(local.z+(double).009f)>SurfaceGeometry.Cap+.000002||Math.Abs(Vector3.Dot(contact.normal,pad.transform.forward))<.95f)
                {reason="non_pad_face";return false;}
                if(pad==left)current_left_native++;else current_right_native++;
                double gap=SurfaceGeometry.Gap(pad,other);if(pad==left)last_left_gap=gap;else last_right_gap=gap;
                if(!SurfaceGeometry.Finite(gap)){reason="nonfinite_gap";return false;}
                if(gap < -SurfaceGeometry.Cap){reason="overpenetration";return false;}
                if(gap>0)continue;
                if(!SurfaceGeometry.Witness(pad,other,triangles,out var witness)){visible_rejections++;continue;}
                candidate.callback_penetration=Mathf.Max(candidate.callback_penetration,-contact.separation);
                if(pad==left){l=true;candidate.left_member=other;candidate.left_witness=witness;candidate.left_gap=gap;}
                else{r=true;candidate.right_member=other;candidate.right_witness=witness;candidate.right_gap=gap;}
            }
            if(step<2||!l||!r){reason=visible_rejections>0?"no_original_visible_patch":"missing_same_step_bilateral_contact";return false;}
            G.Check(candidate.left_member.attachedRigidbody==target&&candidate.right_member.attachedRigidbody==target,"Compound root binding changed");
            proof=candidate;reason="accepted";return true;
        }
        static bool Finite(Vector3 p){return SurfaceGeometry.Finite(p.x)&&SurfaceGeometry.Finite(p.y)&&SurfaceGeometry.Finite(p.z);}
    }
}
