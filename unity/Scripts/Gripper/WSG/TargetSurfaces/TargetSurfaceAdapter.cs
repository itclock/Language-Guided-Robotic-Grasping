using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using UnityEngine;

namespace WsgTargetSurfaces
{
    // Query-only migration component. It has no drive, attachment, permit,
    // candidate-selection or network API. A positive query is NOT authority
    // to hold a target: the native callback/dwell/one-use gate remains required.
    public enum MemberRole { VisibleGripSurface, SupportOnly }
    public sealed class MemberBinding
    {
        public readonly Collider collider;
        public readonly MeshFilter visible;
        public readonly MemberRole role;
        public MemberBinding(Collider c, MeshFilter v, MemberRole r)
        { collider=c; visible=v; role=r; }
    }
    public struct Point3
    {
        public double x,y,z;
        public Point3(double a,double b,double c){x=a;y=b;z=c;}
        public Point3(Vector3 v){x=v.x;y=v.y;z=v.z;}
        public static Point3 operator +(Point3 a,Point3 b)=>new Point3(a.x+b.x,a.y+b.y,a.z+b.z);
        public static Point3 operator -(Point3 a,Point3 b)=>new Point3(a.x-b.x,a.y-b.y,a.z-b.z);
        public static Point3 operator *(Point3 a,double b)=>new Point3(a.x*b,a.y*b,a.z*b);
        public static double Dot(Point3 a,Point3 b)=>a.x*b.x+a.y*b.y+a.z*b.z;
        public static Point3 Cross(Point3 a,Point3 b)=>new Point3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
        public double Length=>Math.Sqrt(Dot(this,this));
        public Vector3 Float=>new Vector3((float)x,(float)y,(float)z);
    }
    public sealed class SurfaceQuery
    {
        public bool proved;
        public string reason;
        public double physical_gap_m,visible_gap_m;
        public Vector3 world_witness;
        public int target_instance,member_instance;
        public bool contact_authorization=false;
    }
    public static class SurfaceRules
    {
        public const double MaximumPenetrationM=.0008;
        // Shape registration/topology roundoff only. Never added to a plane,
        // signed gap, Contains predicate or native ClosestPoint comparison.
        public const double RegistrationAgreementM=.0000001;
        public static bool Finite(double x)=>!double.IsNaN(x)&&!double.IsInfinity(x);
        public static bool Allowed(double gap)=>Finite(gap)&&gap<=0&&gap>=-MaximumPenetrationM;
        public static void Need(bool x,string why){if(!x)throw new InvalidOperationException(why);}
        public static bool Finite(Point3 p)=>Finite(p.x)&&Finite(p.y)&&Finite(p.z);
    }
    internal struct Plane3
    {
        public Point3 normal,point;
        public double Distance(Point3 p)=>Point3.Dot(normal,p-point);
    }
    internal sealed class WorldSolid
    {
        public Point3[] vertices;
        public Plane3[] planes;
        Point3[][] surfaceTriangles;
        Vector3[] frozenLocal;
        int[][] frozenFaces;
        bool windingContains,nativeConvex;
        static Point3 World(Transform t,Vector3 p)
        {
            var m=t.localToWorldMatrix;
            return new Point3((double)m.m00*p.x+(double)m.m01*p.y+(double)m.m02*p.z+m.m03,
                (double)m.m10*p.x+(double)m.m11*p.y+(double)m.m12*p.z+m.m13,
                (double)m.m20*p.x+(double)m.m21*p.y+(double)m.m22*p.z+m.m23);
        }
        static void Frame(Transform t)
        {
            var m=t.localToWorldMatrix;
            for(int k=0;k<16;k++)SurfaceRules.Need(SurfaceRules.Finite(m[k]),"NONFINITE_FRAME");
            var a=new Point3(m.m00,m.m10,m.m20);var b=new Point3(m.m01,m.m11,m.m21);var c=new Point3(m.m02,m.m12,m.m22);
            SurfaceRules.Need(a.Length>1e-8&&b.Length>1e-8&&c.Length>1e-8&&a.Length<1000&&b.Length<1000&&c.Length<1000,"SINGULAR_OR_EXTREME_SCALE");
            SurfaceRules.Need(Point3.Dot(a,Point3.Cross(b,c))>0,"REFLECTION_UNSUPPORTED");
            SurfaceRules.Need(Math.Abs(Point3.Dot(a,b))/(a.Length*b.Length)<4e-6&&Math.Abs(Point3.Dot(a,c))/(a.Length*c.Length)<4e-6&&Math.Abs(Point3.Dot(b,c))/(b.Length*c.Length)<4e-6,"SHEARED_COLLIDER_UNSUPPORTED");
        }
        public static WorldSolid Box(BoxCollider box)
        {
            Frame(box.transform);var s=box.size;
            SurfaceRules.Need(s.x>0&&s.y>0&&s.z>0,"INVALID_BOX");
            var v=new Vector3[8];int k=0;
            for(int x=-1;x<=1;x+=2)for(int y=-1;y<=1;y+=2)for(int z=-1;z<=1;z+=2)v[k++]=box.center+Vector3.Scale(s,new Vector3(x,y,z))*.5f;
            int[] indices={0,1,3,0,3,2,4,6,7,4,7,5,0,4,5,0,5,1,2,3,7,2,7,6,0,2,6,0,6,4,1,5,7,1,7,3};
            return Build(box.transform,v,indices);
        }
        public static WorldSolid Mesh(Transform t,Mesh mesh)
        {
            Frame(t);SurfaceRules.Need(mesh!=null&&mesh.isReadable,"READABLE_CONVEX_MESH_REQUIRED");
            return Build(t,mesh.vertices,mesh.triangles);
        }
        public static WorldSolid VisibleMesh(Transform t,Mesh mesh)
        {
            Frame(t);SurfaceRules.Need(mesh!=null&&mesh.isReadable,"READABLE_VISIBLE_MESH_REQUIRED");
            return Build(t,mesh.vertices,mesh.triangles,false);
        }
        public static WorldSolid CookedConvexInput(MeshCollider collider)
        {
            Frame(collider.transform);var mesh=collider.sharedMesh;
            SurfaceRules.Need(mesh!=null&&mesh.isReadable,"READABLE_CONVEX_MESH_REQUIRED");
            var v=mesh.vertices.Select(p=>World(collider.transform,p)).ToArray();
            SurfaceRules.Need(v.Length>=4&&v.All(SurfaceRules.Finite),"INVALID_CONVEX_INPUT_VERTICES");
            var origin=v[0];var line=v.OrderByDescending(p=>(p-origin).Length).First()-origin;
            var side=v.OrderByDescending(p=>Point3.Cross(line,p-origin).Length).First()-origin;var normal=Point3.Cross(line,side);
            SurfaceRules.Need(normal.Length>0&&v.Max(p=>Math.Abs(Point3.Dot(normal,p-origin)))/normal.Length>SurfaceRules.RegistrationAgreementM,"FLAT_OR_UNRESOLVED_CONVEX_INPUT");
            // MeshCollider.convex cooks a hull of its input points; input
            // triangles need not already form a closed hull. Its true inside
            // predicate is the native ClosestPoint below, NOT source planes.
            // Source vertices provide signed support only, never native proof.
            var local=mesh.vertices;
            var faces=ConvexFaces(local.Select(p=>new Point3(p)).ToArray());
            return new WorldSolid{vertices=v,planes=null,nativeConvex=true,frozenLocal=local,frozenFaces=faces,
                surfaceTriangles=faces.Select(f=>f.Select(i=>v[i]).ToArray()).ToArray()};
        }
        // Incremental convex hull, computed ONCE from the frozen cooking input.
        // Input triangles are not necessarily the cooked hull (open caps are
        // valid input). Native ClosestPoint remains necessary for contact proof.
        static int[][] ConvexFaces(Point3[] v)
        {
            int a=0,b=Enumerable.Range(1,v.Length-1).OrderByDescending(i=>(v[i]-v[a]).Length).First();
            int c=Enumerable.Range(0,v.Length).OrderByDescending(i=>Point3.Cross(v[b]-v[a],v[i]-v[a]).Length).First();
            var axis=Point3.Cross(v[b]-v[a],v[c]-v[a]);
            int d=Enumerable.Range(0,v.Length).OrderByDescending(i=>Math.Abs(Point3.Dot(axis,v[i]-v[a]))).First();
            SurfaceRules.Need(axis.Length>0&&Math.Abs(Point3.Dot(axis,v[d]-v[a]))>0,"FLAT_CONVEX_HULL");
            var inside=(v[a]+v[b]+v[c]+v[d])*.25;
            Func<int,int,int,int[]> face=(i,j,k)=>Point3.Dot(Point3.Cross(v[j]-v[i],v[k]-v[i]),inside-v[i])>0?new[]{i,k,j}:new[]{i,j,k};
            var faces=new List<int[]>{face(a,b,c),face(a,d,b),face(a,c,d),face(b,d,c)};
            var seed=new[]{a,b,c,d};
            for(int i=0;i<v.Length;i++)
            {
                if(seed.Contains(i))continue;
                var seen=faces.Where(f=>Point3.Dot(Point3.Cross(v[f[1]]-v[f[0]],v[f[2]]-v[f[0]]),v[i]-v[f[0]])>0).ToArray();
                var edges=new Dictionary<string,int[]>();
                foreach(var f in seen)for(int k=0;k<3;k++)
                {
                    int u=f[k],w=f[(k+1)%3];string key=Math.Min(u,w)+":"+Math.Max(u,w);
                    if(edges.ContainsKey(key))edges.Remove(key);else edges.Add(key,new[]{u,w});
                }
                foreach(var f in seen)faces.Remove(f);
                foreach(var e in edges.Values)if(Point3.Cross(v[e[0]]-v[i],v[e[1]]-v[i]).Length>0)faces.Add(face(e[0],e[1],i));
            }
            SurfaceRules.Need(faces.Count>=4,"CONVEX_HULL_UNRESOLVED");return faces.ToArray();
        }
        static WorldSolid Build(Transform t,Vector3[] local,int[] triangles,bool requireConvex=true)
        {
            SurfaceRules.Need(local.Length>=4&&triangles.Length>=12&&triangles.Length%3==0,"EMPTY_OR_FLAT_SOLID");
            var v=local.Select(p=>World(t,p)).ToArray();SurfaceRules.Need(v.All(SurfaceRules.Finite),"NONFINITE_VERTEX");
            var centre=new Point3();foreach(var p in v)centre+=p;centre*=1.0/v.Length;
            var planes=new List<Plane3>();var surfaces=new List<Point3[]>();var faces=new List<int[]>();var edgeCounts=new Dictionary<string,int>();
            // Weld topology in local coordinates; only establishes eligibility.
            // Native geometry and all world signed distances remain unrounded.
            Func<Vector3,string> key=p=>Math.Round((double)p.x/1e-6)+","+Math.Round((double)p.y/1e-6)+","+Math.Round((double)p.z/1e-6);
            for(int i=0;i<triangles.Length;i+=3)
            {
                int ia=triangles[i],ib=triangles[i+1],ic=triangles[i+2];
                SurfaceRules.Need(ia>=0&&ib>=0&&ic>=0&&ia<v.Length&&ib<v.Length&&ic<v.Length,"MESH_INDEX_OUT_OF_RANGE");
                var keys=new[]{key(local[ia]),key(local[ib]),key(local[ic])};
                // Unity primitive seams/poles contain collapsed triangles.
                // They must not become arbitrarily oriented solid planes.
                // Only geometrically sub-registration edges may be ignored;
                // all original vertices still participate in signed support.
                if(keys.Distinct().Count()!=3)
                {
                    var ids=new[]{ia,ib,ic};
                    for(int k=0;k<3;k++)for(int j=k+1;j<3;j++)if(keys[k]==keys[j])SurfaceRules.Need((v[ids[k]]-v[ids[j]]).Length<=SurfaceRules.RegistrationAgreementM,"TOPOLOGY_WELD_EXCEEDS_REGISTRATION_BOUND");
                    continue;
                }
                var a=v[ia];var b=v[ib];var c=v[ic];var n=Point3.Cross(b-a,c-a);double length=n.Length;
                if(length<1e-18)continue;
                n*=1.0/length;if(Point3.Dot(n,(a+b+c)*(1.0/3)-centre)<0)n*= -1;
                var plane=new Plane3{normal=n,point=a};
                if(requireConvex)SurfaceRules.Need(v.All(p=>plane.Distance(p)<=SurfaceRules.RegistrationAgreementM),"NONCONVEX_OR_INCONSISTENT_MESH: face="+(i/3)+" max_m="+v.Max(p=>plane.Distance(p)).ToString("R"));
                planes.Add(plane);surfaces.Add(new[]{a,b,c});faces.Add(new[]{ia,ib,ic});
                for(int e=0;e<3;e++){var x=keys[e];var y=keys[(e+1)%3];var edge=String.CompareOrdinal(x,y)<0?x+"|"+y:y+"|"+x;edgeCounts[edge]=edgeCounts.ContainsKey(edge)?edgeCounts[edge]+1:1;}
            }
            SurfaceRules.Need(planes.Count>=4&&edgeCounts.Count>=6&&edgeCounts.Values.All(c=>c==2),"OPEN_OR_NONMANIFOLD_MESH");
            SurfaceRules.Need(Math.Abs(surfaces.Sum(q=>Point3.Dot(q[0]-centre,Point3.Cross(q[1]-centre,q[2]-centre))))>1e-18,"ZERO_VOLUME_VISIBLE_SOLID");
            if(requireConvex)SurfaceRules.Need(planes.All(p=>p.Distance(centre)<0),"ZERO_VOLUME_OR_INVALID_WINDING");
            return new WorldSolid{vertices=v,planes=planes.ToArray(),surfaceTriangles=surfaces.ToArray(),windingContains=!requireConvex,frozenLocal=(Vector3[])local.Clone(),frozenFaces=faces.ToArray()};
        }
        public WorldSolid InFrame(Transform t)
        {
            Frame(t);var v=frozenLocal.Select(p=>World(t,p)).ToArray();var centre=new Point3();foreach(var p in v)centre+=p;centre*=1.0/v.Length;
            var triangles=frozenFaces.Select(f=>f.Select(i=>v[i]).ToArray()).ToArray();
            var ps=triangles.Select(q=>{var n=Point3.Cross(q[1]-q[0],q[2]-q[0]);n*=1/n.Length;if(Point3.Dot(n,centre-q[0])>0)n*= -1;return new Plane3{normal=n,point=q[0]};}).ToArray();
            return new WorldSolid{vertices=v,planes=nativeConvex?null:ps,surfaceTriangles=triangles,windingContains=windingContains,nativeConvex=nativeConvex};
        }
        public double Minimum(Point3 n,Point3 p)=>vertices.Min(v=>Point3.Dot(n,v-p));
        public double FinitePadMinimum(Point3 n,List<Point3> patch)
        {
            // Clip each real surface triangle to the three in-plane edges of
            // the pad footprint. No offset/rounding is applied to signed depth.
            double minimum=double.MaxValue;var centre=(patch[0]+patch[1]+patch[2])*(1.0/3);
            foreach(var face in surfaceTriangles)
            {
                var polygon=face.ToList();
                for(int k=0;k<3&&polygon.Count>0;k++)
                {
                    var a=patch[k];var inward=Point3.Cross(n,patch[(k+1)%3]-a);if(Point3.Dot(inward,centre-a)<0)inward*= -1;
                    polygon=ClipPlane(polygon,new Plane3{normal=inward*(-1),point=a});
                }
                foreach(var point in polygon)minimum=Math.Min(minimum,Point3.Dot(n,point-patch[0]));
            }
            return minimum;
        }
        public bool Contains(Point3 p)
        {
            if(!SurfaceRules.Finite(p))return false;
            if(!windingContains)return planes.All(q=>q.Distance(p)<=0);
            // Solid angle winding of the actual closed visible triangles.
            // No expanded half-spaces or metric positive-gap epsilon.
            double angle=0;
            foreach(var t in surfaceTriangles)
            {
                var a=t[0]-p;var b=t[1]-p;var c=t[2]-p;
                if(a.Length==0||b.Length==0||c.Length==0)return true;
                double numerator=Point3.Dot(a,Point3.Cross(b,c));
                double denominator=a.Length*b.Length*c.Length+Point3.Dot(a,b)*c.Length+Point3.Dot(b,c)*a.Length+Point3.Dot(c,a)*b.Length;
                angle+=2*Math.Atan2(numerator,denominator);
            }
            return Math.Abs(angle)>2*Math.PI;
        }
        static Point3 TrianglePoint(Point3 p,Point3 a,Point3 b,Point3 c)
        {
            var ab=b-a;var ac=c-a;var ap=p-a;double d1=Point3.Dot(ab,ap),d2=Point3.Dot(ac,ap);if(d1<=0&&d2<=0)return a;
            var bp=p-b;double d3=Point3.Dot(ab,bp),d4=Point3.Dot(ac,bp);if(d3>=0&&d4<=d3)return b;
            double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0)return a+ab*(d1/(d1-d3));
            var cp=p-c;double d5=Point3.Dot(ab,cp),d6=Point3.Dot(ac,cp);if(d6>=0&&d5<=d6)return c;
            double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0)return a+ac*(d2/(d2-d6));
            double va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0)return b+(c-b)*((d4-d3)/(d4-d3+d5-d6));
            double inv=1/(va+vb+vc);return a+ab*(vb*inv)+ac*(vc*inv);
        }
        public double SurfaceDistance(Point3 p)=>surfaceTriangles.Min(t=>(p-TrianglePoint(p,t[0],t[1],t[2])).Length);
        static bool ClipSegmentToPatch(ref Point3 a,ref Point3 b,List<Point3> patch,Point3 normal)
        {
            var centre=(patch[0]+patch[1]+patch[2])*(1.0/3);
            for(int i=0;i<3;i++)
            {
                var p=patch[i];var edge=patch[(i+1)%3]-p;var inward=Point3.Cross(normal,edge);if(Point3.Dot(inward,centre-p)<0)inward*= -1;
                double da=Point3.Dot(inward,a-p),db=Point3.Dot(inward,b-p);if(da<0&&db<0)return false;
                if((da<0)!=(db<0)){var cross=a+(b-a)*(da/(da-db));if(da<0)a=cross;else b=cross;}
            }
            return true;
        }
        public bool VisiblePatchWitness(List<Point3> patch,Point3 normal,out Point3 witness)
        {
            witness=new Point3();var points=new List<Point3>();var plane=new Plane3{normal=normal,point=patch[0]};
            foreach(var t in surfaceTriangles)
            {
                var intersections=new List<Point3>();
                for(int i=0;i<3;i++)
                {
                    var a=t[i];var b=t[(i+1)%3];double da=plane.Distance(a),db=plane.Distance(b);
                    if(da==0)intersections.Add(a);
                    if((da<0&&db>0)||(da>0&&db<0))intersections.Add(a+(b-a)*(da/(da-db)));
                }
                if(intersections.Count>=2)
                    for(int i=1;i<intersections.Count;i++)
                    {
                        var a=intersections[0];var b=intersections[i];if(ClipSegmentToPatch(ref a,ref b,patch,normal)){points.Add(a);points.Add(b);}
                    }
            }
            foreach(var p in patch)if(Contains(p))points.Add(p);
            if(points.Count<3)return false;
            var centre=new Point3();foreach(var p in points)centre+=p;centre*=1.0/points.Count;
            double area=0;for(int i=0;i<points.Count;i++)area=Math.Max(area,Point3.Cross(points[i]-centre,points[(i+1)%points.Count]-centre).Length);
            if(area<=1e-18||!Contains(new Point3(centre.Float)))return false;
            witness=centre;return true;
        }
        public List<Point3> Clip(List<Point3> patch)
        {
            var result=patch;
            foreach(var plane in planes)
            {
                if(result.Count==0)break;
                var output=new List<Point3>();
                for(int i=0;i<result.Count;i++)
                {
                    var a=result[i];var b=result[(i+1)%result.Count];double da=plane.Distance(a),db=plane.Distance(b);
                    if(da<=0)output.Add(a);
                    if((da<=0)!=(db<=0))output.Add(a+(b-a)*(da/(da-db)));
                }
                result=output;
            }
            return result;
        }
        static List<Point3> ClipPlane(List<Point3> polygon,Plane3 plane)
        {
            var output=new List<Point3>();
            for(int i=0;i<polygon.Count;i++)
            {
                var a=polygon[i];var b=polygon[(i+1)%polygon.Count];double da=plane.Distance(a),db=plane.Distance(b);
                if(da<=0)output.Add(a);
                if((da<=0)!=(db<=0))output.Add(a+(b-a)*(da/(da-db)));
            }
            return output;
        }
    }
    public sealed class FrozenTargetSurfaces
    {
        readonly Rigidbody target;
        readonly string frozenAncestors;
        readonly MemberBinding[] members;
        readonly string signature;
        readonly string fastSignature;
        readonly Dictionary<Collider,WorldSolid> physicalTemplates=new Dictionary<Collider,WorldSolid>();
        readonly Dictionary<Collider,WorldSolid> visibleTemplates=new Dictionary<Collider,WorldSolid>();
        readonly Dictionary<Collider,WorldSolid> physicalWorld=new Dictionary<Collider,WorldSolid>();
        readonly Dictionary<Collider,WorldSolid> visibleWorld=new Dictionary<Collider,WorldSolid>();
        readonly Dictionary<Collider,Matrix4x4> physicalFrames=new Dictionary<Collider,Matrix4x4>();
        readonly Dictionary<Collider,Matrix4x4> visibleFrames=new Dictionary<Collider,Matrix4x4>();
        int validatedStep=-1;
        public int FullGeometryChecks {get;private set;}
        readonly bool wasKinematic;
        public readonly int targetId;
        public int MemberCount=>members.Length;
        public string Fingerprint=>signature;
        // Geometry-only access is internal to the native gate integration.
        // None of these methods can issue a permit or change a Rigidbody.
        internal Rigidbody Body=>target;
        internal Collider[] MemberColliders=>members.Select(b=>b.collider).ToArray();
        internal bool CanProve(Collider member)=>members.Any(b=>b.collider==member&&b.role==MemberRole.VisibleGripSurface);
        public FrozenTargetSurfaces(Rigidbody body,IEnumerable<MemberBinding> bindings)
        {
            SurfaceRules.Need(body!=null&&!body.isKinematic,"DYNAMIC_TARGET_REQUIRED");
            target=body;wasKinematic=body.isKinematic;targetId=body.GetInstanceID();members=bindings.ToArray();frozenAncestors=AncestorSignature();
            SurfaceRules.Need(members.Length>=1&&members.Length<=32&&members.Select(b=>b.collider).Distinct().Count()==members.Length,"INVALID_MEMBER_BINDINGS");
            ValidateMembership();
            foreach(var b in members)
            {
                var physical=Physical(b.collider);
                physicalTemplates.Add(b.collider,physical);
                if(b.role==MemberRole.SupportOnly){SurfaceRules.Need(b.visible==null,"SUPPORT_MUST_NOT_SUPPLY_VISIBLE_PROOF");continue;}
                SurfaceRules.Need(b.role==MemberRole.VisibleGripSurface&&b.visible!=null&&b.visible.GetComponent<Renderer>()!=null&&b.visible.GetComponent<Renderer>().enabled&&b.visible.gameObject.activeInHierarchy,"VISIBLE_SURFACE_REQUIRED");
                SurfaceRules.Need(b.visible.transform.IsChildOf(body.transform)||b.visible.transform==body.transform,"FOREIGN_VISIBLE_GEOMETRY");
                var visible=WorldSolid.VisibleMesh(b.visible.transform,b.visible.sharedMesh);
                visibleTemplates.Add(b.collider,visible);
                SurfaceRules.Need(physical.vertices.All(p=>visible.Contains(p)||visible.SurfaceDistance(p)<=SurfaceRules.RegistrationAgreementM),"COLLIDER_OUTSIDE_VISIBLE_SOLID");
            }
            signature=Signature();fastSignature=Signature(false);
        }
        static WorldSolid Physical(Collider c)
        {
            if(c is BoxCollider b)return WorldSolid.Box(b);
            if(c is MeshCollider m){SurfaceRules.Need(m.convex,"NONCONVEX_PHYSICAL_MESH");return WorldSolid.CookedConvexInput(m);}
            throw new InvalidOperationException("MATCHED_BOX_OR_CONVEX_MESH_REQUIRED");
        }
        void ValidateMembership()
        {
            SurfaceRules.Need(target!=null&&target.GetInstanceID()==targetId,"TARGET_IDENTITY_CHANGED");
            SurfaceRules.Need(AncestorSignature()==frozenAncestors,"FROZEN_ANCESTOR_CHAIN_CHANGED");
            var actual=target.GetComponentsInChildren<Collider>(true);
            SurfaceRules.Need(actual.Length==members.Length&&actual.All(c=>members.Any(b=>b.collider==c)),"TARGET_MEMBERSHIP_CHANGED");
            foreach(var b in members)
            {
                if(b.collider is MeshCollider mesh)SurfaceRules.Need(mesh.convex,"NONCONVEX_PHYSICAL_MESH");
                SurfaceRules.Need(b.collider!=null&&b.collider.attachedRigidbody==target&&b.collider.enabled&&!b.collider.isTrigger&&b.collider.gameObject.activeInHierarchy,"INVALID_OR_NESTED_MEMBER");
            }
        }
        string AncestorSignature()
        {
            using(var stream=new MemoryStream())using(var w=new BinaryWriter(stream))
            {
                int count=0;
                for(var p=target.transform.parent;p!=null;p=p.parent)
                {
                    SurfaceRules.Need(++count<=32,"ANCESTOR_CHAIN_TOO_DEEP");
                    SurfaceRules.Need(p.GetComponent<Rigidbody>()==null&&p.GetComponent<ArticulationBody>()==null,"STATIC_ANCESTOR_REQUIRED");
                    SurfaceRules.Need(p.localScale==Vector3.one,"UNIT_ANCESTOR_SCALE_REQUIRED");
                    w.Write(p.GetInstanceID());w.Write(p.gameObject.activeInHierarchy);
                    V(w,p.localPosition);Q(w,p.localRotation);V(w,p.localScale);
                    var matrix=p.localToWorldMatrix;
                    for(int i=0;i<16;i++){SurfaceRules.Need(SurfaceRules.Finite(matrix[i]),"NONFINITE_ANCESTOR_FRAME");w.Write(matrix[i]);}
                }
                w.Write(count);w.Flush();using(var sha=SHA256.Create())return BitConverter.ToString(sha.ComputeHash(stream.ToArray())).Replace("-","");
            }
        }
        static void V(BinaryWriter w,Vector3 v){w.Write(v.x);w.Write(v.y);w.Write(v.z);}
        static void Q(BinaryWriter w,Quaternion q){w.Write(q.x);w.Write(q.y);w.Write(q.z);w.Write(q.w);}
        static void Mesh(BinaryWriter w,Mesh mesh,bool content)
        {
            SurfaceRules.Need(mesh!=null&&mesh.isReadable,"MESH_CHANGED_OR_UNREADABLE");w.Write(mesh.GetInstanceID());
            w.Write(mesh.vertexCount);w.Write(mesh.subMeshCount);V(w,mesh.bounds.center);V(w,mesh.bounds.size);
            for(int k=0;k<mesh.subMeshCount;k++)w.Write(mesh.GetIndexCount(k));
            if(content){var v=mesh.vertices;var f=mesh.triangles;foreach(var p in v)V(w,p);foreach(int i in f)w.Write(i);}
        }
        void Chain(BinaryWriter w,Transform t)
        {
            var chain=new List<Transform>();for(var p=t;p!=null&&p!=target.transform;p=p.parent)chain.Add(p);
            SurfaceRules.Need(t==target.transform||t.IsChildOf(target.transform),"DETACHED_MEMBER");w.Write(chain.Count);
            foreach(var p in chain){w.Write(p.GetInstanceID());V(w,p.localPosition);Q(w,p.localRotation);V(w,p.localScale);}
            // Root rigid motion is permitted; its actual authored scale is not.
            V(w,target.transform.localScale);
        }
        string Signature(bool content=true)
        {
            using(var s=new MemoryStream())using(var w=new BinaryWriter(s))
            {
                w.Write(targetId);w.Write(members.Length);
                foreach(var b in members.OrderBy(b=>b.collider.GetInstanceID()))
                {
                    var c=b.collider;w.Write(c.GetInstanceID());w.Write((int)b.role);w.Write(c.enabled);w.Write(c.isTrigger);w.Write(c.gameObject.activeInHierarchy);w.Write(c.contactOffset);w.Write(c.sharedMaterial==null?0:c.sharedMaterial.GetInstanceID());
                    if(c.sharedMaterial!=null){var m=c.sharedMaterial;w.Write(m.staticFriction);w.Write(m.dynamicFriction);w.Write(m.bounciness);w.Write((int)m.frictionCombine);w.Write((int)m.bounceCombine);}Chain(w,c.transform);
                    if(c is BoxCollider box){w.Write(1);V(w,box.center);V(w,box.size);}
                    else if(c is MeshCollider mesh){w.Write(2);w.Write(mesh.convex);w.Write((int)mesh.cookingOptions);Mesh(w,mesh.sharedMesh,content);}
                    else throw new InvalidOperationException("UNSUPPORTED_MEMBER_CHANGED");
                    w.Write(b.visible==null?0:b.visible.GetInstanceID());
                    if(b.visible!=null){var renderer=b.visible.GetComponent<Renderer>();SurfaceRules.Need(renderer!=null,"VISIBLE_RENDERER_CHANGED");w.Write(renderer.GetInstanceID());w.Write(renderer.enabled);w.Write(renderer.gameObject.activeInHierarchy);Chain(w,b.visible.transform);Mesh(w,b.visible.sharedMesh,content);}
                }
                w.Flush();using(var sha=SHA256.Create())return BitConverter.ToString(sha.ComputeHash(s.ToArray())).Replace("-","").ToLowerInvariant();
            }
        }
        public void CheckUnchanged()
        {SurfaceRules.Need(target!=null&&target.isKinematic==wasKinematic,"TARGET_DYNAMIC_STATE_CHANGED");CheckGeometryUnchanged();}
        internal void CheckGeometryUnchanged()
        {ValidateMembership();FullGeometryChecks++;SurfaceRules.Need(Signature()==signature,"TARGET_SHAPE_OR_VISIBLE_BINDING_CHANGED");}
        internal void ValidateForStep(int step,bool held,bool full=false)
        {
            SurfaceRules.Need(target!=null&&target.isKinematic==held,"TARGET_DYNAMIC_STATE_CHANGED");ValidateMembership();
            SurfaceRules.Need(Signature(false)==fastSignature,"TARGET_SHAPE_OR_VISIBLE_BINDING_CHANGED");
            if(full||(validatedStep!=step&&step%20==0))CheckGeometryUnchanged();validatedStep=step;
        }
        WorldSolid Cached(Collider member,bool visible)
        {
            var binding=members.Single(b=>b.collider==member);var t=visible?binding.visible.transform:member.transform;
            var frames=visible?visibleFrames:physicalFrames;var worlds=visible?visibleWorld:physicalWorld;var templates=visible?visibleTemplates:physicalTemplates;
            var matrix=t.localToWorldMatrix;
            if(!frames.TryGetValue(member,out var old)||!SameFrame(old,matrix)){worlds[member]=templates[member].InFrame(t);frames[member]=matrix;}
            return worlds[member];
        }
        static bool SameFrame(Matrix4x4 a,Matrix4x4 b){for(int k=0;k<16;k++)if(a[k]!=b[k])return false;return true;}
        internal bool ContainsOriginalWitness(Collider member,Vector3 witness)
        {
            var binding=members.SingleOrDefault(b=>b.collider==member);
            if(binding==null||binding.role!=MemberRole.VisibleGripSurface)return false;
            var point=new Point3(witness);var physical=Cached(member,false);
            return (physical.planes==null||physical.Contains(point))&&Cached(member,true).Contains(point)&&(member.ClosestPoint(witness)-witness).sqrMagnitude==0;
        }
        public SurfaceQuery Query(Collider member,Vector3 inwardNormal,Vector3[] worldTriangle)
        {return QueryCore(member,inwardNormal,worldTriangle,false,false);}
        internal SurfaceQuery QueryHeldGeometry(Collider member,Vector3 inwardNormal,Vector3[] worldTriangle)
        {return QueryCore(member,inwardNormal,worldTriangle,true,false);}
        internal SurfaceQuery QueryForGate(Collider member,Vector3 normal,Vector3[] patch,bool held,int step)
        {SurfaceRules.Need(validatedStep==step&&target!=null&&target.isKinematic==held,"GEOMETRY_NOT_VALIDATED_THIS_STEP");return QueryCore(member,normal,patch,held,true);}
        SurfaceQuery QueryCore(Collider member,Vector3 inwardNormal,Vector3[] worldTriangle,bool geometryOnly,bool validated)
        {
            var result=new SurfaceQuery{target_instance=targetId,member_instance=member==null?0:member.GetInstanceID(),reason="unproved"};
            try
            {
                if(!validated){if(geometryOnly)CheckGeometryUnchanged();else CheckUnchanged();}var binding=members.SingleOrDefault(b=>b.collider==member);
                SurfaceRules.Need(binding!=null&&binding.role==MemberRole.VisibleGripSurface,"MEMBER_CANNOT_PROVE_VISIBLE_CONTACT");
                var n=new Point3(inwardNormal);SurfaceRules.Need(SurfaceRules.Finite(n)&&Math.Abs(n.Length-1)<4e-7,"UNIT_INWARD_NORMAL_REQUIRED");
                SurfaceRules.Need(worldTriangle!=null&&worldTriangle.Length==3,"PAD_TRIANGLE_REQUIRED");
                var patch=worldTriangle.Select(v=>new Point3(v)).ToList();SurfaceRules.Need(patch.All(SurfaceRules.Finite),"NONFINITE_PATCH");
                var cross=Point3.Cross(patch[1]-patch[0],patch[2]-patch[0]);
                SurfaceRules.Need(cross.Length>1e-12&&Math.Abs(Point3.Dot(cross,n))/cross.Length>1-4e-6,"PATCH_NOT_ON_CONTACT_PLANE");
                var physical=Cached(member,false);var visible=Cached(member,true);
                result.physical_gap_m=physical.FinitePadMinimum(n,patch);result.visible_gap_m=visible.FinitePadMinimum(n,patch);
                SurfaceRules.Need(SurfaceRules.Allowed(result.physical_gap_m)&&SurfaceRules.Allowed(result.visible_gap_m),"STRICT_GAP_OR_PENETRATION_REJECTED");
                SurfaceRules.Need(visible.VisiblePatchWitness(patch,n,out var centre),"NO_VISIBLE_CONTACT_PATCH");
                var witness=centre.Float;var actual=new Point3(witness);
                SurfaceRules.Need((physical.planes==null||physical.Contains(actual))&&visible.Contains(actual),"NO_STRICT_VISIBLE_WITNESS");
                SurfaceRules.Need((member.ClosestPoint(witness)-witness).sqrMagnitude==0,"NATIVE_QUERY_WITNESS_OUTSIDE");
                result.world_witness=witness;result.proved=true;result.reason="query_only_visible_patch";
            }
            catch(InvalidOperationException e){result.reason=e.Message;}
            return result;
        }
    }
}
