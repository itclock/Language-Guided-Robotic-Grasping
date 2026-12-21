using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;
using UnityEngine.Rendering;

namespace WsgInstalledGrip
{
    // Same tool-aligned source coordinates as the audited URDF, NOT the old
    // bench's (x,z,y) frame. ROS FLU -> Unity RUF is (-y,z,x).
    public static class InstalledGripGeometry
    {
        public static void Check(bool ok,string reason){if(!ok)throw new InvalidOperationException(reason);}
        public static Vector3 Convert(Vector3 p){return new Vector3(-p.y,p.z,p.x);}
        public static Vector3 Parse(string text)
        {
            if(string.IsNullOrEmpty(text))return Vector3.zero;
            var p=text.Split(new[]{' '},StringSplitOptions.RemoveEmptyEntries);Check(p.Length==3,"Expected 3-vector");
            return new Vector3(float.Parse(p[0],CultureInfo.InvariantCulture),float.Parse(p[1],CultureInfo.InvariantCulture),float.Parse(p[2],CultureInfo.InvariantCulture));
        }
        public static Quaternion Rpy(Vector3 r)
        {
            double cr=Math.Cos(r.x/2),sr=Math.Sin(r.x/2),cp=Math.Cos(r.y/2),sp=Math.Sin(r.y/2),cy=Math.Cos(r.z/2),sy=Math.Sin(r.z/2);
            return new Quaternion((float)(cr*sp*cy+sr*cp*sy),(float)(-cr*cp*sy+sr*sp*cy),(float)(-sr*cp*cy+cr*sp*sy),(float)(cr*cp*cy+sr*sp*sy));
        }
        public static Mesh Stl(string path)
        {
            var raw=File.ReadAllBytes(path);int n=(int)BitConverter.ToUInt32(raw,80);Check(raw.Length==84+50*n,"Expected binary STL");
            var v=new Vector3[n*3];var f=new int[n*3];
            for(int i=0;i<n;i++)for(int k=0;k<3;k++)
            {
                int o=96+50*i+12*k;v[3*i+k]=Convert(new Vector3(BitConverter.ToSingle(raw,o),BitConverter.ToSingle(raw,o+4),BitConverter.ToSingle(raw,o+8)));
                f[3*i+k]=3*i+(k==0?0:3-k);
            }
            var mesh=new Mesh{name=Path.GetFileNameWithoutExtension(path),indexFormat=IndexFormat.UInt32,vertices=v,triangles=f};mesh.RecalculateBounds();mesh.RecalculateNormals();return mesh;
        }
        public static List<Vector3[]> PadTriangles(Mesh mesh)
        {
            var result=new List<Vector3[]>();var v=mesh.vertices;var f=mesh.triangles;
            for(int i=0;i<f.Length;i+=3)
            {
                var a=v[f[i]];var b=v[f[i+1]];var c=v[f[i+2]];
                if(Mathf.Abs(a.z+.009f)<1e-8f&&Mathf.Abs(b.z+.009f)<1e-8f&&Mathf.Abs(c.z+.009f)<1e-8f)result.Add(new[]{a,b,c});
            }
            Check(result.Count==30,"Original visible pad plane changed");return result;
        }
        static float Cross(Vector2 a,Vector2 b){return a.x*b.y-a.y*b.x;}
        static float Segment(Vector2 p,Vector2 a,Vector2 b)
        {var d=b-a;float t=d.sqrMagnitude>0?Mathf.Clamp01(Vector2.Dot(p-a,d)/d.sqrMagnitude):0;return Vector2.Distance(p,a+t*d);}
        public static bool OnPad(Vector3 point,List<Vector3[]> triangles)
        {
            var p=new Vector2(point.x,point.y);
            foreach(var t in triangles)
            {
                var a=new Vector2(t[0].x,t[0].y);var b=new Vector2(t[1].x,t[1].y);var c=new Vector2(t[2].x,t[2].y);
                float d=Cross(b-a,c-a);if(Mathf.Abs(d)<1e-12f)continue;
                float u=Cross(p-a,c-a)/d,w=Cross(b-a,p-a)/d;
                if(u>=0&&w>=0&&u+w<=1)return true;
                // Same original bench's in-plane numerical edge bound ONLY;
                // never used for normal gap or penetration acceptance.
                if(Segment(p,a,b)<=1e-7f||Segment(p,b,c)<=1e-7f||Segment(p,c,a)<=1e-7f)return true;
            }
            return false;
        }
        public static void BoxExtentInRoot(BoxCollider box,Transform root,out float low,out float high)
        {
            low=float.PositiveInfinity;high=float.NegativeInfinity;
            for(int x=-1;x<=1;x+=2)for(int y=-1;y<=1;y+=2)for(int z=-1;z<=1;z+=2)
            {
                var local=box.center+Vector3.Scale(box.size,new Vector3(x,y,z))*.5f;
                float value=root.InverseTransformPoint(box.transform.TransformPoint(local)).z;low=Mathf.Min(low,value);high=Mathf.Max(high,value);
            }
        }
        // Only AFTER authenticated same-step physical contacts: choose an
        // audit point inside the same real planar contact patch, not an edge
        // corner that world/local float conversion can move outside later.
        // This moves no body, no jaw and no point along the pad normal.
        public static bool PatchWitness(MeshCollider pad,BoxCollider box,List<Vector3[]> triangles,out Vector3 witness)
        {
            witness=Vector3.zero;float best=0;
            foreach(var tri in triangles)
            {
                var polygon=new List<Vector3>();foreach(var p in tri)polygon.Add(new Vector3(p.x,p.y,-.009f));
                for(int axis=0;axis<3;axis++)foreach(float sign in new[]{-1f,1f})
                {
                    if(polygon.Count==0)break;var clipped=new List<Vector3>();
                    for(int i=0;i<polygon.Count;i++)
                    {
                        var a=polygon[i];var b=polygon[(i+1)%polygon.Count];
                        float da=box.size[axis]*.5f-sign*(box.transform.InverseTransformPoint(pad.transform.TransformPoint(a))[axis]-box.center[axis]);
                        float db=box.size[axis]*.5f-sign*(box.transform.InverseTransformPoint(pad.transform.TransformPoint(b))[axis]-box.center[axis]);
                        if(da>=0)clipped.Add(a);
                        if((da>=0)!=(db>=0))clipped.Add(a+(b-a)*(da/(da-db)));
                    }
                    polygon=clipped;
                }
                if(polygon.Count<3)continue;float area=0;Vector3 center=Vector3.zero;
                for(int i=0;i<polygon.Count;i++){var a=polygon[i];var b=polygon[(i+1)%polygon.Count];area+=a.x*b.y-a.y*b.x;center+=a;}
                area=Mathf.Abs(area);center/=polygon.Count;center.z=-.009f;
                if(area<=1e-12f||area<=best||!OnPad(center,triangles))continue;
                var world=pad.transform.TransformPoint(center);
                if((box.ClosestPoint(world)-world).sqrMagnitude!=0)continue;
                best=area;witness=center;
            }
            return best>0;
        }
    }
}
