using System;
using System.Collections.Generic;
using UnityEngine;
using G=WsgInstalledGrip.InstalledGripGeometry;

namespace WsgGeneralContact
{
    public struct D3
    {
        public double x,y,z;public D3(double a,double b,double c){x=a;y=b;z=c;}public D3(Vector3 v){x=v.x;y=v.y;z=v.z;}
        public double this[int i]{get{return i==0?x:i==1?y:z;}}
        public static D3 operator +(D3 a,D3 b){return new D3(a.x+b.x,a.y+b.y,a.z+b.z);}
        public static D3 operator -(D3 a,D3 b){return new D3(a.x-b.x,a.y-b.y,a.z-b.z);}
        public static D3 operator *(D3 a,double b){return new D3(a.x*b,a.y*b,a.z*b);}
        public static D3 operator /(D3 a,double b){return a*(1/b);}
        public static double Dot(D3 a,D3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
        public double Length2{get{return Dot(this,this);}}public Vector3 Float{get{return new Vector3((float)x,(float)y,(float)z);}}
    }
    public sealed class Frame
    {
        readonly Matrix4x4 m;readonly double a,b,c,d,e,f,g,h,i,det;
        public Frame(Transform t)
        {
            for(var p=t;p!=null;p=p.parent)G.Check(p.localScale==Vector3.one,"Scaled shape hierarchy unsupported");
            m=t.localToWorldMatrix;a=m.m00;b=m.m01;c=m.m02;d=m.m10;e=m.m11;f=m.m12;g=m.m20;h=m.m21;i=m.m22;
            det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g);G.Check(Math.Abs(det)>.9&&Math.Abs(det)<1.1,"Invalid rigid affine frame");
        }
        public D3 World(D3 p){return new D3(a*p.x+b*p.y+c*p.z+m.m03,d*p.x+e*p.y+f*p.z+m.m13,g*p.x+h*p.y+i*p.z+m.m23);}
        public D3 Local(D3 p)
        {double x=p.x-m.m03,y=p.y-m.m13,z=p.z-m.m23;return new D3(((e*i-f*h)*x+(c*h-b*i)*y+(b*f-c*e)*z)/det,((f*g-d*i)*x+(a*i-c*g)*y+(c*d-a*f)*z)/det,((d*h-e*g)*x+(b*g-a*h)*y+(a*e-b*d)*z)/det);}
        public D3 InwardNormal
        {get{var v=new D3(-(d*h-e*g)/det,-(b*g-a*h)/det,-(a*e-b*d)/det);return v/Math.Sqrt(v.Length2);}}
    }
    public static class SurfaceGeometry
    {
        public const double Cap=.0008;
        public static bool Finite(double v){return !double.IsNaN(v)&&!double.IsInfinity(v);}
        public static bool Allowed(double gap){return Finite(gap)&&gap<=0&&gap>=-Cap;}
        public static bool Supported(Collider c){return c is BoxCollider||c is SphereCollider;}
        public static List<Collider> Members(Rigidbody target)
        {
            G.Check(target!=null&&!target.isKinematic,"Dynamic target required");
            var result=new List<Collider>();
            foreach(var c in target.GetComponentsInChildren<Collider>())
            {
                G.Check(c.attachedRigidbody==target,"Nested/different target Rigidbody unsupported");
                G.Check(c.enabled&&!c.isTrigger&&c.gameObject.activeInHierarchy&&Supported(c),"Unsupported/disabled target member");
                new Frame(c.transform);result.Add(c);
            }
            G.Check(result.Count>0&&result.Count<=32,"Target member set must contain 1..32 colliders");return result;
        }
        static double Minimum(Collider shape,D3 normal,D3 plane)
        {
            var frame=new Frame(shape.transform);
            if(shape is SphereCollider s)
            {G.Check(s.radius>0&&Finite(s.radius),"Invalid sphere radius");return D3.Dot(normal,frame.World(new D3(s.center))-plane)-s.radius;}
            var box=(BoxCollider)shape;G.Check(box.size.x>0&&box.size.y>0&&box.size.z>0,"Invalid box size");double low=double.PositiveInfinity;
            for(int x=-1;x<=1;x+=2)for(int y=-1;y<=1;y+=2)for(int z=-1;z<=1;z+=2)
            {var p=new D3(box.center)+new D3(x*box.size.x*.5,y*box.size.y*.5,z*box.size.z*.5);low=Math.Min(low,D3.Dot(normal,frame.World(p)-plane));}return low;
        }
        public static double Gap(Collider pad,Collider shape)
        {var frame=new Frame(pad.transform);return Minimum(shape,frame.InwardNormal,frame.World(new D3(new Vector3(0,.031f,-.009f))));}
        public static bool Contains(Collider shape,D3 world)
        {
            var frame=new Frame(shape.transform);
            if(shape is SphereCollider s){return (world-frame.World(new D3(s.center))).Length2<=(double)s.radius*s.radius;}
            var b=(BoxCollider)shape;var p=frame.Local(world)-new D3(b.center);
            return Math.Abs(p.x)<=b.size.x*.5&&Math.Abs(p.y)<=b.size.y*.5&&Math.Abs(p.z)<=b.size.z*.5;
        }
        // Ericson closest-point barycentrics. They choose a point ON the
        // original triangle, never move target/plane or inset a normal.
        static void Closest(D3 p,D3 a,D3 b,D3 c,out double v,out double w)
        {
            var ab=b-a;var ac=c-a;var ap=p-a;double d1=D3.Dot(ab,ap),d2=D3.Dot(ac,ap);
            if(d1<=0&&d2<=0){v=w=0;return;}
            var bp=p-b;double d3=D3.Dot(ab,bp),d4=D3.Dot(ac,bp);
            if(d3>=0&&d4<=d3){v=1;w=0;return;}
            double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0){v=d1/(d1-d3);w=0;return;}
            var cp=p-c;double d5=D3.Dot(ab,cp),d6=D3.Dot(ac,cp);
            if(d6>=0&&d5<=d6){v=0;w=1;return;}
            double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0){v=0;w=d2/(d2-d6);return;}
            double va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0){w=(d4-d3)/(d4-d3+d5-d6);v=1-w;return;}
            double inv=1/(va+vb+vc);v=vb*inv;w=vc*inv;
        }
        static bool CheckWitness(Collider pad,Collider shape,List<Vector3[]> triangles,D3 local,out Vector3 witness)
        {
            witness=local.Float;if(!G.OnPad(witness,triangles))return false;
            var world=pad.transform.TransformPoint(witness);
            return Contains(shape,new D3(world))&&(shape.ClosestPoint(world)-world).sqrMagnitude==0;
        }
        public static bool Witness(Collider pad,Collider shape,List<Vector3[]> triangles,out Vector3 witness)
        {
            witness=Vector3.zero;var pf=new Frame(pad.transform);var sf=new Frame(shape.transform);
            foreach(var tri in triangles)
            {
                var a=new D3(tri[0]);var b=new D3(tri[1]);var c=new D3(tri[2]);
                if(shape is SphereCollider sphere)
                {
                    var center=sf.World(new D3(sphere.center));Closest(center,pf.World(a),pf.World(b),pf.World(c),out var v,out var w);
                    var local=a+(b-a)*v+(c-a)*w;
                    if(CheckWitness(pad,shape,triangles,local,out witness))return true;
                }
                else
                {
                    var box=(BoxCollider)shape;var polygon=new List<D3>{a,b,c};
                    for(int axis=0;axis<3;axis++)foreach(int sign in new[]{-1,1})
                    {
                        var output=new List<D3>();
                        for(int k=0;k<polygon.Count;k++)
                        {
                            var x=polygon[k];var y=polygon[(k+1)%polygon.Count];
                            double dx=box.size[axis]*.5-sign*(sf.Local(pf.World(x))[axis]-box.center[axis]);
                            double dy=box.size[axis]*.5-sign*(sf.Local(pf.World(y))[axis]-box.center[axis]);
                            if(dx>=0)output.Add(x);if((dx>=0)!=(dy>=0))output.Add(x+(y-x)*(dx/(dx-dy)));
                        }
                        polygon=output;
                    }
                    if(polygon.Count<3)continue;double area=0;var delta=new D3();
                    for(int k=0;k<polygon.Count;k++){var x=polygon[k];var y=polygon[(k+1)%polygon.Count];area+=x.x*y.y-x.y*y.x;delta+=x-polygon[0];}
                    if(area!=0&&CheckWitness(pad,shape,triangles,polygon[0]+delta/polygon.Count,out witness))return true;
                }
            }
            return false;
        }
    }
}
