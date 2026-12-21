using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace WsgTargetSurfaces
{
    // Authoring utility only: four clipped sets of original outer triangles.
    // MeshCollider.convex cooks/ closes each point hull. These open inputs
    // must never be reused as a closed visible solid or as contact planes.
    public static class ConvexVisualPartition
    {
        static string Key(Vector3 p)=>Math.Round((double)p.x/1e-6)+","+Math.Round((double)p.y/1e-6)+","+Math.Round((double)p.z/1e-6);
        static List<Vector3> Clip(List<Vector3> input,int axis,int sign)
        {
            var output=new List<Vector3>();
            for(int i=0;i<input.Count;i++)
            {
                var a=input[i];var b=input[(i+1)%input.Count];double da=sign*(double)a[axis],db=sign*(double)b[axis];
                if(da>=0)output.Add(a);
                if((da>=0)!=(db>=0)){var p=a+(b-a)*(float)(da/(da-db));p[axis]=0;output.Add(p);}
            }
            return output;
        }
        public static Mesh[] QuarterXZ(Mesh source)
        {
            SurfaceRules.Need(source!=null&&source.isReadable,"PARTITION_READABLE_SOURCE_REQUIRED");
            var v=source.vertices;var indices=source.triangles;var output=new List<Mesh>();
            try
            {
                foreach(int sx in new[]{-1,1})foreach(int sz in new[]{-1,1})
                {
                    var triangles=new List<Vector3[]>();
                    for(int i=0;i<indices.Length;i+=3)
                    {
                        triangles.Add(new[]{v[indices[i]],v[indices[i+1]],v[indices[i+2]]});
                    }
                    foreach(var cut in new[]{new[]{0,sx},new[]{2,sz}})
                    {
                        var clipped=new List<Vector3[]>();
                        foreach(var t in triangles)
                        {
                            var polygon=Clip(t.ToList(),cut[0],cut[1]);
                            for(int k=1;k+1<polygon.Count;k++)
                            {
                                var tri=new[]{polygon[0],polygon[k],polygon[k+1]};
                                if(tri.Select(Key).Distinct().Count()==3&&Vector3.Cross(tri[1]-tri[0],tri[2]-tri[0]).sqrMagnitude>1e-20f)clipped.Add(tri);
                            }
                        }
                        triangles=clipped;
                    }
                    var mesh=new Mesh{name="convex_visible_quarter"};mesh.vertices=triangles.SelectMany(t=>t).ToArray();mesh.triangles=Enumerable.Range(0,triangles.Count*3).ToArray();mesh.RecalculateBounds();output.Add(mesh);
                }
                return output.ToArray();
            }
            catch{foreach(var mesh in output)UnityEngine.Object.DestroyImmediate(mesh);throw;}
        }
    }
}
