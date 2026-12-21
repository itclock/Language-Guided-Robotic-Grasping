using System;
using System.Linq;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    [Serializable] public sealed class WsgStaticToolObservation
    {
        public string profile_id=WsgToolAxisEvidence.ProfileId;
        public float maximum_axis_error,maximum_visible_pad_center_error_m,nominal_center_error_m;
        public Vector3 measured_center_tool0_flu_m;
        public bool native_observation;
    }
    // Static ROBOT geometry only. No object/scene lookup, model result or
    // motion. This profile is distinct from the current-session dynamic FK
    // calibration, which the existing ROS execution gate still requires.
    public static class WsgToolAxisEvidence
    {
        public const string ProfileId="wsg_50_110_tool0_axes_v1";
        public const string Status="editor_evidence_required_for_execution";
        const float RegistrationM=.000002f,AxisAgreement=.00002f;
        static Vector3 Flu(Vector3 value)=>new Vector3(value.z,-value.x,value.y);
        static void Need(bool value,string why)=>WsgJointPair.Need(value,why);
        public static WsgStaticToolObservation Inspect(Transform root,Transform tool,BoxCollider left,BoxCollider right)
        {
            Need(Application.isPlaying,"WSG_NATIVE_TOOL_INSPECTION_REQUIRES_PLAY");
            return InspectFrames(root,tool,left,right,true);
        }
        public static WsgStaticToolObservation InspectAuthored(Transform root,Transform tool,BoxCollider left,BoxCollider right)
        {
            Need(!Application.isPlaying,"WSG_AUTHORED_TOOL_INSPECTION_REQUIRES_EDIT_MODE");
            return InspectFrames(root,tool,left,right,false);
        }
        static WsgStaticToolObservation InspectFrames(Transform root,Transform tool,BoxCollider left,BoxCollider right,bool native)
        {
            Need(root!=null&&tool!=null&&left!=null&&right!=null&&left!=right&&tool.IsChildOf(root),"WSG_STATIC_TOOL_BINDINGS_REQUIRED");
            var result=new WsgStaticToolObservation{native_observation=native};var centers=new Vector3[2];var pads=new[]{left,right};
            for(int side=0;side<2;side++)
            {
                var pad=pads[side];Need(pad.transform.IsChildOf(root)&&pad.enabled&&!pad.isTrigger&&
                    Vector3.Distance(pad.transform.lossyScale,Vector3.one)<=.0001f,"WSG_STATIC_PAD_FRAME_REQUIRED");
                var owner=pad.GetComponentInParent<ArticulationBody>();
                Need(owner!=null&&owner.jointType==ArticulationJointType.PrismaticJoint&&(!native||owner.dofCount==1),"WSG_STATIC_SLIDER_REQUIRED");
                var filter=pad.GetComponent<MeshFilter>();Need(filter!=null&&filter.sharedMesh!=null&&filter.sharedMesh.isReadable,"WSG_STATIC_VISIBLE_PAD_REQUIRED");
                var mesh=filter.sharedMesh;var v=mesh.vertices;var index=mesh.triangles;
                var front=Enumerable.Range(0,index.Length/3).Where(t=>Enumerable.Range(0,3).All(n=>v[index[t*3+n]].z==-.009f)).ToArray();
                var points=front.SelectMany(t=>Enumerable.Range(0,3).Select(n=>v[index[t*3+n]])).Distinct().ToArray();
                Need(front.Length==2&&points.Length==4,"WSG_STATIC_TWO_FINITE_INNER_TRIANGLES_REQUIRED");
                var visible=points.Aggregate(Vector3.zero,(a,b)=>a+b)/points.Length;
                var physical=pad.center-Vector3.forward*pad.size.z*.5f;
                float centerError=Vector3.Distance(pad.transform.TransformPoint(visible),pad.transform.TransformPoint(physical));
                Need(centerError<=RegistrationM&&Mathf.Abs(pad.size.y*.5f-.009991001337766647f)<=RegistrationM,
                    "WSG_STATIC_VISIBLE_PAD_REGISTRATION_CHANGED");
                Need(points.All(p=>Mathf.Abs(Mathf.Abs(p.x-pad.center.x)-pad.size.x*.5f)<=RegistrationM&&
                    Mathf.Abs(Mathf.Abs(p.y-pad.center.y)-pad.size.y*.5f)<=RegistrationM),"WSG_STATIC_FINITE_PAD_EXTENT_CHANGED");
                var approach=Flu(tool.InverseTransformDirection(pad.transform.up).normalized);
                var closing=Flu(tool.InverseTransformDirection(pad.transform.forward).normalized);
                var binormal=Flu(tool.InverseTransformDirection(pad.transform.right).normalized);
                float error=Mathf.Max(Vector3.Distance(approach,Vector3.forward),
                    Mathf.Min(Vector3.Distance(closing,Vector3.right),Vector3.Distance(closing,-Vector3.right)),
                    Mathf.Min(Vector3.Distance(binormal,Vector3.up),Vector3.Distance(binormal,-Vector3.up)));
                Need(error<=AxisAgreement,"WSG_STATIC_TOOL_AXES_CHANGED");
                result.maximum_axis_error=Mathf.Max(result.maximum_axis_error,error);
                result.maximum_visible_pad_center_error_m=Mathf.Max(result.maximum_visible_pad_center_error_m,centerError);
                centers[side]=pad.transform.TransformPoint(visible);
            }
            result.measured_center_tool0_flu_m=Flu(tool.InverseTransformPoint((centers[0]+centers[1])*.5f));
            var leftBody=left.GetComponentInParent<ArticulationBody>();var rightBody=right.GetComponentInParent<ArticulationBody>();
            float l=native?leftBody.jointPosition[0]:leftBody.xDrive.target,r=native?rightBody.jointPosition[0]:rightBody.xDrive.target;
            var expected=new Vector3((r-l)*.5f,0,.144382999382f);
            result.nominal_center_error_m=Vector3.Distance(result.measured_center_tool0_flu_m,expected);
            Need(result.nominal_center_error_m<=RegistrationM,"WSG_STATIC_TOOL_CENTER_PROFILE_CHANGED");
            return result;
        }
    }
}
