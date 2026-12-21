using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Controllers
{
    // The previously exercised own-weight policy, bound to the ACTUAL 13-body
    // scene instead of a minimal rig. It owns jointForce only; it never changes
    // six-axis coordinates, offsets, inertia, gravity or regulation settings.
    // Other body AddForce/AddTorque loads are not estimated or cancelled.
    [DefaultExecutionOrder(-2000)]
    public sealed class WsgOwnWeightFeedforward:MonoBehaviour
    {
        ArticulationBody root;
        ArticulationBody[] bodies,axes;
        ArticulationBody[][] descendants;
        Transform[] parents;
        float[] masses;
        Vector3 gravity;
        readonly List<float> native=new List<float>();
        readonly List<int> starts=new List<int>();
        bool subscribed;
        public bool Faulted {get;private set;}
        public string Error {get;private set;}="";
        public int Samples {get;private set;}
        public float MaximumResidual {get;private set;}
        public float[] Feed {get;private set;}
        void Start()
        {
            try
            {
                var provider=GetComponent<RobotJointProvider>();
                WsgJointPair.Need(provider!=null&&provider.EnsureReady(),"WSG_ACTUAL_ARM_PROVIDER_REQUIRED");
                bodies=GetComponentsInChildren<ArticulationBody>(true);root=bodies.Single(value=>value.isRoot);
                axes=provider.Joints.Concat(bodies.Where(value=>value.jointType==ArticulationJointType.PrismaticJoint)).ToArray();
                WsgJointPair.Need(bodies.Length==13&&axes.Length==8&&axes.Distinct().Count()==8&&axes.All(value=>value.dofCount==1),
                    "WSG_ACTUAL_13_BODY_EIGHT_AXIS_WEIGHT_MODEL_REQUIRED");
                descendants=axes.Select(value=>value.GetComponentsInChildren<ArticulationBody>(true)).ToArray();
                parents=bodies.Select(value=>value.transform.parent).ToArray();masses=bodies.Select(value=>value.mass).ToArray();
                gravity=Physics.gravity;Feed=new float[8];WsgPostPhysics.Add(Apply,After);subscribed=true;
            }
            catch(Exception error){Fail(error.Message);}
        }
        void Apply()
        {
            if(Faulted)return;
            try
            {
                WsgJointPair.Need(Physics.gravity==gravity&&bodies.All(value=>value!=null),"WSG_WEIGHT_MODEL_CHANGED");
                for(int i=0;i<bodies.Length;i++)WsgJointPair.Need(bodies[i].mass==masses[i]&&bodies[i].transform.parent==parents[i],"WSG_WEIGHT_MASS_OR_PARENT_CHANGED");
                native.Clear();starts.Clear();
                WsgJointPair.Need(root.GetJointGravityForces(native)==8&&root.GetDofStartIndices(starts)==8&&starts.Count==13,
                    "WSG_ACTUAL_GRAVITY_DOF_MAPPING_CHANGED");
                var values=new float[8];
                for(int i=0;i<8;i++)
                {
                    var joint=axes[i];var axis=joint.transform.TransformDirection(joint.anchorRotation*Vector3.right).normalized;
                    var pivot=joint.transform.TransformPoint(joint.anchorPosition);double analytic=0;
                    foreach(var body in descendants[i])if(body.useGravity)
                        analytic-=joint.jointType==ArticulationJointType.PrismaticJoint?body.mass*Vector3.Dot(gravity,axis):
                            Vector3.Dot(Vector3.Cross(body.worldCenterOfMass-pivot,body.mass*gravity),axis);
                    values[i]=native[starts[joint.index]];
                    WsgJointPair.Need(WsgJointPair.Finite(values[i])&&Math.Abs(values[i]-analytic)<.0001&&
                        Math.Abs(values[i])<(i<6?54:80),"WSG_NATIVE_ANALYTIC_OWN_WEIGHT_MISMATCH_AXIS_"+i);
                    MaximumResidual=Mathf.Max(MaximumResidual,(float)Math.Abs(values[i]-analytic));
                    if(i<6)WsgJointPair.Need(joint.xDrive.forceLimit==50000,"WSG_ORIGINAL_ARM_DRIVE_LIMIT_CHANGED");
                }
                // Validate all eight before applying the first feed value.
                for(int i=0;i<8;i++)
                {
                    if(i>=6){var drive=axes[i].xDrive;drive.forceLimit=80-Mathf.Abs(values[i]);axes[i].xDrive=drive;}
                    axes[i].jointForce=new ArticulationReducedSpace(values[i]);
                }
                Feed=values;Samples++;
            }
            catch(Exception error){Fail(error.Message);}
        }
        void After(){}
        void Fail(string reason)
        {
            // Actual stop first. Error reporting/model diagnosis cannot block it.
            try{GetComponent<RobotJointController>()?.StopAndHold();}catch(Exception stop){reason+="; arm_stop="+stop.Message;}
            try{FindObjectOfType<RobotGripperController>()?.StopAndHold();}catch(Exception stop){reason+="; jaw_stop="+stop.Message;}
            Faulted=true;Error=reason;GetComponent<RobotStatusProvider>()?.SetError("OWN_WEIGHT_MODEL_INVALID",reason);
            Debug.LogWarning("WSG_OWN_WEIGHT_REJECTED: "+reason);
        }
        void OnDisable()
        {
            if(subscribed){WsgPostPhysics.Remove(After);subscribed=false;}
            if(axes!=null)foreach(var axis in axes)if(axis!=null&&axis.dofCount==1)axis.jointForce=new ArticulationReducedSpace(0);
        }
    }
}
