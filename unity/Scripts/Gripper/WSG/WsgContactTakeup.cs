using UnityEngine;
using WsgTargetSurfaces;

namespace VLA.RobotPlatform.Controllers
{
    // A real bounded actuator target, NOT an epsilon added to a measured gap.
    // After the strict 20-step permit, discard the arbitrary loaded drive bias
    // and retain <=4um inward take-up. The next native step is still checked by
    // the unchanged zero-positive-gap / 0.8mm gate. No q/target pose is written.
    public static class WsgContactTakeup
    {
        public const float MaximumTakeupM=.000004f;
        static float Goal(float measured,double physical,double visible)
        {
            WsgJointPair.Need(SurfaceRules.Allowed(physical)&&SurfaceRules.Allowed(visible),"WSG_REAL_CONTACT_REQUIRED_FOR_TAKEUP");
            float margin=(float)(SurfaceRules.MaximumPenetrationM+System.Math.Min(physical,visible));
            float step=Mathf.Min(MaximumTakeupM,WsgGripperController.ClosureSpeedMPerSec*Time.fixedDeltaTime,
                Mathf.Max(0,margin),measured);
            return measured-step;
        }
        public static void Apply(WsgJointPair pair,CompoundProof current)
        {
            WsgJointPair.Need(pair!=null&&current!=null,"WSG_CURRENT_BILATERAL_PROOF_REQUIRED_FOR_TAKEUP");
            pair.Read(out var left,out var right);
            pair.WriteTargets(Goal(left,current.left_gap,current.left_visible_gap),
                Goal(right,current.right_gap,current.right_visible_gap));
        }
    }
}
