using System;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Created only AFTER an explicit stop has stopped/revoked/disposed the old
    // command. Never used as contact evidence or permission to resume a plan.
    // The sticky scene monitor still requires its authenticated End operation.
    public sealed class WsgStoppedFaultObservation
    {
        double previousWall=-1,previousFixed=-1,quietWall=-1,quietFixed=-1;
        float previousLeft,previousRight,quietLeft,quietRight;
        public float LeftM {get;private set;}
        public float RightM {get;private set;}
        public double QuietWall=>quietWall;
        public double QuietFixed=>quietFixed;
        public bool Observe(WsgJointPair pair)
        {
            pair.Read(out var left,out var right);
            double wall=Time.realtimeSinceStartupAsDouble,fixedTime=Time.fixedTimeAsDouble;
            WsgJointPair.Need(Time.fixedDeltaTime==.005f&&
                (previousWall<0||wall>=previousWall&&wall-previousWall<=.25)&&
                (previousFixed<0||fixedTime>previousFixed),"WSG_STOP_RECOVERY_FRESH_NATIVE_SAMPLE_REQUIRED");
            bool quiet=previousWall>=0&&Mathf.Abs(left-previousLeft)/.005f<=.0001f&&
                Mathf.Abs(right-previousRight)/.005f<=.0001f;
            if(quietWall>=0&&(Mathf.Abs(left-quietLeft)>.00002f||Mathf.Abs(right-quietRight)>.00002f))quiet=false;
            if(!quiet){quietWall=quietFixed=-1;}
            else if(quietWall<0){quietWall=wall;quietFixed=fixedTime;quietLeft=left;quietRight=right;}
            previousWall=wall;previousFixed=fixedTime;previousLeft=LeftM=left;previousRight=RightM=right;
            return quietWall>=0&&wall-quietWall>=.4&&fixedTime-quietFixed>=.4;
        }
    }
}
