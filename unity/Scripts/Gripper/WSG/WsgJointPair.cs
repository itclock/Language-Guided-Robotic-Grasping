using System;
using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // Exactly two independent prismatic readouts. No radian conversion, mimic,
    // jointPosition writes, normalized-position-as-measurement or default zero.
    public sealed class WsgJointPair
    {
        public const float TravelM = .055f;
        public readonly ArticulationBody Left, Right;

        public WsgJointPair(ArticulationBody left, ArticulationBody right)
        {
            Need(left != null && right != null && left != right, "WSG_TWO_DISTINCT_JOINTS_REQUIRED");
            Left = left; Right = right;
            Validate();
        }

        public static void Need(bool condition, string reason)
        { if (!condition) throw new InvalidOperationException(reason); }

        public static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
        public static float Metres(float value)
        {
            Need(Finite(value) && value >= 0f && value <= TravelM, "WSG_TRAVEL_OUTSIDE_SOURCE_LIMITS");
            return value;
        }

        static void ValidateJoint(ArticulationBody joint)
        {
            Need(joint != null && joint.gameObject.activeInHierarchy && joint.enabled,
                 "WSG_JOINT_UNAVAILABLE");
            Need(joint.jointType == ArticulationJointType.PrismaticJoint && joint.dofCount == 1 &&
                 joint.linearLockX == ArticulationDofLock.LimitedMotion &&
                 joint.linearLockY == ArticulationDofLock.LockedMotion &&
                 joint.linearLockZ == ArticulationDofLock.LockedMotion,
                 "WSG_INDEPENDENT_PRISMATIC_DOF_REQUIRED");
            var drive = joint.xDrive;
            Need(drive.lowerLimit == 0f && drive.upperLimit == TravelM,
                 "WSG_SOURCE_TRAVEL_LIMITS_CHANGED");
        }

        public void Validate() { ValidateJoint(Left); ValidateJoint(Right); }
        public void Read(out float leftM, out float rightM)
        {
            Validate();
            float left = Metres(Left.jointPosition[0]);
            float right = Metres(Right.jointPosition[0]);
            leftM = left; rightM = right;
        }

        public void WriteTargets(float leftM, float rightM)
        {
            // Validate BOTH coordinates and bindings before the first mutation.
            Metres(leftM); Metres(rightM); Validate();
            var left = Left.xDrive; var right = Right.xDrive;
            left.target = leftM; right.target = rightM;
            left.targetVelocity = right.targetVelocity = 0f;
            Left.xDrive = left; Right.xDrive = right;
            Left.WakeUp(); Right.WakeUp();
        }

        public void HoldMeasured()
        { Read(out var left, out var right); WriteTargets(left, right); }

        static string StopOne(ArticulationBody joint)
        {
            try
            {
                // Stop must NOT wait for target geometry, contact permission,
                // or the other jaw's validity. Do not clip an invalid readout.
                Need(joint != null && joint.dofCount == 1, "WSG_STOP_JOINT_UNAVAILABLE");
                float measured = joint.jointPosition[0];
                Need(Finite(measured), "WSG_STOP_NONFINITE_MEASUREMENT");
                var drive = joint.xDrive; drive.target = measured; drive.targetVelocity = 0f;
                joint.xDrive = drive; joint.WakeUp();
                return "";
            }
            catch (Exception error) { return error.Message + ";"; }
        }

        public string StopBestEffort()
        { return StopOne(Left) + StopOne(Right); }
    }
}
