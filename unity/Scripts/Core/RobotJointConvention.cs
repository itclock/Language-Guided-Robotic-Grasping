// ROS 与 Unity 关节坐标的唯一转换入口。
// 任何控制器、状态发布器或服务都不应在别处重复“补一个角度”；否则读写方向
// 很容易各补一次或漏补一次。这里保持纯函数，便于从数值上单独核对。
using UnityEngine;

namespace VLA.RobotPlatform.Core
{
    // Unity 导入的 URDF 与 ROS ur_description 描述的是同一台 UR3，但
    // shoulder_lift_joint 的零位定义相差 π/2。通过多组关节样本的 FK 对照得到：
    // q_unity = q_ros + π/2；其余五个关节的零位完全相同。
    public static class RobotJointConvention
    {
        public static float RosToUnityOffsetRad(string rosJointName)
        {
            return rosJointName == "shoulder_lift_joint" ? 0.5f * Mathf.PI : 0f;
        }

        public static float RosToUnityPositionRad(string rosJointName, float rosPositionRad)
        {
            return rosPositionRad + RosToUnityOffsetRad(rosJointName);
        }

        public static float UnityToRosPositionRad(string rosJointName, float unityPositionRad)
        {
            return unityPositionRad - RosToUnityOffsetRad(rosJointName);
        }
    }
}
