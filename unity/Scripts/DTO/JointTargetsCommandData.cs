// 兼容用的整组六关节目标。正式轨迹执行会高频发送目标采样点；数组顺序必须
// 与 robot/get_info 返回的 ros_joint_names 一致。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class JointTargetsCommandData
    {
        public float[] positions_rad;
    }
}
