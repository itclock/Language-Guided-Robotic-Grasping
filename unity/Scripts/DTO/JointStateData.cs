// Unity 返回给 ROS 的实际六关节状态。位置/速度统一使用 SI 弧度制，
// 不把 ArticulationDrive 使用的角度单位泄露到 TCP 协议。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class JointStateData
    {
        public string[] joint_names;
        public float[] position_rad;
        public float[] velocity_rad_s;
        public string position_unit = "rad";
        public string velocity_unit = "rad/s";
    }
}
