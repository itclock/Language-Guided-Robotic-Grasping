// 一次具名关节命令的数据结构。positions_rad 与 joint_names 按索引对应，
// command_id 用于跨网络追踪“最后执行的是哪条命令”。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class JointCommandData
    {
        public string[] joint_names;
        public float[] positions_rad;
        public long command_id;
    }
}
