// 机器人总体状态快照。moving 表示物理关节仍在变化，不等同于“刚收到命令”；
// last_command_id 则让 ROS 判断状态是否已经追上指定轨迹命令。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class RobotStatusData
    {
        public bool ready;
        public bool moving;
        public bool error;
        public string error_code = "";
        public string error_message = "";
        public long last_command_id;
    }
}
