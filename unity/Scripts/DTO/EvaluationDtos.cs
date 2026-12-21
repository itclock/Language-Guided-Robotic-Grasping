// 实验评分专用 DTO。
//
// evaluation/* 与 robot/perception/gripper 控制命名空间刻意分离。begin 只返回随机
// trial_id，不返回初始 Transform；score 只能在动作序列结束后由编排器调用，且只返回
// 最小评分指标。任何规划函数都不接收这些 DTO。
using System;

namespace VLA.RobotPlatform.DTO
{
    [Serializable]
    public class BeginEvaluationTrialRequestData
    {
        // 句柄来自 CROG rank-1 的 project_grasp 结果，不是人工目标名称。
        public string object_handle;
    }

    [Serializable]
    public class BeginEvaluationTrialResponseData
    {
        public bool accepted;
        public string trial_id;
        public string message;
    }

    [Serializable]
    public class ScoreEvaluationTrialRequestData
    {
        public string trial_id;
    }

    [Serializable]
    public class ScoreEvaluationTrialResponseData
    {
        public bool valid;
        public string trial_id;
        public bool object_attached;
        public string attached_object_handle;
        public float object_lift_m;
        public float elapsed_sec;
        public string message;
    }
}
