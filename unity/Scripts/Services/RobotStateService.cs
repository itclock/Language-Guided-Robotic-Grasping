// 返回 Unity 物理引擎测得的关节位置/速度，而不是控制器目标。ROS executor
// 依赖这些实际值判断最终收敛并更新 CommandedState。
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class RobotStateService : IUnityService
    {
        private readonly RobotJointProvider provider;

        public string ServiceName => "robot/get_joint_state";

        public RobotStateService(RobotJointProvider jointProvider)
        {
            provider = jointProvider;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
            {
                return ResponseMessage.Fail(request, "RobotJointProvider is null.");
            }

            try
            {
                JointStateData data = provider.GetJointState();
                string payloadJson = JsonUtility.ToJson(data);
                return ResponseMessage.Ok(request, payloadJson);
            }
            catch (Exception ex)
            {
                return ResponseMessage.Fail(request, ex.Message);
            }
        }
    }
}
