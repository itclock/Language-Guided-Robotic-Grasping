// 整组六关节目标入口。ROS executor 已经负责时间插值，本服务只验证并把当前
// 采样点写入 Unity drive，不自行生成另一套轨迹。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    // V0.2兼容接口；新ROS驱动使用 robot/set_joint_command。
    public class RobotSetJointTargetsService : IUnityService
    {
        private readonly RobotJointController controller;
        private readonly ExecutionSceneProvider executionSceneProvider;
        public string ServiceName { get { return "robot/set_joint_targets"; } }
        public RobotSetJointTargetsService(RobotJointController c) : this(c, null) { }
        public RobotSetJointTargetsService(
            RobotJointController c,
            ExecutionSceneProvider executionScene)
        {
            controller = c;
            executionSceneProvider = executionScene;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (controller == null) return ResponseMessage.Fail(request, "RobotJointController is null.");
            try
            {
                JointCommandData command = JsonUtility.FromJson<JointCommandData>(request.payload_json);
                if (executionSceneProvider != null)
                    executionSceneProvider.RequireMotionPermitted();
                controller.ApplyJointCommand(command);
                return ResponseMessage.Ok(request, "{\"accepted\":true}");
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }
}
