// 具名关节命令兼容入口。正式轨迹通常使用 set_joint_targets，但此服务便于
// 小步诊断和保留早期接口兼容性。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class RobotSetJointCommandService : IUnityService
    {
        private readonly RobotJointController controller;
        private readonly ExecutionSceneProvider executionSceneProvider;
        public string ServiceName { get { return "robot/set_joint_command"; } }
        public RobotSetJointCommandService(RobotJointController c) : this(c, null) { }
        public RobotSetJointCommandService(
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
