// robot/home 服务适配器：将 command_id 交给手臂控制器并返回接受结果。
// Home 是 ROS 关节约定下的 neutral，不是把 Unity 原始 drive 全部写成 0°。
using System;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class RobotHomeService : IUnityService
    {
        private readonly RobotJointController controller;
        private readonly ExecutionSceneProvider executionSceneProvider;

        public string ServiceName => "robot/home";

        public RobotHomeService(RobotJointController robotController)
            : this(robotController, null) { }

        public RobotHomeService(
            RobotJointController robotController,
            ExecutionSceneProvider executionScene)
        {
            controller = robotController;
            executionSceneProvider = executionScene;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (controller == null)
            {
                return ResponseMessage.Fail(request, "RobotJointController is null.");
            }

            try
            {
                // Home changes the same articulation drives as streamed joint
                // commands.  It must therefore obey an armed VLG execution
                // monitor as well.  With no armed monitor this call is a no-op,
                // preserving the historical CROG and diagnostic behaviour.
                if (executionSceneProvider != null)
                    executionSceneProvider.RequireMotionPermitted();
                controller.Home();
                return ResponseMessage.Ok(request, "{\"accepted\":true}");
            }
            catch (Exception ex)
            {
                return ResponseMessage.Fail(request, ex.Message);
            }
        }
    }
}
