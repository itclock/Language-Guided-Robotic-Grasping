// 抓取集成服务的“薄适配层”。每个类只负责三件事：把 payload_json 解析为 DTO、
// 调用 Provider/Controller、把结果包装为统一 ResponseMessage。几何计算、物理控制
// 和状态缓存都留在各自模块中，避免网络协议代码掺入业务细节。
using System;
using UnityEngine;
using VLA.RobotPlatform.Controllers;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class PerceptionCaptureService : IUnityService
    {
        private readonly PerceptionCaptureProvider provider;
        public string ServiceName { get { return "perception/capture_rgb"; } }
        public PerceptionCaptureService(PerceptionCaptureProvider value) { provider = value; }
        public ResponseMessage Handle(RequestMessage request)
        {
            // 空 payload 使用默认 640×480/quality 90；显式请求仍由 Provider 限幅。
            if (provider == null) return ResponseMessage.Fail(request, "PerceptionCaptureProvider is null.");
            try
            {
                CaptureRgbRequestData data = string.IsNullOrEmpty(request.payload_json)
                    ? new CaptureRgbRequestData() : JsonUtility.FromJson<CaptureRgbRequestData>(request.payload_json);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(provider.CaptureRgb(data)));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }

    public class PerceptionProjectGraspService : IUnityService
    {
        private readonly PerceptionCaptureProvider provider;
        public string ServiceName { get { return "perception/project_grasp"; } }
        public PerceptionProjectGraspService(PerceptionCaptureProvider value) { provider = value; }
        public ResponseMessage Handle(RequestMessage request)
        {
            // valid=false 转成协议层 success=false，使 ROS 不会把失败投影继续送入规划器。
            if (provider == null) return ResponseMessage.Fail(request, "PerceptionCaptureProvider is null.");
            try
            {
                ProjectGraspRequestData data = JsonUtility.FromJson<ProjectGraspRequestData>(request.payload_json);
                ProjectGraspResponseData response = provider.ProjectGrasp(data);
                if (!response.valid) return ResponseMessage.Fail(request, response.message);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(response));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }

    public class GripperSetPositionService : IUnityService
    {
        private readonly RobotGripperController controller;
        private readonly ExecutionSceneProvider executionSceneProvider;
        public string ServiceName { get { return "gripper/set_position"; } }
        public GripperSetPositionService(RobotGripperController value) : this(value, null) { }
        public GripperSetPositionService(
            RobotGripperController value,
            ExecutionSceneProvider executionScene)
        {
            controller = value;
            executionSceneProvider = executionScene;
            if (controller != null && executionSceneProvider != null)
                controller.AttachmentValidator = executionSceneProvider.ValidateBeforeAttachment;
        }
        public ResponseMessage Handle(RequestMessage request)
        {
            // 命令后立即返回状态快照；真正的闭合/附着是物理过程，调用方还需要
            // 轮询 gripper/get_status 等待 moving=false 和 attached=true。
            if (controller == null) return ResponseMessage.Fail(request, "RobotGripperController is null.");
            try
            {
                GripperPositionRequestData data = JsonUtility.FromJson<GripperPositionRequestData>(request.payload_json);
                if (executionSceneProvider != null)
                    executionSceneProvider.RequireMotionPermitted();
                controller.SetPosition(
                    data.position,
                    data.command_id,
                    data.attach_target,
                    data.expected_object_handle);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(controller.GetStatus()));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }

    public class GripperStatusService : IUnityService
    {
        private readonly RobotGripperController controller;
        public string ServiceName { get { return "gripper/get_status"; } }
        public GripperStatusService(RobotGripperController value) { controller = value; }
        public ResponseMessage Handle(RequestMessage request)
        {
            if (controller == null) return ResponseMessage.Fail(request, "RobotGripperController is null.");
            try { return ResponseMessage.Ok(request, JsonUtility.ToJson(controller.GetStatus())); }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }

}
