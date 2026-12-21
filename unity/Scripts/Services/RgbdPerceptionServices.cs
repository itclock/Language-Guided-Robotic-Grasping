// Unity TCP envelope 与 RGB-D Provider 之间的薄适配层。业务计算始终在 Provider，
// 两个服务也因此与旧 capture_rgb/project_grasp 的缓存和语义完全隔离。
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class PerceptionCaptureRgbdService : IUnityService
    {
        private readonly RgbdCaptureProvider provider;
        public string ServiceName { get { return "perception/capture_rgbd"; } }

        public PerceptionCaptureRgbdService(RgbdCaptureProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "RgbdCaptureProvider is null.");
            try
            {
                CaptureRgbdRequestData data = string.IsNullOrEmpty(request.payload_json)
                    ? new CaptureRgbdRequestData()
                    : JsonUtility.FromJson<CaptureRgbdRequestData>(request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.CaptureRgbd(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class PerceptionValidateFrameService : IUnityService
    {
        private readonly RgbdCaptureProvider provider;
        public string ServiceName { get { return "perception/validate_frame"; } }

        public PerceptionValidateFrameService(RgbdCaptureProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "RgbdCaptureProvider is null.");
            try
            {
                ValidateRgbdFrameRequestData data =
                    JsonUtility.FromJson<ValidateRgbdFrameRequestData>(request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.ValidateFrame(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class PerceptionBeginSceneLeaseService : IUnityService
    {
        private readonly RgbdCaptureProvider provider;
        public string ServiceName { get { return "perception/begin_scene_lease"; } }

        public PerceptionBeginSceneLeaseService(RgbdCaptureProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "RgbdCaptureProvider is null.");
            try
            {
                BeginSceneLeaseRequestData data =
                    JsonUtility.FromJson<BeginSceneLeaseRequestData>(request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.BeginSceneLease(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }

    public class PerceptionValidateSceneLeaseService : IUnityService
    {
        private readonly RgbdCaptureProvider provider;
        public string ServiceName { get { return "perception/validate_scene_lease"; } }

        public PerceptionValidateSceneLeaseService(RgbdCaptureProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "RgbdCaptureProvider is null.");
            try
            {
                ValidateSceneLeaseRequestData data =
                    JsonUtility.FromJson<ValidateSceneLeaseRequestData>(request.payload_json);
                return ResponseMessage.Ok(
                    request,
                    JsonUtility.ToJson(provider.ValidateSceneLease(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }
}
