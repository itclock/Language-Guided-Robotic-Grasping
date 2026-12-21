// Thin TCP-to-provider adapter. All Physics work stays in the provider and is
// invoked by UnityRobotServer on Unity's main thread.
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class PerceptionCaptureSceneOccupancyService : IUnityService
    {
        private readonly SceneOccupancyProvider provider;
        public string ServiceName { get { return SceneOccupancyProvider.ServiceName; } }

        public PerceptionCaptureSceneOccupancyService(SceneOccupancyProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "SceneOccupancyProvider is null.");
            try
            {
                CaptureSceneOccupancyRequestData data =
                    JsonUtility.FromJson<CaptureSceneOccupancyRequestData>(
                        request.payload_json);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(provider.Capture(data)));
            }
            catch (Exception exception)
            {
                return ResponseMessage.Fail(request, exception.Message);
            }
        }
    }
}
