// Thin protocol adapter for the read-only runtime tool0 calibration sample.
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.DTO;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class Tool0CalibrationSampleService : IUnityService
    {
        private readonly Tool0CalibrationProvider provider;
        public string ServiceName { get { return Tool0CalibrationProvider.ServiceName; } }

        public Tool0CalibrationSampleService(Tool0CalibrationProvider value)
        {
            provider = value;
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null)
                return ResponseMessage.Fail(request, "Tool0CalibrationProvider is null.");
            try
            {
                Tool0CalibrationSampleRequestData data =
                    JsonUtility.FromJson<Tool0CalibrationSampleRequestData>(request.payload_json);
                return ResponseMessage.Ok(request, JsonUtility.ToJson(provider.Capture(data)));
            }
            catch (Exception ex)
            {
                return ResponseMessage.Fail(request, ex.Message);
            }
        }
    }
}
