// 返回 ready/moving/error/last_command_id 总体状态；它是执行前安全检查和执行后
// 验收的轻量入口。
using System;
using UnityEngine;
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.Protocol;
using VLA.RobotPlatform.Providers;

namespace VLA.RobotPlatform.Services
{
    public class RobotStatusService : IUnityService
    {
        private readonly RobotStatusProvider provider;
        public string ServiceName { get { return "robot/get_status"; } }
        public RobotStatusService(RobotStatusProvider p) { provider = p; }

        public ResponseMessage Handle(RequestMessage request)
        {
            if (provider == null) return ResponseMessage.Fail(request, "RobotStatusProvider is null.");
            try
            {
                return ResponseMessage.Ok(request, JsonUtility.ToJson(provider.GetStatus()));
            }
            catch (Exception ex) { return ResponseMessage.Fail(request, ex.Message); }
        }
    }
}
