// 最小连通性服务：只验证 TCP、分帧、JSON、路由和响应配对，不访问机器人。
using VLA.RobotPlatform.Core;
using VLA.RobotPlatform.Protocol;

namespace VLA.RobotPlatform.Services
{
    public class PingService : IUnityService
    {
        public string ServiceName
        {
            get { return "system/ping"; }
        }

        public ResponseMessage Handle(RequestMessage request)
        {
            const string payload = "{\"message\":\"pong\"}";
            return ResponseMessage.Ok(request, payload);
        }
    }
}
