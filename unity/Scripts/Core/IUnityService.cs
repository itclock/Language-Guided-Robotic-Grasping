// Unity 端所有“服务”的最小统一接口。
// TCP 层只负责收到一段 JSON；MessageRouter 根据 service 字段找到这里的实现，
// 再由具体服务把 payload_json 解析成业务 DTO。这样网络线程、协议层和机器人
// 控制逻辑不会互相耦合，新增服务时也不需要修改 TCP 收发代码。
using VLA.RobotPlatform.Protocol;

namespace VLA.RobotPlatform.Core
{
    public interface IUnityService
    {
        // 必须与 ROS/CROG 请求 envelope 中的 service 字符串完全一致。
        string ServiceName { get; }

        // Handle 在 Unity 主线程执行，因此可以安全访问 GameObject、Camera、
        // ArticulationBody 和 Physics；异常由上层转换成 success=false 响应。
        ResponseMessage Handle(RequestMessage request);
    }
}
