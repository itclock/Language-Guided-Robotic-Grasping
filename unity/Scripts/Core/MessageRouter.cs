// 业务请求路由器：负责“找到服务、隔离异常、生成失败响应”。
// 它不直接操作 Socket，也不理解具体业务 payload；这两个边界分别属于
// TcpRobotServer 和各个 IUnityService 实现。
using System;
using VLA.RobotPlatform.Protocol;

namespace VLA.RobotPlatform.Core
{
    public class MessageRouter
    {
        private readonly ServiceRegistry registry;

        public MessageRouter(ServiceRegistry serviceRegistry)
        {
            if (serviceRegistry == null)
            {
                throw new ArgumentNullException(nameof(serviceRegistry));
            }

            registry = serviceRegistry;
        }

        public ResponseMessage Route(RequestMessage request)
        {
            // 请求对象为空时仍返回格式完整的失败 envelope，避免网络对端一直等超时。
            if (request == null)
            {
                return ResponseMessage.Fail(null, "Request is null.");
            }

            IUnityService service;

            if (!registry.TryGetService(request.service, out service))
            {
                return ResponseMessage.Fail(
                    request,
                    "Unknown service: " + request.service
                );
            }

            // 服务异常不能冲出 Unity 的 Update；否则一次坏请求可能中断后续主线程处理。
            try
            {
                return service.Handle(request);
            }
            catch (Exception ex)
            {
                return ResponseMessage.Fail(
                    request,
                    "Service exception: " + ex.Message
                );
            }
        }
    }
}
