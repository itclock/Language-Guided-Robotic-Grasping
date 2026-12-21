// 服务注册表。使用服务名作为唯一键，并在注册阶段拒绝空名称和重复名称。
// 把错误尽早暴露在 Unity 启动日志中，比运行到第一次抓取请求时才发现更安全。
using System;
using System.Collections.Generic;

namespace VLA.RobotPlatform.Core
{
    public class ServiceRegistry
    {
        private readonly Dictionary<string, IUnityService> services =
            new Dictionary<string, IUnityService>();

        public void Register(IUnityService service)
        {
            if (service == null)
            {
                throw new ArgumentNullException(nameof(service));
            }

            if (string.IsNullOrEmpty(service.ServiceName))
            {
                throw new ArgumentException("ServiceName cannot be empty.");
            }

            if (services.ContainsKey(service.ServiceName))
            {
                throw new InvalidOperationException(
                    "Service already registered: " + service.ServiceName
                );
            }

            services.Add(service.ServiceName, service);
        }

        public bool TryGetService(string serviceName, out IUnityService service)
        {
            return services.TryGetValue(serviceName, out service);
        }
    }
}
