// 运行期匿名物体句柄注册表。
//
// 机器人控制链需要在“投影、计划过期检查、夹爪附着、抬升验收”之间确认它们
// 指向同一个物理物体，但不能看到 Unity GameObject 名称、Tag 或人工目标标签。
// 本类把 GameObject 映射为仅在本次 Play 会话有效的随机句柄。句柄只表达对象一致性，
// 不包含类别、颜色、场景路径或实验 Ground Truth，也不提供枚举全部对象的接口。
using System;
using System.Collections.Generic;
using UnityEngine;

namespace VLA.RobotPlatform.Core
{
    public static class SceneObjectHandleRegistry
    {
        private static readonly Dictionary<int, string> HandlesByInstance =
            new Dictionary<int, string>();
        private static readonly Dictionary<string, GameObject> ObjectsByHandle =
            new Dictionary<string, GameObject>(StringComparer.Ordinal);

        // Unity 在禁用 Domain Reload 时也会保留静态字段，因此每次进入 Play 都显式清空。
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetForPlaySession()
        {
            HandlesByInstance.Clear();
            ObjectsByHandle.Clear();
        }

        public static string GetOrCreate(GameObject value)
        {
            if (value == null) throw new ArgumentNullException(nameof(value));
            int instanceId = value.GetInstanceID();
            string handle;
            if (HandlesByInstance.TryGetValue(instanceId, out handle)) return handle;

            // 不使用 instanceId、名称或层级路径作为网络句柄，避免从字符串反推出场景真值。
            handle = "obj-" + Guid.NewGuid().ToString("N");
            HandlesByInstance[instanceId] = handle;
            ObjectsByHandle[handle] = value;
            return handle;
        }

        public static bool TryResolve(string handle, out GameObject value)
        {
            value = null;
            if (string.IsNullOrEmpty(handle)) return false;
            if (!ObjectsByHandle.TryGetValue(handle, out value) || value == null)
            {
                ObjectsByHandle.Remove(handle);
                value = null;
                return false;
            }
            return true;
        }

        public static GameObject ResolvePhysicalObject(Collider collider)
        {
            if (collider == null) return null;
            Rigidbody body = collider.attachedRigidbody;
            if (body == null) body = collider.GetComponentInParent<Rigidbody>();
            // 动态物体以 Rigidbody 所在节点为身份；静态几何仅以实际命中的 Collider 节点为身份。
            return body != null ? body.gameObject : collider.gameObject;
        }
    }
}
