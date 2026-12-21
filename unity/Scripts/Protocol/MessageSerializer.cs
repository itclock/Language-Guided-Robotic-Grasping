// JSON 与 UTF-8 字节之间的转换层。
// Unity 2020 使用 JsonUtility，因此业务数据放在 payload_json 字符串中，
// 外层 envelope 保持字段固定；具体服务再进行第二次反序列化。
using System;
using System.Text;
using UnityEngine;

namespace VLA.RobotPlatform.Protocol
{
    public static class MessageSerializer
    {
        public static byte[] SerializeResponse(ResponseMessage response)
        {
            return Encoding.UTF8.GetBytes(JsonUtility.ToJson(response));
        }

        public static byte[] SerializeStream(StreamMessage message)
        {
            return Encoding.UTF8.GetBytes(JsonUtility.ToJson(message));
        }

        public static RequestMessage DeserializeRequest(byte[] payload)
        {
            // 在进入路由前完成最基本的结构校验；业务字段合法性由对应服务检查。
            if (payload == null || payload.Length == 0)
                throw new Exception("Received empty payload.");

            string json = Encoding.UTF8.GetString(payload);
            RequestMessage request = JsonUtility.FromJson<RequestMessage>(json);

            if (request == null)
                throw new Exception("Unable to deserialize request.");
            if (string.IsNullOrEmpty(request.service))
                throw new Exception("Request service is empty.");

            return request;
        }
    }
}
