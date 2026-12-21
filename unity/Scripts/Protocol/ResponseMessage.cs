// Unity -> ROS 的响应 envelope。request_id 必须原样返回，ROS 执行器才能在
// 关节状态 stream 与多个响应之间找到对应请求。
using System;

namespace VLA.RobotPlatform.Protocol
{
    [Serializable]
    public class ResponseMessage
    {
        public int version = 1;
        public string type = "response";
        public string service;
        public long request_id;
        public bool success;
        public string error = "";
        public string payload_json = "{}";

        public static ResponseMessage Ok(
            RequestMessage request,
            string payloadJson = "{}"
        )
        {
            return new ResponseMessage
            {
                version = request.version,
                type = "response",
                service = request.service,
                request_id = request.request_id,
                success = true,
                error = "",
                payload_json = payloadJson
            };
        }

        public static ResponseMessage Fail(
            RequestMessage request,
            string errorMessage
        )
        {
            // 即使反序列化阶段尚未得到 request，也生成可发送的失败包；此时
            // service=unknown、request_id=0，方便对端定位协议错误，而不是只看到断线。
            return new ResponseMessage
            {
                version = request != null ? request.version : 1,
                type = "response",
                service = request != null ? request.service : "unknown",
                request_id = request != null ? request.request_id : 0,
                success = false,
                error = errorMessage,
                payload_json = "{}"
            };
        }
    }
}
