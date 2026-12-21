// ROS -> Unity 的请求 envelope。字段使用 public field，是为了兼容
// Unity JsonUtility；不要随意改名，否则会直接破坏跨语言协议。
using System;

namespace VLA.RobotPlatform.Protocol
{
    [Serializable]
    public class RequestMessage
    {
        public int version = 1;
        public string type = "request";
        public string service;
        public long request_id;
        public double timestamp;

        // 模块专有数据再序列化成 JSON 字符串。这样外层 envelope 始终固定，
        // 同时绕开 JsonUtility 对动态字典/多态对象支持不足的问题。
        public string payload_json = "{}";
    }
}
