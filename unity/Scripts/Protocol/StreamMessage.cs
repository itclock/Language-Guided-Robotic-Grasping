// Unity 主动推送的异步状态 envelope。它没有 request_id，而由 topic、sequence
// 和 timestamp 标识；ROS 端必须把 stream 与普通 response 分开处理。
using System;

namespace VLA.RobotPlatform.Protocol
{
    [Serializable]
    public class StreamMessage
    {
        public int version = 1;
        public string type = "stream";
        public string topic;
        public long sequence;
        public double timestamp;
        public string payload_json = "{}";
    }
}
