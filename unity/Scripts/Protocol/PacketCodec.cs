// RobotPlatform TCP 分帧器。
// TCP 是连续字节流，一次 Read 并不等于一条消息，所以每个 JSON 前增加
// 4 字节无符号大端长度。CROG 服务与 ROS 客户端使用同一规则。
using System;
using System.IO;
using System.Net.Sockets;

namespace VLA.RobotPlatform.Protocol
{
    public static class PacketCodec
    {
        private const int HeaderSize = 4;

        public static byte[] Encode(byte[] payload)
        {
            if (payload == null)
            {
                throw new ArgumentNullException(nameof(payload));
            }

            int length = payload.Length;
            byte[] packet = new byte[HeaderSize + length];

            // 4 字节无符号长度前缀，按网络字节序（大端）写入。
            packet[0] = (byte)((length >> 24) & 0xFF);
            packet[1] = (byte)((length >> 16) & 0xFF);
            packet[2] = (byte)((length >> 8) & 0xFF);
            packet[3] = (byte)(length & 0xFF);

            Buffer.BlockCopy(payload, 0, packet, HeaderSize, length);
            return packet;
        }

        public static byte[] ReadPacket(NetworkStream stream, int maxPacketSize)
        {
            if (stream == null)
            {
                throw new ArgumentNullException(nameof(stream));
            }

            // 先完整读取固定 4 字节头，再按声明长度完整读取 JSON；不能假定一次
            // stream.Read 就返回所需的全部字节。
            byte[] header = ReadExactly(stream, HeaderSize);

            int length =
                (header[0] << 24) |
                (header[1] << 16) |
                (header[2] << 8) |
                header[3];

            if (length <= 0)
            {
                throw new IOException("Invalid packet length: " + length);
            }

            // 包长上限用于阻止损坏/恶意长度导致一次性申请过大内存。
            if (length > maxPacketSize)
            {
                throw new IOException("Packet too large: " + length);
            }

            return ReadExactly(stream, length);
        }

        private static byte[] ReadExactly(NetworkStream stream, int length)
        {
            // 处理 TCP 拆包：循环累积，直到读满；返回 0 表示连接已经关闭。
            byte[] buffer = new byte[length];
            int offset = 0;

            while (offset < length)
            {
                int received = stream.Read(buffer, offset, length - offset);

                if (received <= 0)
                {
                    throw new IOException("TCP connection closed.");
                }

                offset += received;
            }

            return buffer;
        }
    }
}
