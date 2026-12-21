// Unity 端底层 TCP 服务器。
//
// 设计上只允许一个 activeClient：新的客户端连接会关闭旧客户端。这与 ROS 端
// “robot_openloop_executor 是 5005 唯一所有者”的规则一致。接收、发送各用
// 一个后台线程，主线程只操作 ConcurrentQueue，因此本类绝不直接调用 Unity API。
using System;
using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using VLA.RobotPlatform.Protocol;

namespace VLA.RobotPlatform.Transport.Tcp
{
    public class TcpRobotServer
    {
        private TcpListener listener;
        private TcpClient activeClient;
        private Thread acceptThread;
        private Thread receiveThread;
        private Thread sendThread;
        private volatile bool running;

        private readonly object clientLock = new object();

        // 完整解帧后的 JSON payload，从接收线程流向 Unity Update。
        private readonly ConcurrentQueue<byte[]> receiveQueue =
            new ConcurrentQueue<byte[]>();

        // 已加长度头的完整 packet，从 Unity Update 流向发送线程。
        private readonly ConcurrentQueue<byte[]> sendQueue =
            new ConcurrentQueue<byte[]>();

        private readonly ConcurrentQueue<string> eventQueue =
            new ConcurrentQueue<string>();

        private int maxPacketSize = 4 * 1024 * 1024;

        public bool IsRunning
        {
            get { return running; }
        }

        public bool IsClientConnected
        {
            get
            {
                lock (clientLock)
                {
                    return activeClient != null && activeClient.Connected;
                }
            }
        }

        public void Start(int port, int maximumPacketSize)
        {
            // Start 可重复调用；已运行时直接返回，避免误挂载两个 listener。
            if (running)
            {
                return;
            }

            maxPacketSize = maximumPacketSize;
            listener = new TcpListener(IPAddress.Any, port);
            listener.Start();
            running = true;

            acceptThread = new Thread(AcceptLoop);
            acceptThread.IsBackground = true;
            acceptThread.Start();

            eventQueue.Enqueue("TCP server started on port " + port);
        }

        public void Stop()
        {
            // 先把 running 置 false 并关闭 Socket，用阻塞 I/O 异常唤醒工作线程；
            // 然后短暂 Join，最后清空旧收发队列。
            running = false;

            try
            {
                if (listener != null)
                {
                    listener.Stop();
                }
            }
            catch
            {
            }

            lock (clientLock)
            {
                try
                {
                    if (activeClient != null)
                    {
                        activeClient.Close();
                    }
                }
                catch
                {
                }

                activeClient = null;
            }

            TryJoinThread(receiveThread);
            TryJoinThread(sendThread);
            TryJoinThread(acceptThread);

            ClearQueue(sendQueue);
            ClearQueue(receiveQueue);

            eventQueue.Enqueue("TCP server stopped.");
        }

        public bool TryDequeueReceived(out byte[] payload)
        {
            return receiveQueue.TryDequeue(out payload);
        }

        public bool TryDequeueEvent(out string message)
        {
            return eventQueue.TryDequeue(out message);
        }

        public void SendPayload(byte[] payload)
        {
            if (payload == null)
            {
                return;
            }

            // 统一在入发送队列前加帧头，发送线程只负责原样写出完整 packet。
            byte[] packet = PacketCodec.Encode(payload);
            sendQueue.Enqueue(packet);
        }

        private void AcceptLoop()
        {
            // AcceptTcpClient 是阻塞调用，因此必须运行在后台线程；listener.Stop()
            // 会在退出时打断它。每次只保留最新连接。
            while (running)
            {
                TcpClient client = null;

                try
                {
                    client = listener.AcceptTcpClient();
                    client.NoDelay = true;

                    ReplaceActiveClient(client);

                    string remote = "unknown";

                    try
                    {
                        if (client.Client.RemoteEndPoint != null)
                        {
                            remote = client.Client.RemoteEndPoint.ToString();
                        }
                    }
                    catch
                    {
                    }

                    eventQueue.Enqueue("Client connected: " + remote);

                    receiveThread = new Thread(() => ReceiveLoop(client));
                    receiveThread.IsBackground = true;

                    sendThread = new Thread(() => SendLoop(client));
                    sendThread.IsBackground = true;

                    receiveThread.Start();
                    sendThread.Start();
                }
                catch (SocketException)
                {
                    if (running)
                    {
                        eventQueue.Enqueue("Socket exception in AcceptLoop.");
                    }
                }
                catch (Exception ex)
                {
                    if (running)
                    {
                        eventQueue.Enqueue("AcceptLoop error: " + ex.Message);
                    }
                }
            }
        }

        private void ReceiveLoop(TcpClient client)
        {
            // PacketCodec.ReadPacket 会处理 TCP 拆包/粘包；队列中的一个元素一定
            // 对应一个完整 JSON payload。
            try
            {
                NetworkStream stream = client.GetStream();

                while (running && IsActiveClient(client))
                {
                    byte[] payload = PacketCodec.ReadPacket(stream, maxPacketSize);
                    receiveQueue.Enqueue(payload);
                }
            }
            catch (Exception ex)
            {
                if (running && IsActiveClient(client))
                {
                    eventQueue.Enqueue("Receive stopped: " + ex.Message);
                }
            }
            finally
            {
                CloseClientIfActive(client);
            }
        }

        private void SendLoop(TcpClient client)
        {
            // 没有待发消息时短睡眠，避免空轮询占满一个 CPU 核心。
            try
            {
                NetworkStream stream = client.GetStream();

                while (running && IsActiveClient(client))
                {
                    byte[] packet;

                    if (sendQueue.TryDequeue(out packet))
                    {
                        stream.Write(packet, 0, packet.Length);
                        stream.Flush();
                    }
                    else
                    {
                        Thread.Sleep(2);
                    }
                }
            }
            catch (Exception ex)
            {
                if (running && IsActiveClient(client))
                {
                    eventQueue.Enqueue("Send stopped: " + ex.Message);
                }
            }
            finally
            {
                CloseClientIfActive(client);
            }
        }

        private void ReplaceActiveClient(TcpClient newClient)
        {
            // 切换连接时必须清空旧发送队列，否则新 ROS 进程可能收到属于旧连接的
            // ACK/stream，进而把 request_id 或机器人状态错误配对。
            lock (clientLock)
            {
                try
                {
                    if (activeClient != null)
                    {
                        activeClient.Close();
                    }
                }
                catch
                {
                }

                ClearQueue(sendQueue);
                activeClient = newClient;
            }
        }

        private bool IsActiveClient(TcpClient client)
        {
            lock (clientLock)
            {
                return activeClient == client;
            }
        }

        private void CloseClientIfActive(TcpClient client)
        {
            // 旧线程结束时不能误关掉后来建立的新连接，所以先比较对象身份。
            lock (clientLock)
            {
                if (activeClient != client)
                {
                    return;
                }

                try
                {
                    activeClient.Close();
                }
                catch
                {
                }

                activeClient = null;
                ClearQueue(sendQueue);
                eventQueue.Enqueue("Client disconnected.");
            }
        }

        private static void TryJoinThread(Thread thread)
        {
            if (thread == null || !thread.IsAlive)
            {
                return;
            }

            try
            {
                thread.Join(300);
            }
            catch
            {
            }
        }

        private static void ClearQueue<T>(ConcurrentQueue<T> queue)
        {
            T item;
            while (queue.TryDequeue(out item))
            {
            }
        }
    }
}
